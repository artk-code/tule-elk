//! Pack routed rows by expert and restore each token's original top-k reduction order.
use super::{bad, resize_scratch, size};
use std::io;

#[derive(Default)]
pub(super) struct RoutedBatch {
    groups: Vec<Vec<usize>>,
    restore: Vec<usize>,
    input: Vec<f32>,
    output: Vec<f32>,
}

impl RoutedBatch {
    pub(super) fn partition(&mut self, routes: &[(usize, f32)], experts: usize) -> &[Vec<usize>] {
        self.groups.resize_with(experts, Vec::new);
        for group in &mut self.groups {
            group.clear();
        }
        for (slot, &(expert, _)) in routes.iter().enumerate() {
            self.groups[expert].push(slot);
        }
        &self.groups
    }

    pub(super) fn apply(
        &mut self,
        input: &[f32],
        out: &mut [f32],
        routes: &[(usize, f32)],
        used: usize,
        experts: usize,
        width: usize,
        dispatch: impl FnOnce(&[Vec<usize>], &[f32], &mut [f32]) -> io::Result<bool>,
    ) -> io::Result<bool> {
        self.partition(routes, experts);
        self.restore.clear();
        self.restore
            .try_reserve(routes.len())
            .map_err(|_| bad("expert row allocation failed"))?;
        self.restore.resize(routes.len(), 0);
        let values = size(routes.len(), width)?;
        resize_scratch(&mut self.input, values)?;
        resize_scratch(&mut self.output, values)?;
        for ((packed, &slot), row) in self
            .groups
            .iter()
            .flatten()
            .enumerate()
            .zip(self.input.chunks_exact_mut(width))
        {
            let token = slot / used;
            row.copy_from_slice(&input[token * width..(token + 1) * width]);
            self.restore[slot] = packed;
        }
        if !dispatch(&self.groups, &self.input, &mut self.output)? {
            return Ok(false);
        }
        out.fill(0.);
        for (slot, &(_, weight)) in routes.iter().enumerate() {
            let packed = self.restore[slot];
            let token = slot / used;
            let row = &self.output[packed * width..(packed + 1) * width];
            for (dst, value) in out[token * width..(token + 1) * width].iter_mut().zip(row) {
                *dst += weight * value;
            }
        }
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn restores_topk_order_without_a_shared_expert_or_inactive_rows() {
        let mut packed = RoutedBatch::default();
        // The large signed terms make a different expert reduction order observable.
        let routes = [
            (2, 0.25),
            (0, 0.25),
            (1, 0.5),
            (1, 0.5),
            (0, 0.25),
            (2, 0.25),
        ];
        let mut result = [99., 99.];
        assert!(packed
            .apply(
                &[1., 2.],
                &mut result,
                &routes,
                3,
                4,
                1,
                |groups, input, out| {
                    assert_eq!(groups, &[vec![1, 4], vec![2, 3], vec![0, 5], vec![]]);
                    assert_eq!(input, &[1., 2., 1., 2., 1., 2.]);
                    out.copy_from_slice(&[-1e20, -2e20, 8., 16., 1e20, 2e20]);
                    Ok(true)
                }
            )
            .unwrap());
        assert_eq!(result, [4., 0.]);
        assert!(!packed
            .apply(&[1., 2.], &mut result, &routes, 3, 4, 1, |_, _, _| Ok(
                false
            ))
            .unwrap());
        assert_eq!(result, [4., 0.]);
    }
}
