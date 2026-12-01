//! Independent matrix products with the same dispatch selection as a single projection.
use super::{
    buffer_range, device_error, full::BoundProjection, invalid, Inner, MatrixDescriptor, Program,
    Projection, VulkanBackend, WeightSource,
};
use std::{
    collections::{hash_map::Entry, HashMap, HashSet},
    io,
    num::NonZeroU64,
    ops::Range,
    sync::Arc,
};

struct Ranges {
    batch: usize,
    input: Range<u64>,
    write_input: bool,
    output: Range<u64>,
}

pub(super) fn append_range(cursor: &mut u64, bytes: u64, alignment: u64) -> io::Result<Range<u64>> {
    let start = cursor.div_ceil(alignment).checked_mul(alignment);
    let end = start.and_then(|start| start.checked_add(bytes));
    let (start, end) = start
        .zip(end)
        .ok_or_else(|| invalid("grouped projection size overflow"))?;
    *cursor = end;
    Ok(start..end)
}

/// Only exactly the same immutable slice may share device storage. Equal-sized
/// independent expert batches can carry entirely different activations.
fn shared_input(
    unique: &mut HashMap<(*const f32, usize), Range<u64>>,
    data: &[f32],
    cursor: &mut u64,
    bytes: u64,
    alignment: u64,
) -> io::Result<(Range<u64>, bool)> {
    match unique.entry((data.as_ptr(), data.len())) {
        Entry::Occupied(entry) => Ok((entry.get().clone(), false)),
        Entry::Vacant(entry) => {
            let range = append_range(cursor, bytes, alignment)?;
            entry.insert(range.clone());
            Ok((range, true))
        }
    }
}

fn batch_size(matrix: MatrixDescriptor, input: usize, output: usize) -> io::Result<usize> {
    if matrix.width == 0 || matrix.height == 0 || input == 0 || input % matrix.width != 0 {
        return Err(invalid("invalid grouped projection input size"));
    }
    let batch = input / matrix.width;
    if matrix.height.checked_mul(batch) != Some(output) {
        return Err(invalid("invalid grouped projection output size"));
    }
    Ok(batch)
}

impl VulkanBackend {
    /// Evaluate independent, variable-batch matrix products in order. The weights
    /// and numerical kernels are identical to multiply(). When separate matrices
    /// fit the weight budget individually but not together they run sequentially.
    pub(crate) fn multiply_groups(
        &self,
        jobs: &[(MatrixDescriptor, &[f32])],
        weights: &Arc<impl WeightSource + 'static>,
        outputs: &mut [&mut [f32]],
    ) -> io::Result<()> {
        let source: Arc<dyn WeightSource> = weights.clone();
        self.lock()?
            .execute_projection_groups(jobs, &source, outputs)
    }
}

impl Inner {
    pub(super) fn reserve_grouped_uniforms(&mut self, bytes: u64) {
        let prior = self
            .grouped_parameters
            .as_ref()
            .map_or(0, wgpu::Buffer::size);
        if prior < bytes {
            self.grouped_parameters = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Tule Elk grouped projection uniforms"),
                size: bytes,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            self.stats.workspace_bytes += bytes - prior;
        }
    }

    fn execute_projection_groups(
        &mut self,
        jobs: &[(MatrixDescriptor, &[f32])],
        source: &Arc<dyn WeightSource>,
        outputs: &mut [&mut [f32]],
    ) -> io::Result<()> {
        if jobs.is_empty() || jobs.len() != outputs.len() {
            return Err(invalid("invalid independent projection count"));
        }
        let (mut input_end, mut output_end, mut readback_bytes) = (0, 0, 0u64);
        let mut ranges = Vec::with_capacity(jobs.len());
        let mut unique_inputs = HashMap::new();
        for (&(matrix, input), output) in jobs.iter().zip(outputs.iter()) {
            let batch = batch_size(matrix, input.len(), output.len())?;
            let src = self.activation_bytes(matrix.width, batch)?;
            let dst = self.activation_bytes(matrix.height, batch)?;
            let (device_input, write_input) = shared_input(
                &mut unique_inputs,
                input,
                &mut input_end,
                src,
                self.storage_alignment,
            )?;
            ranges.push(Ranges {
                batch,
                input: device_input,
                write_input,
                output: append_range(&mut output_end, dst, self.storage_alignment)?,
            });
            readback_bytes = readback_bytes
                .checked_add(dst)
                .ok_or_else(|| invalid("grouped readback overflow"))?;
        }

        let uniforms_bytes = (jobs.len() as u64)
            .checked_mul(self.uniform_alignment)
            .ok_or_else(|| invalid("grouped uniform size overflow"))?;
        let protected: HashSet<_> = jobs.iter().map(|(matrix, _)| *matrix).collect();
        let weight_bytes = Self::encoded_bytes(
            protected
                .iter()
                .filter(|m| !self.host_placement.contains(m)),
        )?;
        if jobs.len() == 1
            || [input_end, output_end, uniforms_bytes]
                .into_iter()
                .any(|size| size > self.max_matrix_bytes)
            || self
                .weight_budget()
                .is_some_and(|budget| weight_bytes > budget)
        {
            for ((&(matrix, input), output), range) in jobs.iter().zip(outputs).zip(&ranges) {
                self.execute(
                    Program::Single(Projection::dense(matrix)),
                    source,
                    input,
                    range.batch,
                    output,
                )?;
            }
            return Ok(());
        }

        let mut uniforms = Vec::new();
        let mut projections = Vec::with_capacity(jobs.len());
        for (&(matrix, _), range) in jobs.iter().zip(&ranges) {
            self.upload(matrix, source, |m| protected.contains(m))?;
            projections.push(BoundProjection::prepare(
                self,
                &mut uniforms,
                Projection::dense(matrix),
                range.batch,
            )?);
        }
        self.workspace(input_end, output_end, readback_bytes, [0; 2]);
        self.reserve_grouped_uniforms(uniforms_bytes);
        let parameters = self
            .grouped_parameters
            .as_ref()
            .expect("reserved grouped uniforms");
        self.queue.write_buffer(parameters, 0, &uniforms);
        let workspace = self
            .workspace
            .as_ref()
            .expect("reserved projection workspace");
        let mut upload = self
            .queue
            .write_buffer_with(&workspace.input, 0, NonZeroU64::new(input_end).unwrap())
            .ok_or_else(|| device_error("Vulkan grouped projection staging allocation failed"))?;
        for ((_, input), range) in jobs
            .iter()
            .zip(&ranges)
            .filter(|(_, range)| range.write_input)
        {
            let (words, _) = upload
                .slice(range.input.start as usize..range.input.end as usize)
                .into_chunks::<4>();
            for (word, value) in words.into_iter().zip(input.iter()) {
                word.write(value.to_le_bytes());
            }
        }
        drop(upload);

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Tule Elk independent matrix projections"),
            });
        let mut timer = super::inkling_times::Recorder::new(self.inkling_times.as_ref(), jobs.len());
        let mut pass = encoder.begin_compute_pass(&Default::default());
        timer.mark(&mut pass);
        for (projection, range) in projections.iter().zip(&ranges) {
            self.dispatch_resources(
                &mut pass,
                &projection.dispatch.pipeline,
                [
                    (
                        0,
                        self.matrices[&projection.matrix].binding(),
                    ),
                    (
                        1,
                        buffer_range(
                            &workspace.input,
                            range.input.start,
                            range.input.end - range.input.start,
                        ),
                    ),
                    (
                        2,
                        buffer_range(
                            &workspace.output,
                            range.output.start,
                            range.output.end - range.output.start,
                        ),
                    ),
                    (3, projection.parameters(parameters)),
                ],
                projection.dispatch.groups,
            );
            timer.mark(&mut pass);
        }
        drop(pass);
        timer.resolve(&mut encoder);
        let mut packed = 0;
        for range in &ranges {
            let bytes = range.output.end - range.output.start;
            encoder.copy_buffer_to_buffer(
                &workspace.output,
                range.output.start,
                &workspace.readback,
                packed,
                bytes,
            );
            packed += bytes;
        }
        self.submit_checked(Some(encoder))?;
        self.readback_rows(&workspace.readback, readback_bytes, outputs)?;
        timer.report(self, &[], || serde_json::json!({
            "op":"grouped", "batch":ranges[0].batch,
            "matrices":jobs.iter().map(|(m,_)| m.offset).collect::<Vec<_>>(),
        }))?;
        self.stats.dispatches += jobs.len() as u64;
        self.stats.readbacks += 1;
        self.stats.activation_upload_bytes += input_end;
        self.stats.activation_readback_bytes += readback_bytes;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_projection_ranges_respect_storage_alignment_and_validate_shapes() {
        let mut end = 0;
        assert_eq!(append_range(&mut end, 20, 256).unwrap(), 0..20);
        assert_eq!(append_range(&mut end, 12, 256).unwrap(), 256..268);
        assert!(append_range(&mut (u64::MAX - 2), 12, 256).is_err());
        let mut unique = HashMap::new();
        let data = [0.; 8];
        let mut end = 0;
        assert_eq!(
            shared_input(&mut unique, &data[..4], &mut end, 16, 256).unwrap(),
            (0..16, true)
        );
        assert_eq!(
            shared_input(&mut unique, &data[..4], &mut end, 16, 256).unwrap(),
            (0..16, false)
        );
        assert_eq!(
            shared_input(&mut unique, &data[4..], &mut end, 16, 256).unwrap(),
            (256..272, true)
        );
        assert_eq!(
            shared_input(&mut unique, &data[..], &mut end, 32, 256).unwrap(),
            (512..544, true)
        );
        let m = MatrixDescriptor {
            offset: 0,
            kind: 0,
            width: 6,
            height: 4,
        };
        assert_eq!(batch_size(m, 12, 8).unwrap(), 2);
        assert!(batch_size(m, 11, 8).is_err());
        assert!(batch_size(m, 12, 4).is_err());
    }

    #[test]
    #[ignore = "requires a Vulkan compute device"]
    fn grouped_projection_matches_individual_readbacks_and_respects_weight_budget() {
        let gpu = VulkanBackend::with_device(None).unwrap();
        let a = MatrixDescriptor {
            offset: 0,
            kind: 0,
            width: 8,
            height: 5,
        };
        let b = MatrixDescriptor {
            offset: 160,
            kind: 0,
            width: 8,
            height: 3,
        };
        let source = Arc::new(
            (0..64)
                .flat_map(|n| (((n * 7) % 31) as f32 / 8. - 1.).to_le_bytes())
                .collect::<Vec<_>>(),
        );
        let x: Vec<_> = (0..24).map(|n| n as f32 / 11. - 1.).collect();
        let jobs = [(a, &x[..8]), (b, &x[..]), (a, &x[8..]), (b, &x[..8])];
        let mut reference = [vec![0.; 5], vec![0.; 9], vec![0.; 10], vec![0.; 3]];
        for (&(m, input), row) in jobs.iter().zip(&mut reference) {
            gpu.multiply(m, &source, input, input.len() / m.width, row)
                .unwrap();
        }
        for (budget, reads) in [(None, 1), (Some(160), 4)] {
            gpu.set_weight_budget(budget).unwrap();
            let mut results = [vec![0.; 5], vec![0.; 9], vec![0.; 10], vec![0.; 3]];
            let before = gpu.stats().unwrap();
            gpu.multiply_groups(
                &jobs,
                &source,
                &mut results.each_mut().map(Vec::as_mut_slice),
            )
            .unwrap();
            let after = gpu.stats().unwrap();
            assert_eq!(results, reference);
            assert_eq!(after.readbacks - before.readbacks, reads);
            assert_eq!(after.dispatches - before.dispatches, 4);
            assert!(budget.is_none_or(|b| after.weight_bytes <= b));
        }

        if gpu.supports_host_weights().unwrap() {
            // Placement is chosen before the first upload on a fresh device.
            let mixed = VulkanBackend::with_device(None).unwrap();
            mixed.place_host_weights(&[a], 160).unwrap();
            mixed.set_weight_budget(Some(96)).unwrap();
            let mut results = [vec![0.; 5], vec![0.; 9], vec![0.; 10], vec![0.; 3]];
            mixed.multiply_groups(
                &jobs,
                &source,
                &mut results.each_mut().map(Vec::as_mut_slice),
            ).unwrap();
            assert_eq!(results, reference);
            let stats = mixed.stats().unwrap();
            assert_eq!((stats.host_weight_bytes, stats.weight_bytes), (160, 96));
            assert_eq!(stats.readbacks, 1);
        }
    }
}
