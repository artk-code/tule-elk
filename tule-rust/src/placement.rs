//! Memory placement presets and encoded weight planning.
use crate::gguf::Catalog;
use std::{collections::BTreeMap, io};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryProfile {
    MaxVram,
    Balanced,
    MaxSystem,
}

impl std::str::FromStr for MemoryProfile {
    type Err = io::Error;

    fn from_str(value: &str) -> io::Result<Self> {
        match value {
            "1" | "max-vram" => Ok(Self::MaxVram),
            "2" | "balanced" => Ok(Self::Balanced),
            "3" | "max-system" => Ok(Self::MaxSystem),
            _ => Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "--memory-profile expects 1 (max-vram), 2 (balanced), or 3 (max-system)",
            )),
        }
    }
}

impl MemoryProfile {
    pub fn id(self) -> u8 {
        match self {
            Self::MaxVram => 1,
            Self::Balanced => 2,
            Self::MaxSystem => 3,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::MaxVram => "max-vram",
            Self::Balanced => "balanced",
            Self::MaxSystem => "max-system",
        }
    }

    pub fn mapped_weight_budget(self, encoded_bytes: u64, available_host: u64) -> u64 {
        let desired = match self {
            Self::MaxVram => 0,
            Self::Balanced => encoded_bytes.div_ceil(2),
            Self::MaxSystem => encoded_bytes,
        };
        desired.min(available_host)
    }

    fn cache_budget(self, encoded_bytes: u64, largest_matrix: u64) -> Option<u64> {
        match self {
            Self::MaxVram => None,
            Self::Balanced => Some(encoded_bytes.div_ceil(2).max(largest_matrix)),
            Self::MaxSystem => Some(largest_matrix),
        }
    }

    /// Conservative planning budget when only the GGUF catalog is available.
    pub fn device_cache_budget(self, catalog: &Catalog) -> Option<u64> {
        let largest = catalog.tensors.iter().map(|tensor| tensor.bytes).max().unwrap_or(0);
        self.cache_budget(catalog.weight_bytes, largest)
    }

    /// The live matrix backends upload individual expert views. Use their actual
    /// encoded ranges, including a tied or cropped output projection, for the floor.
    pub fn model_cache_budget(self, model: &crate::engine::Model) -> Option<u64> {
        use crate::engine::Model;
        if self == Self::MaxVram {
            return None;
        }
        let largest = match model {
            Model::Llama(native) => native.matrix_cache_floor(),
            Model::Inkling(inkling) => inkling.matrix_cache_floor(),
            // GLM's resident and fused programs have their own placement requirements.
            Model::Glm(_) => return self.device_cache_budget(model.catalog()),
        };
        self.cache_budget(model.encoded_weight_bytes(), largest)
    }
}
#[derive(Debug)]
pub struct Plan {
    pub resident_bytes: u64,
    pub host_expert_bytes: u64,
    pub host_layers: Vec<u32>,
}
fn layer(name: &str) -> Option<u32> {
    let mut p = name.split('.');
    if p.next()? != "blk" {
        return None;
    }
    let layer = p.next()?.parse().ok()?;
    let op = p.next()?;
    if !matches!(
        op,
        "ffn_gate_exps" | "ffn_up_exps" | "ffn_down_exps" | "ffn_gate_up_exps"
    ) {
        return None;
    }
    if p.next()? != "weight" || p.next().is_some() {
        return None;
    }
    Some(layer)
}
pub fn plan(c: &Catalog, budget: u64) -> io::Result<Plan> {
    let mut layers = BTreeMap::<u32, u64>::new();
    for t in &c.tensors {
        if let Some(l) = layer(&t.name) {
            let n = layers.entry(l).or_default();
            *n = n.checked_add(t.bytes).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "layer bytes overflow")
            })?;
        }
    }
    let mut host = 0u64;
    let mut chosen = Vec::new();
    for (l, n) in layers {
        if n <= budget - host {
            host += n;
            chosen.push(l);
        }
    }
    Ok(Plan {
        resident_bytes: c.weight_bytes - host,
        host_expert_bytes: host,
        host_layers: chosen,
    })
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::Tensor;
    #[test]
    fn memory_profiles_scale_with_the_model_and_available_ram() {
        for (id, name, expected) in [("1", "max-vram", 0), ("2", "balanced", 51), ("3", "max-system", 75)] {
            let profile: MemoryProfile = id.parse().unwrap();
            assert_eq!(profile.name(), name);
            assert_eq!(profile, name.parse().unwrap());
            assert_eq!(profile.id().to_string(), id);
            assert_eq!(profile.mapped_weight_budget(101, 75), expected);
            assert_eq!(profile.mapped_weight_budget(101, 0), 0);
        }
        assert!("4".parse::<MemoryProfile>().is_err());
        assert_eq!(MemoryProfile::Balanced.mapped_weight_budget(u64::MAX, 100), 100);
    }
    #[test]
    fn whole_layers_only() {
        let mut c = Catalog {
            architecture: "test".into(),
            data_offset: 0,
            weight_bytes: 120,
            tensors: vec![],
            metadata: Default::default(),
        };
        for (name, bytes) in [
            ("blk.0.ffn_up_exps.weight", 40),
            ("blk.0.ffn_down_exps.weight", 40),
            ("output.weight", 40),
        ] {
            c.tensors.push(Tensor {
                name: name.into(),
                dimensions: vec![1],
                kind: 0,
                offset: 0,
                bytes,
            });
        }
        assert_eq!(plan(&c, 79).unwrap().host_expert_bytes, 0);
        let p = plan(&c, 80).unwrap();
        assert_eq!((p.resident_bytes, p.host_expert_bytes), (40, 80));
        assert_eq!(MemoryProfile::MaxVram.device_cache_budget(&c), None);
        assert_eq!(MemoryProfile::Balanced.device_cache_budget(&c), Some(60));
        assert_eq!(MemoryProfile::MaxSystem.device_cache_budget(&c), Some(40));
    }
}
