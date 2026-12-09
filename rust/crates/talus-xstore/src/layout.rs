//! Expert layout: which layers go through the store, where each expert's parts live on disk, and the slot
//! classes.
//!
//! A routed expert is `parts` (gate, up, down; any number) at `offset + expert * bytes` of a GGUF tensor.
//! Expert kernels address a tensor as `base + id * part_bytes`, so slots can only be shared between layers whose
//! part sizes are identical: those layers form one slot class with one pool tensor per part. ARC stays global
//! across classes ([`crate::arc`]).

use crate::{Result, StoreError, NIL};

/// One part (tensor) of a layer's routed experts: expert `e` is `bytes` at `offset + e * bytes` in `file`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PartSpec {
    pub file: u32,
    pub offset: u64,
    pub bytes: u64,
}

/// One MoE layer that goes through the store.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LayerSpec {
    /// Model layer id (as the engine and the traces number it).
    pub layer: u16,
    pub n_expert: u16,
    pub parts: Vec<PartSpec>,
}

impl LayerSpec {
    pub fn expert_bytes(&self) -> u64 {
        self.parts.iter().map(|p| p.bytes).sum()
    }
}

/// How layers are grouped into slot classes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClassGrouping {
    /// Layers with identical part sizes share a class (what the unchanged kernels need).
    ExactParts,
    /// One class for everything (policy studies; matches the Python simulators' item-count ARC).
    Single,
}

/// A slot class: layers with one part-size signature.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClassSpec {
    pub part_bytes: Vec<u64>,
    pub expert_bytes: u64,
    /// Layer indices (positions in [`Layout::layers`]).
    pub layers: Vec<u16>,
    /// Number of (layer, expert) items in the class.
    pub items: u32,
}

/// The store's view of the model.
#[derive(Clone, Debug)]
pub struct Layout {
    layers: Vec<LayerSpec>,
    index_of: Vec<u16>,
    key_base: Vec<u32>,
    key_layer: Vec<u16>,
    class_of_layer: Vec<u16>,
    classes: Vec<ClassSpec>,
    n_keys: u32,
}

impl Layout {
    pub fn new(layers: Vec<LayerSpec>, grouping: ClassGrouping) -> Result<Self> {
        if layers.is_empty() {
            return Err(StoreError::Config("no store layers".into()));
        }
        let max_id = layers.iter().map(|l| l.layer as usize).max().unwrap_or(0);
        let mut index_of = vec![u16::MAX; max_id + 1];
        let mut key_base = Vec::with_capacity(layers.len());
        let mut key_layer = Vec::new();
        let mut n_keys: u32 = 0;
        for (i, l) in layers.iter().enumerate() {
            if l.n_expert == 0 || l.parts.is_empty() || l.parts.iter().any(|p| p.bytes == 0) {
                return Err(StoreError::Config(format!(
                    "layer {}: empty experts or parts",
                    l.layer
                )));
            }
            if index_of[l.layer as usize] != u16::MAX {
                return Err(StoreError::Config(format!(
                    "layer {} listed twice",
                    l.layer
                )));
            }
            index_of[l.layer as usize] = i as u16;
            key_base.push(n_keys);
            key_layer.extend(std::iter::repeat_n(i as u16, l.n_expert as usize));
            n_keys = n_keys
                .checked_add(l.n_expert as u32)
                .filter(|&n| n < NIL)
                .ok_or_else(|| StoreError::Config("too many experts".into()))?;
        }
        let mut classes: Vec<ClassSpec> = Vec::new();
        let mut class_of_layer = Vec::with_capacity(layers.len());
        for (i, l) in layers.iter().enumerate() {
            let sig: Vec<u64> = match grouping {
                ClassGrouping::ExactParts => l.parts.iter().map(|p| p.bytes).collect(),
                ClassGrouping::Single => Vec::new(),
            };
            let ci = match classes.iter().position(|c| c.part_bytes == sig) {
                Some(ci) => ci,
                None => {
                    classes.push(ClassSpec {
                        part_bytes: sig.clone(),
                        expert_bytes: if grouping == ClassGrouping::Single {
                            0
                        } else {
                            l.expert_bytes()
                        },
                        layers: Vec::new(),
                        items: 0,
                    });
                    classes.len() - 1
                }
            };
            classes[ci].layers.push(i as u16);
            classes[ci].items += l.n_expert as u32;
            if grouping == ClassGrouping::Single {
                classes[ci].expert_bytes = classes[ci].expert_bytes.max(l.expert_bytes());
            }
            class_of_layer.push(ci as u16);
        }
        Ok(Layout {
            layers,
            index_of,
            key_base,
            key_layer,
            class_of_layer,
            classes,
            n_keys,
        })
    }

    pub fn layers(&self) -> &[LayerSpec] {
        &self.layers
    }
    pub fn classes(&self) -> &[ClassSpec] {
        &self.classes
    }
    pub fn n_keys(&self) -> u32 {
        self.n_keys
    }
    /// Layer index of a model layer id.
    pub fn layer_index(&self, layer_id: u16) -> Option<u16> {
        self.index_of
            .get(layer_id as usize)
            .copied()
            .filter(|&i| i != u16::MAX)
    }
    /// Dense key of (layer index, expert).
    pub fn key(&self, li: u16, e: u16) -> Result<u32> {
        let l = self.layers.get(li as usize).ok_or(StoreError::BadId {
            layer: li,
            expert: e,
        })?;
        if e >= l.n_expert {
            return Err(StoreError::BadId {
                layer: li,
                expert: e,
            });
        }
        Ok(self.key_base[li as usize] + e as u32)
    }
    /// (layer index, expert) of a key.
    pub fn split_key(&self, k: u32) -> (u16, u16) {
        let li = self.key_layer[k as usize];
        (li, (k - self.key_base[li as usize]) as u16)
    }
    pub fn class_of_layer(&self, li: u16) -> u16 {
        self.class_of_layer[li as usize]
    }
    /// Class of every key (for the ARC).
    pub fn key_classes(&self) -> Vec<u16> {
        self.key_layer
            .iter()
            .map(|&li| self.class_of_layer[li as usize])
            .collect()
    }
    /// Bytes of all routed experts in the store.
    pub fn total_bytes(&self) -> u64 {
        self.layers
            .iter()
            .map(|l| l.expert_bytes() * l.n_expert as u64)
            .sum()
    }
    /// FNV-1a over the layout (layer ids, expert counts, part files/offsets/sizes): the warm-start file key.
    pub fn fingerprint(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mut eat = |x: u64| {
            for b in x.to_le_bytes() {
                h ^= b as u64;
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
        };
        for l in &self.layers {
            eat(l.layer as u64);
            eat(l.n_expert as u64);
            for p in &l.parts {
                eat(p.file as u64);
                eat(p.offset);
                eat(p.bytes);
            }
        }
        h
    }

    /// Slots per class for a routed-expert byte budget: each class gets the budget's share of its items
    /// (proportional split; ARC then moves capacity between layers inside a class freely).
    pub fn plan_slots(&self, budget_bytes: u64) -> Vec<u32> {
        let tot = self.total_bytes().max(1) as f64;
        let frac = (budget_bytes as f64 / tot).min(1.0);
        self.classes
            .iter()
            .map(|c| ((c.items as f64 * frac).floor() as u32).min(c.items))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lay(sizes: &[(u16, u64)]) -> Vec<LayerSpec> {
        sizes
            .iter()
            .map(|&(id, b)| LayerSpec {
                layer: id,
                n_expert: 8,
                parts: vec![
                    PartSpec {
                        file: 0,
                        offset: id as u64 * 4096,
                        bytes: b
                    };
                    3
                ],
            })
            .collect()
    }

    #[test]
    fn classes_group_identical_parts() {
        let l = Layout::new(
            lay(&[(3, 100), (4, 100), (5, 200), (7, 100)]),
            ClassGrouping::ExactParts,
        )
        .unwrap();
        assert_eq!(l.classes().len(), 2);
        assert_eq!(l.classes()[0].layers, vec![0, 1, 3]);
        assert_eq!(l.classes()[1].items, 8);
        assert_eq!(l.layer_index(5), Some(2));
        assert_eq!(l.layer_index(6), None);
        let k = l.key(2, 5).unwrap();
        assert_eq!(l.split_key(k), (2, 5));
        assert!(l.key(2, 8).is_err());
        let s = Layout::new(lay(&[(3, 100), (5, 200)]), ClassGrouping::Single).unwrap();
        assert_eq!(s.classes().len(), 1);
        assert_eq!(s.classes()[0].items, 16);
        assert_ne!(l.fingerprint(), s.fingerprint());
    }

    #[test]
    fn plan_is_proportional() {
        let l = Layout::new(
            lay(&[(3, 100), (4, 100), (5, 200)]),
            ClassGrouping::ExactParts,
        )
        .unwrap();
        let tot = l.total_bytes();
        assert_eq!(l.plan_slots(tot), vec![16, 8]);
        assert_eq!(l.plan_slots(tot / 2), vec![8, 4]);
        assert_eq!(l.plan_slots(0), vec![0, 0]);
    }
}
