use super::{Buf, GraphError, ResidentGraph, SlotId};

pub(super) struct Springs {
    offsets: Vec<u32>,
    ids: Vec<u32>,
    weights: Vec<f32>,
    pub(super) edges: usize,
    pub(super) revision: u64,
}

impl Springs {
    pub(super) fn new(capacity: usize) -> Self {
        Self {
            offsets: vec![0; capacity + 1],
            ids: Vec::new(),
            weights: Vec::new(),
            edges: 0,
            revision: 0,
        }
    }

    pub(super) fn resize(&mut self, capacity: usize) {
        let last = *self.offsets.last().unwrap_or(&0);
        self.offsets.resize(capacity + 1, last);
    }
}

impl ResidentGraph {
    pub fn spring_revision(&self) -> u64 {
        self.springs.revision
    }

    pub fn set_springs(
        &mut self,
        revision: u64,
        pairs: &[(SlotId, SlotId, f32)],
    ) -> Result<(), GraphError> {
        for (pair, &(a, b, weight)) in pairs.iter().enumerate() {
            for slot in [a, b] {
                if self.check(slot).is_err() {
                    return Err(GraphError::SpringPair { pair, slot });
                }
            }
            if !weight.is_finite() {
                return Err(GraphError::NotFinite);
            }
        }
        let rows = self.capacity;
        let mut offsets = vec![0u32; rows + 1];
        let kept = || pairs.iter().filter(|(a, b, _)| a.index != b.index);
        for (a, b, _) in kept() {
            offsets[a.index as usize + 1] += 1;
            offsets[b.index as usize + 1] += 1;
        }
        for row in 0..rows {
            offsets[row + 1] += offsets[row];
        }
        let edges = offsets[rows] as usize;
        let mut cursor = offsets.clone();
        let mut ids = vec![0u32; edges * 3];
        let mut weights = vec![0f32; edges];
        for (a, b, weight) in kept() {
            for (from, to) in [(a, b), (b, a)] {
                let e = cursor[from.index as usize] as usize;
                cursor[from.index as usize] += 1;
                ids[e * 3..e * 3 + 3].copy_from_slice(&[to.index, to.generation, from.generation]);
                weights[e] = *weight;
            }
        }
        self.springs = Springs {
            offsets,
            ids,
            weights,
            edges,
            revision,
        };
        self.upload_springs();
        Ok(())
    }

    pub(super) fn upload_springs(&mut self) {
        let offsets = self.springs.offsets.clone();
        self.put(Buf::Offsets, 0, bytemuck::cast_slice(&offsets));
        let ids: &[u32] = if self.springs.edges == 0 {
            &[0; 3]
        } else {
            &self.springs.ids
        };
        let weights: &[f32] = if self.springs.edges == 0 {
            &[0.0]
        } else {
            &self.springs.weights
        };
        self.bufs.edge_ids = self.client.create_from_slice(bytemuck::cast_slice(ids));
        self.bufs.edge_weights = self.client.create_from_slice(bytemuck::cast_slice(weights));
        self.stats.uploaded_bytes += (ids.len() * 4 + weights.len() * 4) as u64;
    }
}
