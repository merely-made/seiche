use crate::{
    BrickTrace, BrickTraceSpace,
    trace::{Probe, checked_walk_probe},
};
use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering},
};

pub const CELLS: usize = 512;
pub type Cells = [u8; CELLS];

#[repr(u32)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Encoding {
    Missing,
    Empty,
    Uniform,
    Packed,
    Dense,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PageCost {
    pub encoding: Encoding,
    pub payload_bytes: u32,
    pub padding_bytes: u32,
    pub directory_bytes: u32,
}

impl PageCost {
    pub fn total(&self) -> u64 {
        u64::from(self.payload_bytes + self.padding_bytes + self.directory_bytes)
    }
}

#[derive(Clone, Debug)]
struct Plan {
    cost: PageCost,
    colors: Vec<u8>,
    bits: u32,
    has_mask64: bool,
    oct8_mask: u8,
    oct64_mask: u64,
}

fn occupancy_masks(values: &Cells) -> (u8, u64) {
    let mut oct8 = 0u8;
    let mut oct64 = 0u64;
    for (i, &v) in values.iter().enumerate() {
        if v != 0 {
            let x = i % 8;
            let z = (i / 8) % 8;
            let y = i / 64;
            let b8 = ((y / 4) * 2 + (z / 4)) * 2 + (x / 4);
            let b64 = ((y / 2) * 4 + (z / 2)) * 4 + (x / 2);
            oct8 |= 1u8 << b8;
            oct64 |= 1u64 << b64;
        }
    }
    (oct8, oct64)
}

fn plan(cells: Option<&Cells>, alignment: u32) -> Result<Plan, PageError> {
    if !alignment.is_power_of_two() || !(4..=512).contains(&alignment) {
        return Err(PageError::Layout);
    }
    let mut colors = Vec::new();
    let mut bits = 0;
    let mut has_mask64 = false;
    let mut oct8_mask = 0u8;
    let mut oct64_mask = 0u64;
    let aligned = |bytes: u32| bytes.next_multiple_of(alignment);
    let (encoding, size) = match cells {
        None => (Encoding::Missing, 0),
        Some(values) => {
            let mut present = [false; 256];
            for &v in values {
                present[v as usize] = true
            }
            for (id, used) in present.into_iter().enumerate() {
                if used {
                    colors.push(id as u8)
                }
            }
            match colors.len() {
                1 if colors[0] == 0 => (Encoding::Empty, 0),
                1 => {
                    oct8_mask = 0xFF;
                    oct64_mask = u64::MAX;
                    (Encoding::Uniform, 0)
                },
                count => {
                    (oct8_mask, oct64_mask) = occupancy_masks(values);
                    bits = (count as u32).next_power_of_two().ilog2();
                    let mask_bytes = if colors[0] == 0 { 8 } else { 0 };
                    let packed = mask_bytes + (count as u32).next_multiple_of(4) + bits * 64;
                    if aligned(packed) < 512 {
                        has_mask64 = colors[0] == 0;
                        (Encoding::Packed, packed)
                    } else {
                        (Encoding::Dense, 512)
                    }
                },
            }
        },
    };
    Ok(Plan {
        cost: PageCost {
            encoding,
            payload_bytes: size,
            padding_bytes: aligned(size) - size,
            directory_bytes: 16,
        },
        colors,
        bits,
        has_mask64,
        oct8_mask,
        oct64_mask,
    })
}

pub fn cost(cells: Option<&Cells>, alignment: u32) -> Result<PageCost, PageError> {
    Ok(plan(cells, alignment)?.cost)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PageError {
    Layout,
    Stale,
    Allocation,
    Missing {
        required: u64,
        held: u64,
        budget: u64,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Limits {
    pub budget: u64,
    pub max_binding: u64,
    pub max_entries: u32,
    pub alignment: u32,
}

#[derive(Debug)]
pub struct Directory {
    usage: Arc<AtomicU64>,
    limits: Limits,
    current: Option<Arc<Pages>>,
}

#[derive(Debug)]
pub struct Candidate(Arc<Pages>);

#[derive(Debug)]
pub struct Pages {
    usage: Arc<AtomicU64>,
    extent: [u32; 3],
    generation: u32,
    words: Box<[u32]>,
}

impl Drop for Pages {
    fn drop(&mut self) {
        self.usage.fetch_sub(self.bytes(), Ordering::Relaxed);
    }
}

impl Directory {
    pub fn new(limits: Limits) -> Self {
        Self {
            limits,
            usage: Arc::default(),
            current: None,
        }
    }
    pub fn held(&self) -> u64 {
        self.usage.load(Ordering::Relaxed)
    }
    pub fn read(&self) -> Option<Arc<Pages>> {
        self.current.clone()
    }
    pub fn generation(&self) -> u32 {
        self.current.as_ref().map_or(0, |pages| pages.generation)
    }
    pub fn stage(
        &self,
        expected: u32,
        extent: [u32; 3],
        bricks: &[Option<&Cells>],
    ) -> Result<Candidate, PageError> {
        if expected != self.generation() {
            return Err(PageError::Stale);
        }
        let generation = expected.checked_add(1).ok_or(PageError::Stale)?;
        let len = extent
            .into_iter()
            .try_fold(1u32, u32::checked_mul)
            .ok_or(PageError::Layout)?;
        if len == 0
            || len > self.limits.max_entries
            || len as usize != bricks.len()
            || extent.iter().any(|&n| n > 65536)
        {
            return Err(PageError::Layout);
        }
        let alignment = self.limits.alignment;
        plan(None, alignment)?;
        let header = (u64::from(len) * 16).next_multiple_of(u64::from(alignment));
        let mut required = header;
        for &brick in bricks {
            let c = cost(brick, alignment)?;
            required = required
                .checked_add(c.total() - 16)
                .ok_or(PageError::Layout)?;
        }
        let held = self.held();
        let budget = self.limits.budget;
        if required > budget.saturating_sub(held)
            || required > self.limits.max_binding
            || required > u64::from(u32::MAX)
        {
            return Err(PageError::Missing {
                required,
                held,
                budget: budget.min(self.limits.max_binding),
            });
        }
        let mut words = Vec::new();
        words
            .try_reserve_exact(required as usize / 4)
            .map_err(|_| PageError::Allocation)?;
        words.resize(required as usize / 4, 0);
        let mut cursor = header as usize / 4;
        for (index, &brick) in bricks.iter().enumerate() {
            let p = plan(brick, alignment)?;
            let entry = index * 4;
            words[entry] = generation;
            words[entry + 1] = (p.cost.encoding as u32) | (u32::from(p.oct8_mask) << 8);
            words[entry + 2] = cursor as u32;
            if let Some(cells) = brick {
                match p.cost.encoding {
                    Encoding::Uniform => words[entry + 3] = u32::from(cells[0]),
                    Encoding::Dense => {
                        for (i, &cell) in cells.iter().enumerate() {
                            words[cursor + i / 4] |= u32::from(cell) << ((i % 4) * 8);
                        }
                    },
                    Encoding::Packed => {
                        let mut palette_base = cursor;
                        if p.has_mask64 {
                            words[cursor] = p.oct64_mask as u32;
                            words[cursor + 1] = (p.oct64_mask >> 32) as u32;
                            palette_base += 2;
                        }
                        let mut ids = [0u32; 256];
                        for (i, &color) in p.colors.iter().enumerate() {
                            ids[color as usize] = i as u32;
                            words[palette_base + i / 4] |= u32::from(color) << ((i % 4) * 8);
                        }
                        let mask_flag = if p.has_mask64 { 1u32 << 16 } else { 0 };
                        words[entry + 3] = p.bits | ((p.colors.len() as u32) << 8) | mask_flag;
                        let planes = palette_base + p.colors.len().div_ceil(4);
                        for (i, &cell) in cells.iter().enumerate() {
                            let id = ids[cell as usize];
                            for bit in 0..p.bits as usize {
                                words[planes + bit * 16 + i / 32] |= ((id >> bit) & 1) << (i % 32);
                            }
                        }
                    },
                    _ => {},
                }
            }
            cursor += ((p.cost.payload_bytes + p.cost.padding_bytes) / 4) as usize;
        }
        let words = words.into_boxed_slice();
        self.usage
            .try_update(Ordering::AcqRel, Ordering::Acquire, |value| {
                value.checked_add(required).filter(|&n| n <= budget)
            })
            .map_err(|held| PageError::Missing {
                required,
                held,
                budget,
            })?;
        Ok(Candidate(Arc::new(Pages {
            usage: self.usage.clone(),
            extent,
            generation,
            words,
        })))
    }
    pub fn publish(&mut self, candidate: Candidate) -> Result<Arc<Pages>, PageError> {
        let Candidate(pages) = candidate;
        if !Arc::ptr_eq(&self.usage, &pages.usage)
            || Some(pages.generation) != self.generation().checked_add(1)
        {
            return Err(PageError::Stale);
        }
        self.current = Some(pages.clone());
        Ok(pages)
    }
}

impl Candidate {
    pub fn pages(&self) -> &Pages {
        &self.0
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Trace {
    Resolved(BrickTrace),
    Missing([i32; 3]),
    Stale,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pick {
    pub generation: u32,
    pub placement: u32,
    pub trace: Trace,
}

impl Pages {
    pub fn bytes(&self) -> u64 {
        self.words.len() as u64 * 4
    }
    pub fn words(&self) -> &[u32] {
        &self.words
    }
    pub fn generation(&self) -> u32 {
        self.generation
    }
    pub fn space(&self, origin: [i16; 3], placement: u32) -> BrickTraceSpace {
        BrickTraceSpace {
            world_min: [
                f32::from(origin[0]) * 8.0,
                f32::from(origin[1]) * 8.0,
                f32::from(origin[2]) * 8.0,
                0.0,
            ],
            pointer_extent: [self.extent[0], self.extent[1], self.extent[2], 0],
            atlas_slots: [0, 0, 0, placement],
            pointer_base: [0, 0, 0, self.generation],
        }
    }
    pub fn extent(&self) -> [u32; 3] {
        self.extent
    }
    pub fn sample(&self, local: [u32; 3]) -> Option<u8> {
        match self.probe(local, 0) {
            Probe::Solid(m) => Some(m),
            Probe::Empty(_) => Some(0),
            Probe::Missing => None,
        }
    }
    fn probe(&self, local: [u32; 3], skip_material: u8) -> Probe {
        let [x, y, z] = local;
        let [sx, sy, sz] = self.extent;
        if x / 8 >= sx || y / 8 >= sy || z / 8 >= sz {
            return Probe::Empty(8);
        }
        let entry = ((y / 8 * sz + z / 8) * sx + x / 8) as usize * 4;
        let Some(&[generation, kind_word, offset, data]): Option<&[u32; 4]> =
            self.words.get(entry..entry + 4).and_then(|s| s.try_into().ok())
        else {
            return Probe::Missing;
        };
        if generation != self.generation {
            return Probe::Missing;
        }
        let kind = kind_word & 255;
        let oct8_mask = ((kind_word >> 8) & 255) as u8;
        match kind {
            1 => return Probe::Empty(8),
            2 => {
                let m = data as u8;
                return if m == 0 || (skip_material != 0 && m == skip_material) {
                    Probe::Empty(8)
                } else {
                    Probe::Solid(m)
                };
            },
            3 | 4 => {},
            _ => return Probe::Missing,
        }
        let wx = x % 8;
        let wy = y % 8;
        let wz = z % 8;
        let oct8 = ((wy / 4) * 2 + (wz / 4)) * 2 + (wx / 4);
        if oct8_mask != 0 && ((oct8_mask >> oct8) & 1) == 0 {
            return Probe::Empty(4);
        }
        let i = ((wy * 8 + wz) * 8 + wx) as usize;
        let mut palette_base = offset as usize;
        let byte = |base: usize, k: usize| {
            self.words
                .get(base + k / 4)
                .map(|word| (word >> ((k % 4) * 8)) as u8)
        };
        let found = if kind == 3 {
            let has_mask64 = (data & (1 << 16)) != 0;
            if has_mask64 {
                let Some(&lo) = self.words.get(palette_base) else {
                    return Probe::Missing;
                };
                let Some(&hi) = self.words.get(palette_base + 1) else {
                    return Probe::Missing;
                };
                let oct64 = ((wy / 2) * 4 + (wz / 2)) * 4 + (wx / 2);
                let mask_word = if oct64 < 32 { lo } else { hi };
                if ((mask_word >> (oct64 % 32)) & 1) == 0 {
                    return Probe::Empty(2);
                }
                palette_base += 2;
            }
            let count = ((data >> 8) & 255) as usize;
            let bits = (data & 255) as usize;
            if !(2..=64).contains(&count) || bits > 6 {
                return Probe::Missing;
            }
            let planes = palette_base + count.div_ceil(4);
            let mut id = 0usize;
            for bit in 0..bits {
                let Some(&word) = self.words.get(planes + bit * 16 + i / 32) else {
                    return Probe::Missing;
                };
                id |= (((word >> (i % 32)) & 1) as usize) << bit;
            }
            if id < count {
                byte(palette_base, id)
            } else {
                None
            }
        } else {
            byte(palette_base, i)
        };
        match found {
            Some(m) if m == 0 || (skip_material != 0 && m == skip_material) => Probe::Empty(1),
            Some(m) => Probe::Solid(m),
            None => Probe::Missing,
        }
    }
    pub fn trace(
        &self,
        space: &BrickTraceSpace,
        eye: [f32; 3],
        direction: [f32; 3],
        far: f32,
        cut_y: i32,
    ) -> Pick {
        self.trace_skip(space, eye, direction, far, cut_y, 0)
    }
    pub fn trace_skip(
        &self,
        space: &BrickTraceSpace,
        eye: [f32; 3],
        direction: [f32; 3],
        far: f32,
        cut_y: i32,
        skip_material: u8,
    ) -> Pick {
        let generation = space.pointer_base[3];
        let trace = if generation != self.generation || space.pointer_extent[..3] != self.extent {
            Trace::Stale
        } else {
            match checked_walk_probe(space, eye, direction, far, cut_y, |voxel| {
                let local: [i32; 3] =
                    std::array::from_fn(|axis| voxel[axis] - space.world_min[axis] as i32);
                if local.iter().any(|v| *v < 0) {
                    return Probe::Empty(8);
                }
                self.probe(local.map(|v| v as u32), skip_material)
            }) {
                Ok(trace) => Trace::Resolved(trace),
                Err(at) => Trace::Missing(at),
            }
        };
        Pick {
            generation,
            placement: space.atlas_slots[3],
            trace,
        }
    }
}
