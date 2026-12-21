use super::*;
use wgpu::util::DeviceExt;

pub struct PlaneWrite<'a> {
    id: &'a PlaneId,
    element_type: PlaneElementType,
    offset: usize,
    bytes: &'a [u8],
}

impl<'a> PlaneWrite<'a> {
    pub fn new<T: ResidentElement>(id: &'a PlaneId, offset: usize, values: &'a [T]) -> Self {
        Self {
            id,
            element_type: T::ELEMENT_TYPE,
            offset,
            bytes: bytemuck::cast_slice(values),
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Publication {
    pub uploaded: u64,
    pub replaced: u64,
    pub scratch: u64,
    pub fences: u32,
}

impl BufferIdentity {
    fn valid_range(&self, n: u64) -> bool {
        self.offset.is_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT)
            && self.size >= n
            && self
                .offset
                .checked_add(n)
                .is_some_and(|end| end <= self.buffer.size())
    }
}

type Ranges<'a> = BTreeMap<&'a PlaneId, Vec<(usize, usize, usize)>>;

impl<I> ResidentChunk<I> {
    pub fn commit_bundle(
        &mut self,
        queue: &wgpu::Queue,
        identity: &I,
        expected: ChunkStamp,
        writes: &[PlaneWrite<'_>],
        committed: ChunkStamp,
        dirty: Vec<DirtyRegion>,
    ) -> Result<Publication, ResidentChunkError>
    where
        I: PartialEq,
    {
        if identity != &self.identity {
            return Err(ResidentChunkError::WrongIdentity);
        }
        self.publish(queue, expected, writes, committed, dirty)
    }

    fn ranges<'a>(&self, writes: &[PlaneWrite<'a>]) -> Result<Ranges<'a>, ResidentChunkError> {
        if writes.is_empty() {
            return Err(ResidentChunkError::EmptyBundle);
        }
        let mut planes = Ranges::new();
        for (index, w) in writes.iter().enumerate() {
            let id = w.id;
            let layout = self.plane(id)?.layout;
            if layout.element_type != w.element_type {
                return Err(ResidentChunkError::PatchElementType {
                    plane: id.clone(),
                    expected: layout.element_type,
                    actual: w.element_type,
                });
            }
            let overflow = || ResidentChunkError::PatchRangeOverflow { plane: id.clone() };
            let start = w
                .offset
                .checked_mul(w.element_type.byte_width())
                .ok_or_else(overflow)?;
            let end = start.checked_add(w.bytes.len()).ok_or_else(overflow)?;
            if start == end || end > layout.byte_len() {
                return Err(ResidentChunkError::PatchRange {
                    plane: id.clone(),
                    byte_offset: start,
                    byte_len: w.bytes.len(),
                    plane_byte_len: layout.byte_len(),
                });
            }
            let align = wgpu::COPY_BUFFER_ALIGNMENT as usize;
            if !start.is_multiple_of(align)
                || !end.is_multiple_of(align)
                || !layout.byte_len().is_multiple_of(align)
            {
                return Err(ResidentChunkError::UnalignedPatch {
                    plane: id.clone(),
                    byte_offset: start,
                    byte_len: w.bytes.len(),
                    required_alignment: align,
                });
            }
            planes.entry(id).or_default().push((start, end, index));
        }
        for (id, ranges) in &mut planes {
            ranges.sort_unstable();
            for pair in ranges.windows(2) {
                if pair[0].1 > pair[1].0 {
                    return Err(ResidentChunkError::OverlappingPatches {
                        plane: (*id).clone(),
                        first_index: pair[0].2,
                        second_index: pair[1].2,
                    });
                }
            }
        }
        Ok(planes)
    }

    pub(super) fn publish(
        &mut self,
        queue: &wgpu::Queue,
        expected: ChunkStamp,
        writes: &[PlaneWrite<'_>],
        committed: ChunkStamp,
        dirty: Vec<DirtyRegion>,
    ) -> Result<Publication, ResidentChunkError> {
        if self.stamp != expected {
            return Err(ResidentChunkError::StaleStamp {
                expected,
                actual: self.stamp,
            });
        }
        if committed.revision <= expected.revision
            || committed.valid_read_epoch <= expected.valid_read_epoch
        {
            return Err(ResidentChunkError::NonAdvancingStamp {
                previous: expected,
                committed,
            });
        }
        let device = self
            .client
            .wgpu_device
            .as_ref()
            .filter(|_| self.client.queue.as_ref() == Some(queue))
            .ok_or(ResidentChunkError::WrongQueue)?;
        for region in &dirty {
            if region.extent.contains(&0)
                || (0..3).any(|i| {
                    region.origin[i]
                        .checked_add(region.extent[i])
                        .is_none_or(|end| end > self.bounds.extent[i])
                })
            {
                return Err(ResidentChunkError::DirtyRegionOutOfBounds {
                    region: *region,
                    chunk_extent: self.bounds.extent,
                });
            }
        }
        let planes = self.ranges(writes)?;
        let mut transfers = Vec::new();
        let mut stats = Publication::default();
        for (id, ranges) in planes {
            let plane = self.plane(id)?;
            let len = plane.layout.byte_len();
            let next = self.compute().empty(len);
            let old = self.allocation(&plane.handle)?;
            let new = self.allocation(&next)?;
            let bytes = len as u64;
            if !old.valid_range(bytes)
                || !new.valid_range(bytes)
                || (old.same_buffer(&new) && old.offset.abs_diff(new.offset) < bytes)
            {
                return Err(ResidentChunkError::Resource(
                    "invalid or aliased plane allocation".into(),
                ));
            }
            stats.replaced += bytes;
            transfers.push((id, ranges, next, old, new, bytes));
        }
        let mut commands = device.create_command_encoder(&Default::default());
        for (_, ranges, _, old, new, bytes) in &transfers {
            let scratch = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("resident plane publication"),
                size: *bytes,
                usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            stats.scratch += bytes;
            commands.copy_buffer_to_buffer(old.buffer(), old.offset(), &scratch, 0, *bytes);
            for &(start, end, index) in ranges {
                let patch = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("resident plane patch"),
                    contents: writes[index].bytes,
                    usage: wgpu::BufferUsages::COPY_SRC,
                });
                stats.uploaded += (end - start) as u64;
                commands.copy_buffer_to_buffer(
                    &patch,
                    0,
                    &scratch,
                    start as u64,
                    (end - start) as u64,
                );
            }
            commands.copy_buffer_to_buffer(&scratch, 0, new.buffer(), new.offset(), *bytes);
        }
        let submission = queue.submit([commands.finish()]);
        let status = device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(submission),
                timeout: None,
            })
            .map_err(|e| ResidentChunkError::Resource(e.to_string()))?;
        if !status.wait_finished() {
            return Err(ResidentChunkError::Resource(
                "publication awaits device completion".into(),
            ));
        }
        stats.fences = 1;
        for (id, _, next, _, _, _) in transfers {
            self.planes.get_mut(id).unwrap().handle = next;
        }
        self.stamp = committed;
        self.dirty_regions = dirty;
        Ok(stats)
    }
}
