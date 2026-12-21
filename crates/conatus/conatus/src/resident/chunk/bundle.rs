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

impl Publication {
    pub fn working_bytes(self) -> Result<u64, ResidentChunkError> {
        self.replaced
            .checked_add(self.scratch)
            .and_then(|bytes| bytes.checked_add(self.uploaded))
            .ok_or(ResidentChunkError::PublicationOverflow)
    }
}

pub struct PlaneBundle<'a, I> {
    pub identity: &'a I,
    pub expected: ChunkStamp,
    pub writes: &'a [PlaneWrite<'a>],
    pub committed: ChunkStamp,
    pub dirty: Vec<DirtyRegion>,
    pub max_extra_bytes: u64,
}

type Ranges<'a> = BTreeMap<&'a PlaneId, Vec<(usize, usize, usize)>>;

#[derive(Clone, Copy)]
struct Span {
    write: usize,
    source: usize,
    target: usize,
    len: usize,
}

type Pages<'a> = BTreeMap<(&'a PlaneId, usize), Vec<Span>>;

impl<I> ResidentChunk<I> {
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

    fn plan<'a>(
        &self,
        writes: &[PlaneWrite<'a>],
    ) -> Result<(Pages<'a>, Publication), ResidentChunkError> {
        let mut pages = Pages::new();
        let mut stats = Publication::default();
        for (id, ranges) in self.ranges(writes)? {
            let table = &self.plane(id)?.pages;
            for (start, end, write) in ranges {
                let mut at = start;
                while at < end {
                    let page = at / table.page_bytes;
                    let target = at % table.page_bytes;
                    let len = (end - at).min(table.page_bytes - target);
                    let fragments = pages.entry((id, page)).or_default();
                    if fragments.is_empty() {
                        let bytes = table.size(page) as u64;
                        stats.replaced = stats
                            .replaced
                            .checked_add(bytes)
                            .ok_or(ResidentChunkError::PublicationOverflow)?;
                        stats.scratch = stats.scratch.max(bytes);
                    }
                    fragments.push(Span {
                        write,
                        source: at - start,
                        target,
                        len,
                    });
                    stats.uploaded = stats
                        .uploaded
                        .checked_add(len as u64)
                        .ok_or(ResidentChunkError::PublicationOverflow)?;
                    at += len;
                }
            }
        }
        Ok((pages, stats))
    }

    fn stage(
        &self,
        device: &wgpu::Device,
        changes: Pages<'_>,
        writes: &[PlaneWrite<'_>],
        scratch_bytes: u64,
    ) -> Result<(BTreeMap<PlaneId, ResidentPlane>, wgpu::CommandBuffer), ResidentChunkError> {
        let scratch = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("resident publication scratch"),
            size: scratch_bytes,
            usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut commands = device.create_command_encoder(&Default::default());
        let mut replacements = BTreeMap::new();
        for ((id, index), fragments) in changes {
            let plane = self.plane(id)?;
            let len = plane.pages.size(index);
            let next = pages::Page::new(self, self.compute().empty(len), len)?;
            let old = &plane.pages.page(index).allocation;
            let new = &next.allocation;
            let bytes = len as u64;
            if old.same_buffer(new) && old.offset.abs_diff(new.offset) < bytes {
                return Err(ResidentChunkError::InvalidCopy);
            }
            commands.copy_buffer_to_buffer(old.buffer(), old.offset(), &scratch, 0, bytes);
            for span in fragments {
                let patch = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("resident plane patch"),
                    contents: &writes[span.write].bytes[span.source..span.source + span.len],
                    usage: wgpu::BufferUsages::COPY_SRC,
                });
                commands.copy_buffer_to_buffer(
                    &patch,
                    0,
                    &scratch,
                    span.target as u64,
                    span.len as u64,
                );
            }
            commands.copy_buffer_to_buffer(&scratch, 0, new.buffer(), new.offset(), bytes);
            replacements
                .entry(id.clone())
                .or_insert_with(|| plane.clone())
                .pages
                .replace(index, next);
        }
        Ok((replacements, commands.finish()))
    }

    pub fn commit_bundle(
        &mut self,
        queue: &wgpu::Queue,
        bundle: PlaneBundle<'_, I>,
    ) -> Result<Publication, ResidentChunkError>
    where
        I: PartialEq,
    {
        let PlaneBundle {
            identity,
            expected,
            writes,
            committed,
            dirty,
            max_extra_bytes,
        } = bundle;
        if identity != &self.identity {
            return Err(ResidentChunkError::WrongIdentity);
        }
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
        let (changes, mut stats) = self.plan(writes)?;
        let required = stats.working_bytes()?;
        if required > max_extra_bytes {
            return Err(ResidentChunkError::PublicationBudget {
                required,
                available: max_extra_bytes,
            });
        }
        let (replacements, commands) = self.stage(device, changes, writes, stats.scratch)?;
        let submission = queue.submit([commands]);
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
        self.planes.extend(replacements);
        self.stamp = committed;
        self.dirty_regions = dirty;
        Ok(stats)
    }
}
