use super::*;

#[derive(Debug, Clone)]
pub(super) struct Page {
    pub(super) handle: Handle,
    pub(super) allocation: BufferIdentity,
}

impl Page {
    pub(super) fn new<I>(
        chunk: &ResidentChunk<I>,
        handle: Handle,
        len: usize,
    ) -> Result<Self, ResidentChunkError> {
        let allocation = chunk.allocation(&handle)?;
        let offset = allocation.offset();
        let bytes = len as u64;
        if !offset.is_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT)
            || bytes > allocation.size()
            || offset
                .checked_add(bytes)
                .is_none_or(|end| end > allocation.buffer().size())
        {
            return Err(ResidentChunkError::InvalidCopy);
        }
        Ok(Self { handle, allocation })
    }
}

#[derive(Clone, Debug)]
enum Node {
    Leaf(Page),
    Branch { left: Arc<Node>, right: Arc<Node> },
}

impl Node {
    fn build(pages: &mut impl Iterator<Item = Page>, count: usize) -> Arc<Self> {
        if count == 1 {
            Arc::new(Self::Leaf(pages.next().unwrap()))
        } else {
            let half = count / 2;
            Arc::new(Self::Branch {
                left: Self::build(pages, half),
                right: Self::build(pages, count - half),
            })
        }
    }

    fn at(&self, count: usize, index: usize) -> &Page {
        match self {
            Self::Leaf(page) => page,
            Self::Branch { left, right } => {
                let half = count / 2;
                if index < half {
                    left.at(half, index)
                } else {
                    right.at(count - half, index - half)
                }
            },
        }
    }

    fn replace(current: &mut Arc<Self>, count: usize, index: usize, page: Page) {
        if count == 1 {
            *current = Arc::new(Self::Leaf(page));
            return;
        }
        let Self::Branch { left, right } = Arc::make_mut(current) else {
            unreachable!();
        };
        let half = count / 2;
        if index < half {
            Self::replace(left, half, index, page);
        } else {
            Self::replace(right, count - half, index - half, page);
        }
    }
}

#[derive(Clone, Debug)]
pub(super) struct PageTable {
    root: Arc<Node>,
    count: usize,
    len: usize,
    pub(super) page_bytes: usize,
}

impl PageTable {
    pub(super) fn new<I>(
        chunk: &ResidentChunk<I>,
        handles: Vec<Handle>,
        len: usize,
        page_bytes: usize,
    ) -> Result<Self, ResidentChunkError> {
        let count = handles.len();
        let pages = handles
            .into_iter()
            .enumerate()
            .map(|(i, handle)| Page::new(chunk, handle, page_bytes.min(len - i * page_bytes)))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            root: Node::build(&mut pages.into_iter(), count),
            count,
            len,
            page_bytes,
        })
    }

    pub(super) fn only(&self, id: &PlaneId) -> Result<&Page, ResidentChunkError> {
        if self.count != 1 {
            return Err(ResidentChunkError::NonContiguous { plane: id.clone() });
        }
        Ok(self.page(0))
    }

    pub(super) fn page(&self, index: usize) -> &Page {
        self.root.at(self.count, index)
    }

    pub(super) fn size(&self, index: usize) -> usize {
        self.page_bytes.min(self.len - index * self.page_bytes)
    }

    pub(super) fn replace(&mut self, index: usize, page: Page) {
        Node::replace(&mut self.root, self.count, index, page);
    }
}

#[derive(Debug, Clone)]
pub struct PagedView {
    pages: PageTable,
    layout: PlaneLayout,
    class: PlaneClass,
    stamp: ChunkStamp,
}

impl<I> ResidentChunk<I> {
    pub fn paged_view(&self, id: &PlaneId) -> Result<PagedView, ResidentChunkError> {
        let plane = self.plane(id)?;
        Ok(PagedView {
            pages: plane.pages.clone(),
            layout: plane.layout,
            class: plane.class,
            stamp: self.stamp,
        })
    }
}

impl PagedView {
    pub const fn layout(&self) -> PlaneLayout {
        self.layout
    }

    pub const fn stamp(&self) -> ChunkStamp {
        self.stamp
    }

    pub const fn class(&self) -> PlaneClass {
        self.class
    }

    pub fn slices(
        &self,
        source_offset: u64,
        len: u64,
    ) -> Result<impl Iterator<Item = wgpu::BufferSlice<'_>> + Clone, ResidentChunkError> {
        let Some(end) = source_offset.checked_add(len) else {
            return Err(ResidentChunkError::InvalidCopy);
        };
        if len == 0
            || end > self.pages.len as u64
            || !source_offset.is_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT)
            || !len.is_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT)
        {
            return Err(ResidentChunkError::InvalidCopy);
        }
        let stride = self.pages.page_bytes;
        let first = source_offset as usize / stride;
        let last = (end - 1) as usize / stride;
        Ok((first..=last).map(move |i| {
            let base = (i * stride) as u64;
            let source = &self.pages.page(i).allocation;
            let start = source_offset.saturating_sub(base);
            let limit = (end - base).min(stride as u64);
            source
                .buffer()
                .slice(source.offset() + start..source.offset() + limit)
        }))
    }

    pub fn copy_range(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        source_offset: u64,
        destination: &wgpu::Buffer,
        dest_offset: u64,
        len: u64,
    ) -> Result<(), ResidentChunkError> {
        let pieces = self.slices(source_offset, len)?;
        if !dest_offset.is_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT)
            || !destination.usage().contains(wgpu::BufferUsages::COPY_DST)
            || dest_offset
                .checked_add(len)
                .is_none_or(|limit| limit > destination.size())
            || pieces.clone().any(|piece| piece.buffer() == destination)
        {
            return Err(ResidentChunkError::InvalidCopy);
        }
        let mut at = dest_offset;
        for piece in pieces {
            encoder.copy_buffer_to_buffer(
                piece.buffer(),
                piece.offset(),
                destination,
                at,
                piece.size(),
            );
            at += piece.size();
        }
        Ok(())
    }
}
