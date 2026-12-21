use super::*;

impl<I> ResidentChunk<I> {
    pub fn new(
        client: ResidentClient,
        identity: I,
        bounds: ChunkBounds,
        revision: u64,
        valid_read_epoch: ReadEpoch,
        dirty_regions: Vec<DirtyRegion>,
    ) -> Self {
        Self {
            client,
            identity,
            bounds,
            stamp: ChunkStamp {
                revision,
                valid_read_epoch,
            },
            dirty_regions,
            planes: BTreeMap::new(),
        }
    }

    pub fn identity(&self) -> &I {
        &self.identity
    }

    pub const fn bounds(&self) -> ChunkBounds {
        self.bounds
    }

    pub const fn stamp(&self) -> ChunkStamp {
        self.stamp
    }

    pub fn dirty_regions(&self) -> &[DirtyRegion] {
        &self.dirty_regions
    }

    pub fn plane_ids(&self) -> impl ExactSizeIterator<Item = &PlaneId> {
        self.planes.keys()
    }

    pub fn insert_plane<T: ResidentElement>(
        &mut self,
        id: PlaneId,
        class: PlaneClass,
        shape: [usize; 3],
        values: &[T],
    ) -> Result<(), ResidentChunkError> {
        let bytes = PlaneLayout::contiguous::<T>(shape)?.byte_len();
        self.store_plane(id, class, shape, values, bytes)
    }

    pub fn insert_paged_plane<T: ResidentElement>(
        &mut self,
        id: PlaneId,
        class: PlaneClass,
        shape: [usize; 3],
        values: &[T],
        page_bytes: usize,
    ) -> Result<(), ResidentChunkError> {
        for bytes in [page_bytes, PlaneLayout::contiguous::<T>(shape)?.byte_len()] {
            if bytes == 0 || !bytes.is_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT as usize) {
                return Err(ResidentChunkError::PageSize { bytes });
            }
        }
        self.store_plane(id, class, shape, values, page_bytes)
    }

    fn store_plane<T: ResidentElement>(
        &mut self,
        id: PlaneId,
        class: PlaneClass,
        shape: [usize; 3],
        values: &[T],
        page_bytes: usize,
    ) -> Result<(), ResidentChunkError> {
        if self.planes.contains_key(&id) {
            return Err(ResidentChunkError::DuplicatePlane(id));
        }
        let layout = PlaneLayout::contiguous::<T>(shape)?;
        let expected = layout.element_count();
        if values.len() != expected {
            return Err(ResidentChunkError::ElementCount {
                plane: id,
                expected,
                actual: values.len(),
            });
        }

        let handles = bytemuck::cast_slice(values)
            .chunks(page_bytes)
            .map(|bytes| self.compute().create_from_slice(bytes))
            .collect::<Vec<_>>();
        let pages = pages::PageTable::new(self, handles, layout.byte_len(), page_bytes)?;
        self.planes.insert(
            id,
            ResidentPlane {
                pages,
                layout,
                class,
            },
        );
        Ok(())
    }

    pub fn raw_kernel_view(&self, id: &PlaneId) -> Result<RawKernelView, ResidentChunkError> {
        let plane = self.plane(id)?;
        let page = plane.pages.only(id)?;
        Ok(RawKernelView {
            allocation: page.allocation.clone(),
            layout: plane.layout,
            class: plane.class,
            stamp: self.stamp,
            _lease: page.handle.clone(),
        })
    }

    #[cfg(feature = "burn")]
    pub fn burn_f32_view(&self, id: &PlaneId) -> Result<BurnTensorView, ResidentChunkError> {
        let plane = self.plane(id)?;
        if plane.layout.element_type != PlaneElementType::F32 {
            return Err(ResidentChunkError::BurnElementType {
                plane: id.clone(),
                actual: plane.layout.element_type,
            });
        }
        let page = plane.pages.only(id)?;
        let allocation = page.allocation.clone();
        let primitive = CubeTensor::new_contiguous(
            self.compute().clone(),
            self.client.device.clone().into(),
            Shape::new(plane.layout.shape),
            page.handle.clone(),
            DType::F32,
        );
        let tensor = Tensor::from_primitive::<Wgpu>(primitive);
        Ok(BurnTensorView {
            tensor,
            allocation,
            layout: plane.layout,
            class: plane.class,
            stamp: self.stamp,
        })
    }

    pub(super) fn compute(&self) -> &Client {
        &self.client.compute
    }

    pub(super) fn plane(&self, id: &PlaneId) -> Result<&ResidentPlane, ResidentChunkError> {
        self.planes
            .get(id)
            .ok_or_else(|| ResidentChunkError::UnknownPlane(id.clone()))
    }

    pub(super) fn allocation(&self, handle: &Handle) -> Result<BufferIdentity, ResidentChunkError> {
        let managed = self
            .compute()
            .get_resource::<cubecl::wgpu::WgpuServer<cubecl::wgpu::AutoCompiler>>(handle.clone())
            .map_err(|error| ResidentChunkError::Resource(error.to_string()))?;
        let resource = managed.resource();
        Ok(BufferIdentity {
            buffer: resource.buffer.clone(),
            offset: resource.offset,
            size: resource.size,
        })
    }
}
