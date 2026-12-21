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

        let handle = self
            .compute()
            .create_from_slice(bytemuck::cast_slice(values));
        self.planes.insert(
            id,
            ResidentPlane {
                handle,
                layout,
                class,
            },
        );
        Ok(())
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "the queue, plane, two stamps, byte range, and dirty publication are distinct validation inputs"
    )]
    pub fn commit_plane_patch<T: ResidentElement>(
        &mut self,
        queue: &wgpu::Queue,
        id: &PlaneId,
        expected_stamp: ChunkStamp,
        element_offset: usize,
        values: &[T],
        committed_stamp: ChunkStamp,
        dirty_regions: Vec<DirtyRegion>,
    ) -> Result<(), ResidentChunkError> {
        self.commit_plane_patches(
            queue,
            id,
            expected_stamp,
            &[PlanePatch::new(element_offset, values)],
            committed_stamp,
            dirty_regions,
        )
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "the queue, plane, two stamps, sparse ranges, and dirty publication are distinct validation inputs"
    )]
    pub fn commit_plane_patches<T: ResidentElement>(
        &mut self,
        queue: &wgpu::Queue,
        id: &PlaneId,
        expected_stamp: ChunkStamp,
        patches: &[PlanePatch<'_, T>],
        committed_stamp: ChunkStamp,
        dirty_regions: Vec<DirtyRegion>,
    ) -> Result<(), ResidentChunkError> {
        if patches.is_empty() {
            return Err(ResidentChunkError::EmptyPatchBatch { plane: id.clone() });
        }
        let writes = patches
            .iter()
            .map(|p| PlaneWrite::new(id, p.element_offset, p.values))
            .collect::<Vec<_>>();
        self.publish(
            queue,
            expected_stamp,
            &writes,
            committed_stamp,
            dirty_regions,
        )
        .map(|_| ())
    }

    pub fn raw_kernel_view(&self, id: &PlaneId) -> Result<RawKernelView, ResidentChunkError> {
        let plane = self.plane(id)?;
        let allocation = self.allocation(&plane.handle)?;
        Ok(RawKernelView {
            allocation,
            layout: plane.layout,
            class: plane.class,
            stamp: self.stamp,
            _lease: plane.handle.clone(),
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
        let allocation = self.allocation(&plane.handle)?;
        let primitive = CubeTensor::new_contiguous(
            self.compute().clone(),
            self.client.device.clone().into(),
            Shape::new(plane.layout.shape),
            plane.handle.clone(),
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
