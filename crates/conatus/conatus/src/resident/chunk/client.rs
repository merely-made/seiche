use super::*;

impl ResidentClient {
    pub fn init(setup: WgpuSetup) -> Self {
        let wgpu_device = setup.device.clone();
        let queue = setup.queue.clone();
        let device = init_device(setup, RuntimeOptions::default());
        Self {
            wgpu_device: Some(wgpu_device),
            queue: Some(queue),
            ..Self::from_registered_device(device)
        }
    }

    pub fn from_wgpu(
        instance: wgpu::Instance,
        adapter: wgpu::Adapter,
        device: wgpu::Device,
        queue: wgpu::Queue,
    ) -> Self {
        let backend = adapter.get_info().backend;
        Self::init(WgpuSetup {
            instance,
            adapter,
            device,
            queue,
            backend,
        })
    }

    pub fn from_registered_device(device: WgpuDevice) -> Self {
        let compute = cubecl::Device::from(device.clone()).client();
        Self {
            compute,
            device,
            wgpu_device: None,
            queue: None,
            orphans: Arc::default(),
        }
    }

    pub fn compute_client(&self) -> &Client {
        &self.compute
    }

    pub fn bytes_in_use(&self) -> u64 {
        self.compute
            .memory_report(cubecl::MemoryScope::Device)
            .usage()
            .in_use_bytes
    }

    pub fn device(&self) -> &WgpuDevice {
        &self.device
    }

    pub fn poll_device(&self) {
        if let Some(device) = &self.wgpu_device {
            let _ = device.poll(wgpu::PollType::Poll);
        }
        self.reap();
    }

    pub fn adopt(&self, readback: Orphan) {
        if let Ok(mut orphans) = self.orphans.lock() {
            orphans.push(readback);
        }
    }

    pub fn reap(&self) {
        let Ok(mut orphans) = self.orphans.lock() else {
            return;
        };
        let mut context = Context::from_waker(Waker::noop());
        orphans.retain_mut(|readback| readback.as_mut().poll(&mut context).is_pending());
    }

    pub fn orphans(&self) -> usize {
        self.orphans.lock().map_or(0, |orphans| orphans.len())
    }
}
