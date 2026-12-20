#[derive(Clone, Debug, Default)]
pub struct DeviceNeeds {
    pub required_features: wgpu::Features,
    pub optional_features: wgpu::Features,
    pub limits: Option<wgpu::Limits>,
}

#[derive(Clone, Debug)]
pub struct HostDevice {
    pub instance: wgpu::Instance,
    pub adapter: wgpu::Adapter,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
}
