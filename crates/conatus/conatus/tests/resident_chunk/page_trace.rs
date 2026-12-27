use modulus::{
    BrickTrace,
    pages::{Directory, Limits, Trace},
};
use wgpu::util::DeviceExt;

#[test]
fn packed_materials_and_missing_coverage_match_the_device_walk() {
    let _device_test = super::DEVICE_TEST.lock().unwrap_or_else(|e| e.into_inner());
    let Some(setup) = super::setup() else {
        eprintln!("skipping page trace without a wgpu adapter");
        return;
    };
    let device = setup.device;
    let queue = setup.queue;
    let mut pool = Directory::new(Limits {
        budget: 1 << 20,
        max_binding: 1 << 20,
        max_entries: 512,
        alignment: 16,
    });
    let ridge = std::array::from_fn(|i| if i % 8 == 5 { 202u8 } else { 0u8 });
    let noise = std::array::from_fn(|i| i as u8);
    let clear = [0u8; 512];
    let flat = [229u8; 512];
    let refs = [Some(&clear), Some(&ridge), Some(&flat), Some(&noise), None];
    let next = pool.stage(0, [1, 1, 5], &refs).unwrap();
    let pages = pool.publish(next).unwrap();
    let input = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        contents: bytemuck::cast_slice(pages.words()),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let output = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 96,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let read = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 96,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let code = String::from(modulus::PAGE_DDA_WGSL)
        + r#"
@group(0) @binding(1) var<storage,read_write> result:array<vec4<u32>>;
@compute @workgroup_size(1) fn test_trace(@builtin(global_invocation_id) gid:vec3<u32>){
    let space=BrickTraceSpace(vec4(0.0),vec4(1u,1u,5u,0u),vec4(0u,0u,0u,7u),vec4(0u,0u,0u,1u));
    if (gid.x < 5u) {
        let h=brick_walk(space,7,20.,vec3(0.5,0.5,f32(gid.x*8u)+0.5),vec3(1.,0.,0.));
        result[gid.x]=vec4(h.status,h.hit.material,u32(h.voxel.x),h.placement);
    } else {
        let h=brick_walk_skip(space,7,229u,60.,vec3(3.5,3.5,0.5),vec3(0.05,0.02,1.0));
        result[gid.x]=vec4(h.status,h.hit.material,u32(h.voxel.z),h.placement);
    }
}
"#;
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(code.into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &module,
        entry_point: Some("test_trace"),
        compilation_options: Default::default(),
        cache: None,
    });
    let layout = pipeline.get_bind_group_layout(0);
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: input.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: output.as_entire_binding(),
            },
        ],
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(6, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&output, 0, &read, 0, 96);
    let index = queue.submit([encoder.finish()]);
    read.slice(..)
        .map_async(wgpu::MapMode::Read, |result| result.unwrap());
    device
        .poll(wgpu::PollType::Wait {
            submission_index: Some(index),
            timeout: None,
        })
        .unwrap();
    let bytes = read.slice(..).get_mapped_range().unwrap();
    let results: &[[u32; 4]] = bytemuck::cast_slice(&bytes);
    for (row, actual) in results[..5].iter().enumerate() {
        let pick = pages.trace(
            &pages.space([0; 3], 7),
            [0.5, 0.5, (row * 8) as f32 + 0.5],
            [1., 0., 0.],
            20.,
            7,
        );
        let expected = match pick.trace {
            Trace::Resolved(BrickTrace::Clear) => [0, 0, 0, 7],
            Trace::Missing(cell) => [2, 0, cell[0] as u32, 7],
            Trace::Resolved(BrickTrace::Hit(hit)) => {
                [1, u32::from(hit.material), hit.voxel[0] as u32, 7]
            },
            _ => panic!(),
        };
        assert_eq!(*actual, expected);
    }
    let oblique_skip = pages.trace_skip(
        &pages.space([0; 3], 7),
        [3.5, 3.5, 0.5],
        [0.05, 0.02, 1.0],
        60.,
        7,
        229,
    );
    let expected_skip = match oblique_skip.trace {
        Trace::Resolved(BrickTrace::Hit(hit)) => {
            [1, u32::from(hit.material), hit.voxel[2] as u32, 7]
        },
        other => panic!("expected oblique skip hit, got {other:?}"),
    };
    assert_eq!(results[5], expected_skip);
    println!(
        "device={:?} directory_and_payload={} returned={}",
        setup.backend,
        pages.bytes(),
        bytes.len()
    );
}
