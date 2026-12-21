#![cfg(feature = "resident")]

use conatus::resident::{
    ChunkBounds, ChunkStamp, DirtyRegion, PlaneBundle, PlaneClass, PlaneElementType, PlaneId,
    PlaneWrite, RawKernelView, ReadEpoch, ResidentChunk, ResidentChunkError, ResidentClient,
};

#[path = "resident_chunk/paged.rs"]
mod paged;

#[path = "resident_chunk/page_trace.rs"]
mod page_trace;

static DEVICE_TEST: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn setup() -> Option<burn::backend::wgpu::WgpuSetup> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::all(),
        flags: wgpu::InstanceFlags::default(),
        memory_budget_thresholds: wgpu::MemoryBudgetThresholds::default(),
        backend_options: wgpu::BackendOptions::default(),
        display: None,
    });
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
        apply_limit_buckets: false,
    }))
    .ok()?;
    let backend = adapter.get_info().backend;
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("conatus resident chunk receipt"),
        ..Default::default()
    }))
    .ok()?;
    Some(burn::backend::wgpu::WgpuSetup {
        instance,
        adapter,
        device,
        queue,
        backend,
    })
}

fn readback(device: &wgpu::Device, queue: &wgpu::Queue, view: &RawKernelView) -> Vec<u8> {
    let lease = view.lease();
    copy_back(device, queue, lease.byte_len(), |encoder, staging| {
        encoder.copy_buffer_to_buffer(lease.buffer, lease.offset, staging, 0, lease.byte_len());
    })
}

fn copy_back(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    size: u64,
    copy: impl FnOnce(&mut wgpu::CommandEncoder, &wgpu::Buffer),
) -> Vec<u8> {
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("conatus resident patch readback"),
        size,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("conatus resident patch readback"),
    });
    copy(&mut encoder, &staging);
    let submission = queue.submit([encoder.finish()]);
    staging.slice(..).map_async(wgpu::MapMode::Read, |_| ());
    device
        .poll(wgpu::PollType::Wait {
            submission_index: Some(submission),
            timeout: None,
        })
        .unwrap();
    let bytes = staging
        .slice(..)
        .get_mapped_range()
        .expect("resident patch readback mapped")
        .to_vec();
    staging.unmap();
    bytes
}

#[test]
fn burn_and_raw_views_are_the_same_cubecl_allocation() {
    let _device_test = DEVICE_TEST.lock().unwrap_or_else(|e| e.into_inner());
    let Some(setup) = setup() else {
        eprintln!("no wgpu adapter: skipping the resident chunk receipt");
        return;
    };
    let client = ResidentClient::init(setup);
    let mut chunk = ResidentChunk::new(
        client,
        "synthetic",
        ChunkBounds {
            origin: [-8, 4, 12],
            extent: [2, 2, 2],
        },
        41,
        ReadEpoch::new(73),
        vec![DirtyRegion {
            origin: [0, 0, 0],
            extent: [2, 2, 2],
        }],
    );
    let temperature = PlaneId::new("temperature").unwrap();
    chunk
        .insert_plane(
            temperature.clone(),
            PlaneClass::Derived,
            [2, 2, 2],
            &[0.0f32, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
        )
        .unwrap();

    let burn = chunk.burn_f32_view(&temperature).unwrap();
    let raw = chunk.raw_kernel_view(&temperature).unwrap();

    assert_eq!(burn.allocation(), raw.allocation());
    assert!(burn.allocation().same_buffer(raw.allocation()));
    assert_eq!(burn.tensor().dims(), [2, 2, 2]);
    assert_eq!(burn.layout().strides, [4, 2, 1]);
    assert_eq!(burn.stamp().revision, 41);
    assert_eq!(burn.stamp().valid_read_epoch, ReadEpoch::new(73));
    assert_eq!(raw.stamp(), burn.stamp());

    let primitive = burn
        .into_tensor()
        .try_into_primitive::<burn_wgpu::Wgpu>()
        .expect("resident tensor is a wgpu tensor");
    let managed = primitive
        .client
        .get_resource::<cubecl::wgpu::WgpuServer<cubecl::wgpu::AutoCompiler>>(
            primitive.handle.clone(),
        )
        .unwrap();
    let resource = managed.resource();
    assert_eq!(&resource.buffer, raw.allocation().buffer());
    assert_eq!(resource.offset, raw.allocation().offset());
    assert_eq!(resource.size, raw.allocation().size());
}

#[test]
fn exact_plane_keeps_its_integer_type_in_the_raw_view() {
    let _device_test = DEVICE_TEST.lock().unwrap_or_else(|e| e.into_inner());
    let Some(setup) = setup() else {
        eprintln!("no wgpu adapter: skipping the resident chunk type receipt");
        return;
    };
    let mut chunk = ResidentChunk::new(
        ResidentClient::init(setup),
        9u64,
        ChunkBounds {
            origin: [0, 0, 0],
            extent: [2, 1, 1],
        },
        5,
        ReadEpoch::new(8),
        Vec::new(),
    );
    let occupancy = PlaneId::new("occupancy").unwrap();
    chunk
        .insert_plane(occupancy.clone(), PlaneClass::Exact, [2, 1, 1], &[0u8, 1])
        .unwrap();

    let raw = chunk.raw_kernel_view(&occupancy).unwrap();
    assert_eq!(raw.layout().element_type, PlaneElementType::U8);
    assert!(matches!(
        chunk.burn_f32_view(&occupancy),
        Err(ResidentChunkError::BurnElementType {
            actual: PlaneElementType::U8,
            ..
        })
    ));
}

#[test]
fn a_lease_reports_the_bytes_its_shape_describes() {
    let _device_test = DEVICE_TEST.lock().unwrap_or_else(|e| e.into_inner());
    let Some(setup) = setup() else {
        eprintln!("no wgpu adapter: skipping the lease receipt");
        return;
    };
    let mut chunk = ResidentChunk::new(
        ResidentClient::init(setup),
        "lease",
        ChunkBounds {
            origin: [0, 0, 0],
            extent: [2, 3, 4],
        },
        7,
        ReadEpoch::new(9),
        Vec::new(),
    );
    let id = PlaneId::new("occupancy").unwrap();
    chunk
        .insert_plane(id.clone(), PlaneClass::Exact, [2, 3, 4], &[1u8; 24])
        .unwrap();

    let view = chunk.raw_kernel_view(&id).unwrap();
    let lease = view.lease();
    assert_eq!(lease.byte_len(), 24);
    assert_eq!(lease.size, 24);
    assert!(lease.fits());
    assert_eq!(lease.shape, [2, 3, 4]);
    assert_eq!(lease.element_type, PlaneElementType::U8);
    assert_eq!(lease.stamp.revision, 7);
    assert_eq!(lease.stamp.valid_read_epoch, ReadEpoch::new(9));
    assert_eq!(lease.buffer, view.allocation().buffer());
    assert_eq!(lease.offset, view.allocation().offset());

    let overshot = conatus::resident::SpatialLease {
        shape: [4, 3, 4],
        ..lease
    };
    assert_eq!(overshot.byte_len(), 48);
    assert!(!overshot.fits());
}

#[test]
fn committed_patch_protects_outstanding_readers_and_restamps_new_views() {
    let _device_test = DEVICE_TEST.lock().unwrap_or_else(|e| e.into_inner());
    let Some(setup) = setup() else {
        eprintln!("no wgpu adapter: skipping the resident patch receipt");
        return;
    };
    let device = setup.device.clone();
    let queue = setup.queue.clone();
    let mut chunk = ResidentChunk::new(
        ResidentClient::init(setup),
        "retained",
        ChunkBounds {
            origin: [0, 0, 0],
            extent: [8, 1, 1],
        },
        12,
        ReadEpoch::new(20),
        Vec::new(),
    );
    let id = PlaneId::new("material").unwrap();
    chunk
        .insert_plane(
            id.clone(),
            PlaneClass::Exact,
            [8, 1, 1],
            &[3u8, 7, 4, 5, 6, 7, 8, 9],
        )
        .unwrap();

    let before = chunk.raw_kernel_view(&id).unwrap();
    let expected = before.stamp();
    let committed = ChunkStamp {
        revision: 13,
        valid_read_epoch: ReadEpoch::new(21),
    };
    let dirty = vec![DirtyRegion {
        origin: [4, 0, 0],
        extent: [1, 1, 1],
    }];

    let unaligned = chunk
        .commit_bundle(
            &queue,
            PlaneBundle {
                identity: &"retained",
                expected,
                committed,
                dirty: dirty.clone(),
                writes: &[PlaneWrite::new(&id, 1, &[0u8; 4])],
                max_extra_bytes: 20,
            },
        )
        .unwrap_err();
    assert_eq!(
        unaligned,
        ResidentChunkError::UnalignedPatch {
            plane: id.clone(),
            byte_offset: 1,
            byte_len: 4,
            required_alignment: wgpu::COPY_BUFFER_ALIGNMENT as usize,
        }
    );
    assert_eq!(chunk.stamp(), expected);

    chunk
        .commit_bundle(
            &queue,
            PlaneBundle {
                identity: &"retained",
                expected,
                committed,
                dirty: dirty.clone(),
                writes: &[PlaneWrite::new(&id, 4, &[11u8, 12, 13, 14])],
                max_extra_bytes: 20,
            },
        )
        .unwrap();
    let after = chunk.raw_kernel_view(&id).unwrap();

    assert_ne!(before.allocation(), after.allocation());
    assert_eq!(
        before.stamp(),
        expected,
        "old views keep their source stamp"
    );
    assert_eq!(after.stamp(), committed);
    assert_eq!(chunk.dirty_regions(), dirty);
    let bytes = readback(&device, &queue, &after);
    assert_eq!(bytes, &[3, 7, 4, 5, 11, 12, 13, 14]);

    assert_eq!(
        readback(&device, &queue, &before),
        &[3, 7, 4, 5, 6, 7, 8, 9]
    );
    let auxiliary = PlaneId::new("auxiliary").unwrap();
    chunk
        .insert_plane(
            auxiliary.clone(),
            PlaneClass::Derived,
            [2, 1, 1],
            &[0u32; 2],
        )
        .unwrap();
    let next = ChunkStamp {
        revision: 14,
        valid_read_epoch: ReadEpoch::new(22),
    };
    let bad = [
        PlaneWrite::new(&id, 0, &[5u8; 4]),
        PlaneWrite::new(&auxiliary, 2, &[7u32]),
    ];
    assert!(matches!(
        chunk.commit_bundle(
            &queue,
            PlaneBundle {
                identity: &"retained",
                expected: committed,
                committed: next,
                writes: &bad,
                dirty: vec![],
                max_extra_bytes: 32,
            }
        ),
        Err(ResidentChunkError::PatchRange { .. })
    ));
    assert_eq!(chunk.stamp(), committed);
    assert_eq!(readback(&device, &queue, &after), bytes);
    let good = [
        PlaneWrite::new(&id, 0, &[5u8; 4]),
        PlaneWrite::new(&auxiliary, 1, &[7u32]),
    ];
    let stats = chunk
        .commit_bundle(
            &queue,
            PlaneBundle {
                identity: &"retained",
                expected: committed,
                committed: next,
                writes: &good,
                dirty: vec![],
                max_extra_bytes: 32,
            },
        )
        .unwrap();
    assert_eq!(stats.uploaded, 8);
    assert_eq!(stats.replaced, 16);
    assert_eq!(stats.scratch, 8);
    assert_eq!(stats.working_bytes().unwrap(), 32);
    assert_eq!(stats.fences, 1);
    println!("{stats:?}");
    assert_eq!(
        readback(&device, &queue, &chunk.raw_kernel_view(&auxiliary).unwrap()),
        &[0, 0, 0, 0, 7, 0, 0, 0]
    );
    assert_eq!(readback(&device, &queue, &after), bytes);
    let error = chunk
        .commit_bundle(
            &queue,
            PlaneBundle {
                identity: &"retained",
                expected,
                committed: ChunkStamp {
                    revision: 14,
                    valid_read_epoch: ReadEpoch::new(22),
                },
                writes: &[PlaneWrite::new(&id, 0, &[5u8; 4])],
                dirty: vec![],
                max_extra_bytes: 20,
            },
        )
        .unwrap_err();
    assert_eq!(
        error,
        ResidentChunkError::StaleStamp {
            expected,
            actual: next,
        }
    );
    assert_eq!(chunk.stamp(), next, "a stale patch changed the stamp");
}

#[test]
fn sparse_patch_batch_publishes_nonadjacent_rows_once_or_not_at_all() {
    let _device_test = DEVICE_TEST.lock().unwrap_or_else(|e| e.into_inner());
    let Some(setup) = setup() else {
        eprintln!("no wgpu adapter: skipping the resident sparse-patch receipt");
        return;
    };
    let device = setup.device.clone();
    let queue = setup.queue.clone();
    let mut chunk = ResidentChunk::new(
        ResidentClient::init(setup),
        "body positions",
        ChunkBounds {
            origin: [0, 0, 0],
            extent: [8, 1, 1],
        },
        8,
        ReadEpoch::new(19),
        Vec::new(),
    );
    let positions = PlaneId::new("positions").unwrap();
    chunk
        .insert_plane(
            positions.clone(),
            PlaneClass::Derived,
            [8, 4, 1],
            &[0.0f32; 32],
        )
        .unwrap();

    let before = chunk.raw_kernel_view(&positions).unwrap();
    let expected = before.stamp();
    let committed = ChunkStamp {
        revision: 9,
        valid_read_epoch: ReadEpoch::new(20),
    };
    let slot_one = [1.0f32, 2.0, 3.0, 1.0];
    let slot_five = [5.0f32, 6.0, 7.0, 1.0];
    let dirty = vec![
        DirtyRegion {
            origin: [1, 0, 0],
            extent: [1, 1, 1],
        },
        DirtyRegion {
            origin: [5, 0, 0],
            extent: [1, 1, 1],
        },
    ];

    chunk
        .commit_bundle(
            &queue,
            PlaneBundle {
                identity: &"body positions",
                expected,
                committed,
                dirty: dirty.clone(),
                writes: &[
                    PlaneWrite::new(&positions, 4, &slot_one),
                    PlaneWrite::new(&positions, 20, &slot_five),
                ],
                max_extra_bytes: 288,
            },
        )
        .unwrap();
    let after = chunk.raw_kernel_view(&positions).unwrap();
    assert_ne!(before.allocation(), after.allocation());
    assert_eq!(before.stamp(), expected);
    assert_eq!(after.stamp(), committed);
    assert_eq!(chunk.dirty_regions(), dirty);

    let bytes = readback(&device, &queue, &after);
    let values: &[f32] = bytemuck::cast_slice(&bytes);
    assert_eq!(&values[4..8], &slot_one);
    assert_eq!(&values[20..24], &slot_five);
    assert!(values[..4].iter().all(|value| *value == 0.0));
    assert!(values[8..20].iter().all(|value| *value == 0.0));

    let replacement = [9.0f32, 9.0, 9.0, 1.0];
    let malformed = [4.0f32, 4.0, 4.0, 1.0];
    let rejected = chunk
        .commit_bundle(
            &queue,
            PlaneBundle {
                identity: &"body positions",
                expected: committed,
                committed: ChunkStamp {
                    revision: 10,
                    valid_read_epoch: ReadEpoch::new(21),
                },
                writes: &[
                    PlaneWrite::new(&positions, 4, &replacement),
                    PlaneWrite::new(&positions, 31, &malformed),
                ],
                dirty: vec![],
                max_extra_bytes: 288,
            },
        )
        .unwrap_err();
    assert!(matches!(rejected, ResidentChunkError::PatchRange { .. }));
    assert_eq!(chunk.stamp(), committed);
    let unchanged = chunk.raw_kernel_view(&positions).unwrap();
    assert_eq!(readback(&device, &queue, &unchanged), bytes);
}
