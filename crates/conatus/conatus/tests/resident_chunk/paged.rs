use super::*;
use conatus::resident::PagedView;

fn inspect(device: &wgpu::Device, queue: &wgpu::Queue, view: &PagedView) -> Vec<u8> {
    let size = view.layout().byte_len() as u64;
    copy_back(device, queue, size, |encoder, staging| {
        for (start, destination, len) in [
            (0, 0, 0),
            (0, 0, size + 4),
            (0, 4, size),
            (u64::MAX - 3, 0, 8),
            (1, 0, 4),
        ] {
            assert_eq!(
                view.copy_range(encoder, start, staging, destination, len),
                Err(ResidentChunkError::InvalidCopy)
            );
        }
        view.copy_range(encoder, 0, staging, 0, size).unwrap();
    })
}

fn atlas(client: ResidentClient, len: usize) -> ResidentChunk<&'static str> {
    ResidentChunk::new(
        client,
        "atlas",
        ChunkBounds {
            origin: [0; 3],
            extent: [len as u32, 1, 1],
        },
        0,
        ReadEpoch::new(1),
        vec![],
    )
}

fn stamp(revision: u64) -> ChunkStamp {
    ChunkStamp {
        revision,
        valid_read_epoch: ReadEpoch::new(revision + 1),
    }
}

#[test]
fn retained_readers_only_pay_for_touched_pages() {
    let _guard = DEVICE_TEST.lock().unwrap_or_else(|e| e.into_inner());
    let Some(setup) = setup() else {
        eprintln!("adapter unavailable");
        return;
    };
    println!("{} {:?}", setup.adapter.get_info().name, setup.backend);
    let device = setup.device.clone();
    let queue = setup.queue.clone();
    let client = ResidentClient::init(setup);
    let id = PlaneId::new("atlas").unwrap();
    for size in [4096, 393216, 3145728] {
        for stride in [512, 4096, 16384] {
            let mut chunk = atlas(client.clone(), size);
            let mut data = vec![5u8; size];
            let start = std::time::Instant::now();
            chunk
                .insert_paged_plane(id.clone(), PlaneClass::Exact, [1, 1, size], &data, stride)
                .unwrap();
            let initial = chunk.paged_view(&id).unwrap();
            let creation = start.elapsed();
            let before = client.bytes_in_use();
            let offset = size / 2;
            let page = stride.min(size) as u64;
            let required = page * 2 + 4;
            let mut times = Vec::new();
            for step in 0..9u64 {
                let replacement = [step as u8 + 6; 4];
                let old = chunk.paged_view(&id).unwrap();
                let retained = client.bytes_in_use();
                let start = std::time::Instant::now();
                let result = chunk
                    .commit_bundle(
                        &queue,
                        PlaneBundle {
                            identity: &"atlas",
                            expected: old.stamp(),
                            committed: stamp(step + 1),
                            writes: &[PlaneWrite::new(&id, offset, &replacement)],
                            dirty: vec![],
                            max_extra_bytes: required,
                        },
                    )
                    .unwrap();
                times.push(start.elapsed().as_micros());
                assert_eq!(result.replaced, page);
                assert_eq!(result.scratch, page);
                assert_eq!(result.uploaded, 4);
                assert_eq!(result.working_bytes().unwrap(), required);
                assert_eq!(client.bytes_in_use() - retained, page);
                assert_eq!(old.stamp(), stamp(step));
                drop(old);
                assert_eq!(client.bytes_in_use() - before, page);
                data[offset..offset + 4].copy_from_slice(&replacement);
            }
            times.sort();
            println!(
                "atlas={size} page={stride} create_us={} admission_us_median={} max={} peak_extra={required}",
                creation.as_micros(),
                times[4],
                times[8]
            );
            assert_eq!(inspect(&device, &queue, &initial), vec![5; size]);
            drop(initial);
            assert_eq!(client.bytes_in_use(), before);
            let latest = chunk.paged_view(&id).unwrap();
            drop(chunk);
            assert_eq!(inspect(&device, &queue, &latest), data);
        }
    }
}

#[test]
fn crossed_pages_and_short_tail_commit_as_one_or_refuse_before_writing() {
    let _guard = DEVICE_TEST.lock().unwrap_or_else(|e| e.into_inner());
    let Some(setup) = setup() else {
        eprintln!("adapter unavailable");
        return;
    };
    let device = setup.device.clone();
    let queue = setup.queue.clone();
    let client = ResidentClient::init(setup);
    let mut chunk = atlas(client.clone(), 36);
    let id = PlaneId::new("atlas").unwrap();
    let aux = PlaneId::new("aux").unwrap();
    let mut data = (0..36u8).collect::<Vec<_>>();
    for size in [0, 6] {
        assert_eq!(
            chunk.insert_paged_plane(id.clone(), PlaneClass::Exact, [1, 1, 36], &data, size),
            Err(ResidentChunkError::PageSize { bytes: size })
        );
    }
    chunk
        .insert_paged_plane(id.clone(), PlaneClass::Exact, [1, 1, 36], &data, 16)
        .unwrap();
    assert!(matches!(
        chunk.raw_kernel_view(&id),
        Err(ResidentChunkError::NonContiguous { .. })
    ));
    chunk
        .insert_plane(aux.clone(), PlaneClass::Exact, [1, 1, 1], &[19u32])
        .unwrap();
    let held = chunk.paged_view(&id).unwrap();
    let before = client.bytes_in_use();
    let mut commit = |writes: &[PlaneWrite<'_>], max_extra_bytes| {
        chunk.commit_bundle(
            &queue,
            PlaneBundle {
                identity: &"atlas",
                expected: stamp(0),
                committed: stamp(1),
                writes,
                max_extra_bytes,
                dirty: vec![],
            },
        )
    };
    let a = || PlaneWrite::new(&id, 12, &[44u8; 8]);
    let b = || PlaneWrite::new(&id, 28, &[88u8; 8]);
    let c = || PlaneWrite::new(&aux, 0, &[99u32]);
    assert!(matches!(
        commit(&[a(), PlaneWrite::new(&aux, 1, &[1u32])], 100),
        Err(ResidentChunkError::PatchRange { .. })
    ));
    assert!(matches!(
        commit(&[a(), PlaneWrite::new(&id, 16, &[1u8; 4])], 100),
        Err(ResidentChunkError::OverlappingPatches { .. })
    ));
    assert_eq!(
        commit(&[b(), c(), a()], 75),
        Err(ResidentChunkError::PublicationBudget {
            required: 76,
            available: 75
        })
    );
    assert_eq!(client.bytes_in_use(), before);
    assert_eq!(inspect(&device, &queue, &held), data);
    let stats = commit(&[b(), c(), a()], 76).unwrap();
    assert_eq!(stats.replaced, 40);
    assert_eq!(stats.scratch, 16);
    assert_eq!(stats.uploaded, 20);
    assert_eq!(stats.fences, 1);
    let newest = chunk.paged_view(&id).unwrap();
    assert_eq!(newest.stamp(), stamp(1));
    assert_eq!(inspect(&device, &queue, &held), data);
    data[12..20].fill(44);
    data[28..36].fill(88);
    assert_eq!(inspect(&device, &queue, &newest), data);
    assert_eq!(
        readback(&device, &queue, &chunk.raw_kernel_view(&aux).unwrap()),
        99u32.to_ne_bytes()
    );
}
