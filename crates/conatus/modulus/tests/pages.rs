use modulus::{BrickTrace, pages::*};

fn directory(budget: u64) -> Directory {
    Directory::new(Limits {
        budget,
        max_binding: 8 << 20,
        max_entries: 1 << 20,
        alignment: 16,
    })
}

#[test]
fn generation_admission_accounts_for_pending_and_outstanding_readers() {
    let data = std::array::from_fn(|i| i as u8);
    let mut storage = directory(1056);
    let one = storage.stage(0, [1; 3], &[Some(&data)]).unwrap();
    let first = storage.publish(one).unwrap();
    assert_eq!(first.bytes(), 528);
    let earlier = storage.stage(1, [1; 3], &[Some(&[0; 512])]).unwrap();
    let replacement = storage.stage(1, [1; 3], &[Some(&[9; 512])]).unwrap();
    let current = storage.publish(replacement).unwrap();
    assert_eq!(storage.publish(earlier).unwrap_err(), PageError::Stale);
    assert_eq!(storage.held(), 544);
    assert_eq!(
        storage.stage(2, [1; 3], &[Some(&data)]).unwrap_err(),
        PageError::Missing {
            required: 528,
            held: 544,
            budget: 1056
        }
    );
    assert_eq!(first.sample([7, 0, 0]), Some(7));
    assert_eq!(current.sample([7, 0, 0]), Some(9));
    assert_eq!(
        current
            .trace(&first.space([0; 3], 17), [0.0; 3], [1.0, 0.0, 0.0], 60.0, 8)
            .trace,
        Trace::Stale
    );
    drop(first);
    assert_eq!(storage.held(), 16);
    let next = storage.stage(2, [1; 3], &[Some(&data)]).unwrap();
    drop(next);
    assert_eq!(storage.held(), 16);
}

#[test]
fn all_encodings_match_dense_in_yzx_order() {
    for colors in [1, 2, 3, 8, 16, 32, 64, 65, 127, 256] {
        let cells: Cells = std::array::from_fn(|i| ((i % colors) as u8).wrapping_add(211));
        let c = cost(Some(&cells), 16).unwrap();
        let mut pool = directory(1 << 20);
        let next = pool.stage(0, [1; 3], &[Some(&cells)]).unwrap();
        let map = pool.publish(next).unwrap();
        assert_eq!(c.total(), map.bytes());
        for (i, cell) in cells.into_iter().enumerate() {
            assert_eq!(
                map.sample([(i % 8) as u32, (i / 64) as u32, ((i / 8) % 8) as u32]),
                Some(cell)
            );
        }
        println!(
            "colors={colors} encoding={:?} bytes={}",
            c.encoding,
            c.total()
        );
    }
}

#[test]
fn terrain_and_moving_budgets_are_independent_and_a_gap_cannot_clear_a_pick() {
    let mut terrain = directory(1 << 20);
    let mut moving = directory(8 << 20);
    let empty = [0; 512];
    let mixed: Cells = std::array::from_fn(|i| if i == 2 { 17 } else { 0 });
    let data = [Some(&empty), None, Some(&mixed)];
    let candidate = terrain.stage(0, [3, 1, 1], &data).unwrap();
    let pages = terrain.publish(candidate).unwrap();
    for (id, x) in [(5, 0), (6, -2)] {
        let space = pages.space([x, 0, 0], id);
        let eye = f32::from(x) * 8.0;
        let pick = pages.trace(&space, [eye, 0.5, 0.5], [1.0, 0.0, 0.0], 32.0, 7);
        assert_eq!(pick.placement, id);
        assert_eq!(pick.trace, Trace::Missing([i32::from(x) * 8 + 8, 0, 0]));
        let hit = pages.trace(&space, [eye + 16., 0.5, 0.5], [1.0, 0.0, 0.0], 32.0, 7);
        assert!(
            matches!(hit.trace,Trace::Resolved(BrickTrace::Hit(h)) if h.material==17 && h.normal==[-1.,0.,0.])
        );
        assert_eq!(
            pages
                .trace(&space, [eye, 0.5, 0.5], [1.0, 0.0, 0.0], 32.0, -1)
                .trace,
            Trace::Resolved(BrickTrace::Clear)
        );
    }
    let sky = [Some(&empty); 256];
    let candidate = moving.stage(0, [256, 1, 1], &sky).unwrap();
    let clear = moving.publish(candidate).unwrap();
    assert_eq!(
        clear
            .trace(&clear.space([0; 3], 1), [0.5; 3], [1.0, 0.0, 0.0], 2000., 7)
            .trace,
        Trace::Resolved(BrickTrace::Clear),
        "256 empty bricks clear in 250 macro-steps instead of exhausting at 1024 cells"
    );
    let deep_sky = vec![Some(&empty); 2200];
    let deep_cand = moving.stage(1, [2200, 1, 1], &deep_sky).unwrap();
    let deep = moving.publish(deep_cand).unwrap();
    assert_eq!(
        deep.trace(&deep.space([0; 3], 1), [0.5; 3], [1.0, 0.0, 0.0], 20_000., 7)
            .trace,
        Trace::Resolved(BrickTrace::Exhausted)
    );
    drop(clear);
    drop(deep);
    let dense: Cells = std::array::from_fn(|i| i as u8);
    let noise = vec![Some(&dense); 2048];
    assert!(matches!(
        terrain.stage(1, [2048, 1, 1], &noise),
        Err(PageError::Missing { .. })
    ));
    let next = moving.stage(2, [2048, 1, 1], &noise).unwrap();
    assert_eq!(next.pages().bytes(), 2048 * 528);
    assert_eq!(terrain.generation(), 1);
}

#[test]
fn hierarchical_occupancy_and_skip_material_match_dense_brick_map() {
    let mut dir = directory(1 << 20);
    let water = [2u8; 512];
    let surface_water: Cells = std::array::from_fn(|i| {
        let y = i / 64;
        if y <= 5 { 2 } else { 0 }
    });
    let riverbed: Cells = std::array::from_fn(|i| {
        let x = i % 8;
        let z = (i / 8) % 8;
        let y = i / 64;
        if y <= 2 || (x == 6 && z == 5 && y <= 6) {
            11
        } else {
            0
        }
    });
    let empty = [0u8; 512];
    let bricks = [
        Some(&riverbed),
        Some(&water),
        Some(&surface_water),
        Some(&empty),
    ];
    let cand = dir.stage(0, [1, 4, 1], &bricks).unwrap();
    let pages = dir.publish(cand).unwrap();
    let space = pages.space([0, 0, 0], 9);

    let first = pages.trace(&space, [6.5, 31.5, 5.5], [0.0, -1.0, 0.0], 64.0, 32);
    assert!(
        matches!(first.trace, Trace::Resolved(BrickTrace::Hit(h)) if h.material == 2 && h.voxel == [6, 21, 5]),
        "primary ray stops on water surface: {first:?}"
    );
    let bed = pages.trace_skip(&space, [6.5, 21.5, 5.5], [0.0, -1.0, 0.0], 64.0, 32, 2);
    assert!(
        matches!(bed.trace, Trace::Resolved(BrickTrace::Hit(h)) if h.material == 11 && h.voxel == [6, 6, 5]),
        "skipping water crosses packed surface and uniform water column in macro-steps to hit submerged rock: {bed:?}"
    );
}
