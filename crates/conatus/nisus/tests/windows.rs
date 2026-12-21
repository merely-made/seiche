use nisus::{BrickRange, Refresh, SiteStore, Source, VoxelChunkError};
use std::collections::BTreeSet;

fn baseline(_: [i64; 3]) -> Option<Vec<u16>> {
    Some(vec![1; 8])
}

#[test]
fn staged_writers_forks_slow_readers_removal_and_failed_joint_commit() {
    let mut a = SiteStore::new([2; 3], 2).unwrap();
    let mut b = a.clone();
    let source = Source {
        branch: 1,
        generator: 101,
    };
    let cover = vec![BrickRange {
        min: [-1; 3],
        max: [1; 3],
    }];
    let mut fluid = a.subscribe(source.clone(), cover.clone(), 2);
    let mut solid = a.subscribe(source.clone(), cover.clone(), 1);
    let mut slow = fluid.clone();
    let inputs = [([-1; 3], 3), ([-1; 3], 4), ([200; 3], 7)];
    let classify = |before: &u16, after: &u16| if *before != 0 && *after != 0 { 2 } else { 3 };
    let tx = a
        .stage_edits(&a.root(), 3, inputs, baseline, classify)
        .unwrap();
    assert_eq!(tx.patches()[0].1.requested, 2);
    assert_eq!(tx.patches()[0].1.changes[0].previous, 1);
    assert_eq!(tx.candidate().get([-1; 3]), Some(&4));
    assert!(
        b.stage_edits(&b.root(), 3, inputs, |_| None, classify)
            .is_err()
    );
    drop(tx);
    assert_eq!((a.revision(), b.revision()), (0, 0));
    let first = a
        .stage_edits(&a.root(), 3, inputs, baseline, classify)
        .unwrap();
    let stale = a
        .stage_edits(&a.root(), 3, inputs, baseline, classify)
        .unwrap();
    a.commit(first).unwrap();
    assert_eq!(a.commit(stale), Err(VoxelChunkError::StaleRoot));
    assert_eq!(
        a.refresh(source.clone(), &mut solid),
        Refresh::Dirty(BTreeSet::new())
    );
    let here = Refresh::Dirty(BTreeSet::from([[-1; 3]]));
    assert_eq!(a.refresh(source.clone(), &mut fluid), here);
    b.apply_edits(0, 1, [([-1; 3], 2)], baseline).unwrap();
    let mut divergent = fluid.clone();
    assert_eq!(
        b.refresh(source.clone(), &mut divergent),
        Refresh::Rebuild(cover.clone())
    );
    a.apply_edits(1, 1, [([-1; 3], 1)], baseline).unwrap();
    assert_eq!(a.refresh(source.clone(), &mut fluid), here);
    assert!(a.get([-1; 3]).is_none());
    a.apply_edits(2, 1, [([201; 3], 0)], baseline).unwrap();
    assert_eq!(
        a.refresh(source.clone(), &mut fluid),
        Refresh::Dirty(BTreeSet::new())
    );
    assert_eq!(
        a.refresh(source.clone(), &mut slow),
        Refresh::Rebuild(cover.clone())
    );
    let wire = postcard::to_allocvec(&a).unwrap();
    let resumed: SiteStore<u16> = postcard::from_bytes(&wire).unwrap();
    assert_eq!(resumed, a);
    assert_eq!(resumed.refresh(source, &mut fluid), Refresh::Rebuild(cover));
}

#[test]
fn narrow_column_and_single_edit_cost_do_not_follow_distant_population() {
    for distant in [32, 4096, 32_768] {
        let mut store = SiteStore::new([2; 3], 2).unwrap();
        let mut calls = 0;
        let local = (-10..10).map(|y| ([-2, y * 2, 0], 8));
        let outside = (1..=distant).map(|n| ([-2, n * 2, (n + 20) * 2], 6));
        store
            .apply_edits(0, usize::MAX, local.chain(outside), |cell| {
                calls += 1;
                baseline(cell)
            })
            .unwrap();
        let held = store.clone();
        assert_eq!(store.retention([&held]).retained_bytes, 0);
        let read = store.deviations_in([-1, -1_000_000, 0], [0, 1_000_000, 1]);
        let visited = read.visited;
        let actual = read.map(|(p, v)| (p, v[0])).collect::<Vec<_>>();
        let oracle = store
            .deviations()
            .filter(|(p, _)| p[0] == -1 && p[2] == 0)
            .map(|(p, v)| (p, v[0]))
            .collect::<Vec<_>>();
        assert_eq!(actual, oracle);
        assert_eq!(actual.len(), 20);
        assert!(visited < 100);
        let before = calls;
        store
            .apply_edits(1, 1, [([-2, 0, 0], 10)], |cell| {
                calls += 1;
                baseline(cell)
            })
            .unwrap();
        assert_eq!(calls, before);
        assert_eq!(held.get([-2, 0, 0]), Some(&8));
        assert_eq!(store.get([-2, 0, 0]), Some(&10));
        let bytes = store.retention([&held]);
        assert!(bytes.retained_bytes < 8192);
        println!(
            "distant={distant} visited={visited} baseline_calls={} local_payloads=1 current={} retained={}",
            calls - before,
            bytes.current_bytes,
            bytes.retained_bytes
        );
    }
}
