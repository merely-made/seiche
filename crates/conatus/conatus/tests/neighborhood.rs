#![cfg(feature = "bodies")]
use conatus::*;
use std::collections::BTreeMap;

fn frame() -> LocalFrame {
    LocalFrame {
        origin: [1 << 30, 0, -(1 << 30)],
        axes: [1, 2, 3],
        clearance: 0.001,
    }
}
fn ball(world: &mut BodyWorld, at: [f32; 3]) -> BodyId {
    world
        .spawn(
            BodyDesc::dynamic()
                .at(Transform::from_translation(at))
                .with_collider(ColliderDesc::new(ColliderShape::sphere(0.2))),
        )
        .unwrap()
}
fn floor(world: &mut BodyWorld) -> ColliderId {
    ColliderId::new(
        world
            .spawn(
                BodyDesc::fixed().with_collider(ColliderDesc::new(ColliderShape::VoxelGrid {
                    cell_size: [1.; 3],
                    occupied: vec![[0; 3]],
                })),
            )
            .unwrap(),
        0,
    )
}

#[test]
fn exact_reads_retain_the_world_without_stepping_or_ignoring_material_changes() {
    let mut world = BodyWorld::default();
    let support = floor(&mut world);
    let source = SourceStamp {
        branch: 1,
        source: 94,
        generation: 8,
    };
    let summary = world.edit_from(support, None, source, []).unwrap();
    let frame = frame();
    let [x, _, z] = frame.origin;
    let span = Span {
        min: [x, 0, z],
        max: [x + 1, 7, z + 1],
        start: 0,
        end: 3,
    };
    let cover = Coverage {
        frame,
        span,
        sources: BTreeMap::from([(support, source)]),
    };
    let origin = NativePoint {
        cell: [x, 4, z],
        fraction: [0.5; 3],
    };
    for _ in 0..128 {
        let read = world.neighborhood(&cover, span).unwrap();
        let hit = read
            .raycast(origin, [0., -1., 0.], 4., true, SpatialFilter::default())
            .unwrap()
            .unwrap();
        assert_eq!(hit.source, source);
        assert_eq!(hit.point.cell, [x, 1, z]);
        assert_eq!(hit.normal, [0., 1., 0.]);
        assert!(
            read.raycast(origin, [0., -1., 0.], 8., true, SpatialFilter::default())
                .is_err()
        );
    }
    assert_eq!(world.tick(), 0);
    assert!(world.drain_events().is_empty());
    assert!(
        world
            .neighborhood(&cover, span.swept([0, 0, 1], [0; 3]).unwrap())
            .is_err()
    );
    let second = SourceStamp {
        generation: 9,
        ..source
    };
    let same = world.edit_from(support, Some(source), second, []).unwrap();
    assert_eq!(same.revision, summary.revision);
    assert!(world.neighborhood(&cover, span).is_err());
    assert!(world.edit_from(support, Some(source), second, []).is_err());
    let turn = LocalFrame {
        axes: [3, 2, -1],
        ..frame
    };
    assert_eq!(turn.native(turn.local(origin).unwrap()).unwrap(), origin);
    assert!(
        turn.local(NativePoint {
            cell: [0, 0, 0],
            fraction: [0.; 3]
        })
        .is_err()
    );
}

#[test]
fn actual_sweep_hazard_and_source_changes_each_reject_the_shortcut() {
    let mut world = BodyWorld::default();
    let support = floor(&mut world);
    let body = ball(&mut world, [0.5, 3.5, 0.5]);
    let stamp = SourceStamp {
        branch: 1,
        source: 8,
        generation: 1,
    };
    world.edit_from(support, None, stamp, []).unwrap();
    let mut cover = Coverage {
        frame: LocalFrame {
            origin: [0; 3],
            ..frame()
        },
        span: Span {
            min: [0; 3],
            max: [1, 5, 1],
            start: 0,
            end: 100,
        },
        sources: BTreeMap::from([(support, stamp)]),
    };
    let fall = Fall {
        body,
        support,
        sweep: Span {
            min: [0, 1, 0],
            ..cover.span
        },
        landing: vec![[0, 1, 0]],
        arrival: 1..=99,
    };
    let clear = Consequences {
        stable_support: true,
        scheduled_change: false,
        wakes: false,
        interrupts: false,
        transfers: false,
        other_hazard: false,
    };
    assert_eq!(world.isolated_fall(&cover, &fall, Some(clear)), Ok(()));
    assert_eq!(
        world.isolated_fall(&cover, &fall, None),
        Err(Detailed::Unknown)
    );
    let mut short = fall.clone();
    short.sweep.max[1] = 3;
    assert_eq!(
        world.isolated_fall(&cover, &short, Some(clear)),
        Err(Detailed::Unknown)
    );
    let intruder = ball(&mut world, [0.5, 2.5, 0.5]);
    assert_eq!(
        world.isolated_fall(&cover, &fall, Some(clear)),
        Err(Detailed::Contact)
    );
    world.despawn(intruder).unwrap();
    assert_eq!(
        world.isolated_fall(
            &cover,
            &fall,
            Some(Consequences {
                scheduled_change: true,
                ..clear
            })
        ),
        Err(Detailed::Hazard)
    );
    let mut arrived = None;
    for n in 1..=99 {
        if world
            .step(1. / 60.)
            .unwrap()
            .interactions
            .iter()
            .any(|i| i.state == InteractionState::Started)
        {
            arrived = Some(n);
            break;
        }
    }
    assert!(arrived.is_some_and(|n| fall.arrival.contains(&n)));
    let changed = SourceStamp {
        generation: 2,
        ..stamp
    };
    world
        .edit_from(
            support,
            Some(stamp),
            changed,
            [VoxelEdit {
                cell: [0; 3],
                filled: false,
            }],
        )
        .unwrap();
    assert_eq!(
        world.isolated_fall(&cover, &fall, Some(clear)),
        Err(Detailed::Changed)
    );
    cover.sources.insert(support, changed);
    assert_eq!(
        world.isolated_fall(&cover, &fall, Some(clear)),
        Err(Detailed::Unstable)
    );
}

#[test]
fn jointed_bodies_keep_their_key_and_motion_on_a_turned_transfer() {
    let mut one = BodyWorld::default();
    let mut two = BodyWorld::default();
    let a = ball(&mut one, [0., 2., 0.]);
    let b = ball(&mut one, [1., 2., 0.]);
    let joint = JointDesc::new(
        a,
        b,
        Transform::from_translation([1., 0., 0.]),
        Transform::IDENTITY,
        JointKind::Fixed,
    );
    one.spawn_joint(joint).unwrap();
    let seam = Transform {
        translation: [1., 0., 3.],
        rotation: [0., 1., 0., 0.],
    };
    assert!(
        one.transfer_group(&mut two, &BTreeMap::from([(41, a)]), seam)
            .is_err()
    );
    assert!(two.is_empty());
    let owned = one
        .transfer_group(&mut two, &BTreeMap::from([(41, a), (42, b)]), seam)
        .unwrap();
    assert!(!one.contains(a));
    assert!(!two.contains(a));
    assert_eq!(
        two.state(owned[&42]).unwrap().transform.translation,
        [0., 2., 3.]
    );
    assert_eq!(two.joints().count(), 1);
    two.change_frame(seam).unwrap();
    assert_eq!(
        two.state(owned[&42]).unwrap().transform.translation,
        [1., 2., 0.]
    );
    two.step(1. / 60.).unwrap();
    assert!(two.state(owned[&42]).unwrap().velocity.linear[1] < 0.);
}
