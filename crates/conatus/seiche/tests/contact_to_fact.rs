use euclid::default::Point2D;
use seiche::{NodeCollider, NodeKey, SceneBodyId, Simulation};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Placed {
    card: NodeKey,
    into: SceneBodyId,
    at: u64,
}

fn commit_release(sim: &Simulation, card: NodeKey, at: u64, log: &mut Vec<Placed>) {
    for into in sim.containments_of(card) {
        log.push(Placed { card, into, at });
    }
}

fn scene() -> (Simulation, NodeKey, SceneBodyId) {
    let mut sim = Simulation::new();
    let card = NodeKey::new(0);
    sim.sync_nodes([(card, Point2D::new(-120.0, 0.0))]);
    let bin = sim.add_scene_body(
        NodeCollider::Square { half: 40.0 },
        Point2D::new(0.0, 0.0),
        (0.0, 0.0),
    );
    (sim, card, bin)
}

fn drag(
    sim: &mut Simulation,
    card: NodeKey,
    ticks: u64,
    mut on_tick: impl FnMut(&Simulation, u64),
) {
    for t in 0..ticks {
        let x = -120.0 + (t as f32) * 2.4;
        sim.pin(card, Point2D::new(x, 0.0));
        sim.tick(1.0 / 60.0);
        on_tick(sim, t);
    }
}

#[test]
fn a_pass_through_the_bin_mints_nothing() {
    let (mut sim, card, _bin) = scene();
    let mut log: Vec<Placed> = Vec::new();

    let mut proposals_seen = 0u32;
    drag(&mut sim, card, 110, |sim, _| {
        if !sim.containments_of(card).is_empty() {
            proposals_seen += 1;
        }
    });
    sim.unpin(card);
    commit_release(&sim, card, 110, &mut log);

    assert!(proposals_seen > 10, "the path never crossed the bin");
    assert!(log.is_empty(), "a pass-through minted a fact: {log:?}");
}

#[test]
fn a_release_inside_mints_exactly_one_fact() {
    let (mut sim, card, bin) = scene();
    let mut log: Vec<Placed> = Vec::new();

    drag(&mut sim, card, 50, |_, _| {});
    sim.unpin(card);
    commit_release(&sim, card, 50, &mut log);

    assert_eq!(
        log,
        vec![Placed {
            card,
            into: bin,
            at: 50
        }]
    );
}

#[test]
fn the_record_carries_no_trajectory() {
    let (mut sim, card, _bin) = scene();
    let mut log: Vec<Placed> = Vec::new();

    drag(&mut sim, card, 50, |_, _| {});
    sim.unpin(card);
    commit_release(&sim, card, 50, &mut log);
    assert_eq!(
        log.len(),
        1,
        "one commitment, one record, 50 ticks discarded"
    );
}

#[test]
fn facts_replay_with_no_simulation_present() {
    let (mut sim, card, bin) = scene();
    let mut log: Vec<Placed> = Vec::new();
    drag(&mut sim, card, 50, |_, _| {});
    sim.unpin(card);
    commit_release(&sim, card, 50, &mut log);

    let mut membership = std::collections::HashMap::new();
    for fact in &log {
        membership.insert(fact.card, fact.into);
    }
    assert_eq!(membership.get(&card), Some(&bin));
}

#[test]
fn two_runs_agree_on_the_facts_and_are_never_asked_about_positions() {
    let run = || {
        let (mut sim, card, _bin) = scene();
        let mut log: Vec<Placed> = Vec::new();
        drag(&mut sim, card, 50, |_, _| {});
        sim.unpin(card);
        commit_release(&sim, card, 50, &mut log);
        log
    };
    assert_eq!(run(), run());
}
