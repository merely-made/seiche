use euclid::default::Point2D;
use seiche::{
    Kinds, NodeCollider, NodeKey, NodeMaterial, SceneBodySpec, SceneSpec, Simulation, Support,
};

const DT: f32 = 1.0 / 60.0;

fn node(i: u32) -> NodeKey {
    NodeKey::new(i as usize)
}

fn falling_world(nodes: &[(NodeKey, Point2D<f32>)]) -> Simulation {
    let mut sim = Simulation::new();
    sim.sync_nodes(nodes.iter().copied());
    sim.set_gravity((0.0, 500.0));
    sim
}

fn floor_scene(restitution: f32) -> SceneSpec {
    SceneSpec {
        bodies: vec![
            SceneBodySpec::fixed(NodeCollider::Square { half: 200.0 }, (0.0, 400.0))
                .restitution(restitution),
        ],
        gravity: (0.0, 500.0),
        default_tangible: false,
        perpetual: false,
        joints: vec![],
    }
}

#[test]
fn the_live_body_carries_the_material_that_was_set() {
    let mut sim = falling_world(&[(node(0), Point2D::new(0.0, 0.0))]);
    let material = NodeMaterial {
        restitution: 0.4,
        friction: 0.2,
        density: 0.005,
        gravity_scale: 0.7,
    };
    sim.set_node_materials(vec![(node(0), material)]);
    assert_eq!(sim.node_material(node(0)), Some(material));

    sim.sync_nodes(std::iter::empty());
    assert_eq!(sim.node_material(node(0)), None);
    sim.sync_nodes([(node(0), Point2D::new(0.0, 0.0))]);
    assert_eq!(sim.node_material(node(0)), Some(material));
}

#[test]
fn a_weighted_node_falls_while_a_default_node_hangs() {
    let heavy = node(0);
    let weightless = node(1);
    let mut sim = falling_world(&[
        (heavy, Point2D::new(-100.0, 0.0)),
        (weightless, Point2D::new(100.0, 0.0)),
    ]);
    sim.set_node_materials(vec![(
        heavy,
        NodeMaterial {
            gravity_scale: 1.0,
            ..NodeMaterial::default()
        },
    )]);

    for _ in 0..120 {
        sim.tick(DT);
    }

    let heavy_y = sim.position_of(heavy).unwrap().y;
    let weightless_y = sim.position_of(weightless).unwrap().y;
    assert!(heavy_y > 100.0, "weighted node should fall, at y={heavy_y}");
    assert!(
        weightless_y.abs() < 1.0,
        "default node must not move, at y={weightless_y}"
    );
}

#[test]
fn restitution_decides_whether_a_fall_bounces() {
    let bouncy = node(0);
    let dead = node(1);
    let mut sim = falling_world(&[
        (bouncy, Point2D::new(-80.0, 0.0)),
        (dead, Point2D::new(80.0, 0.0)),
    ]);
    sim.load_scene(&floor_scene(0.0));
    sim.set_nodes_tangible(true);
    sim.set_linear_damping(0.1);
    sim.set_node_materials(vec![
        (
            bouncy,
            NodeMaterial {
                restitution: 0.9,
                gravity_scale: 1.0,
                ..NodeMaterial::default()
            },
        ),
        (
            dead,
            NodeMaterial {
                restitution: 0.0,
                gravity_scale: 1.0,
                ..NodeMaterial::default()
            },
        ),
    ]);

    let mut deepest = [f32::MIN, f32::MIN];
    let mut rebound = [0.0f32, 0.0f32];
    for _ in 0..600 {
        sim.tick(DT);
        for (i, key) in [bouncy, dead].into_iter().enumerate() {
            let y = sim.position_of(key).unwrap().y;
            if y > deepest[i] {
                deepest[i] = y;
            }
            rebound[i] = rebound[i].max(deepest[i] - y);
        }
    }

    assert!(
        rebound[0] > 10.0,
        "bouncy node should rebound, got {}px",
        rebound[0]
    );
    assert!(
        rebound[1] < 2.0,
        "dead node should land and stay, got {}px rebound",
        rebound[1]
    );
    assert!(rebound[0] > rebound[1] * 5.0);
}

#[test]
fn a_sieve_blocks_its_kinds_and_supports_name_the_holder() {
    const PAPER: Kinds = Kinds(0b01);
    const STONE: Kinds = Kinds(0b10);

    let paper = node(0);
    let stone = node(1);
    let mut sim = falling_world(&[
        (paper, Point2D::new(-80.0, 0.0)),
        (stone, Point2D::new(80.0, 0.0)),
    ]);
    sim.load_scene(&floor_scene(0.0));
    let floor = sim
        .scene_bodies()
        .next()
        .expect("the scene has its floor")
        .id;
    sim.set_scene_sieve(floor, PAPER);
    assert_eq!(sim.scene_sieve(floor), PAPER);

    sim.set_node_kinds(paper, PAPER);
    sim.set_node_kinds(stone, STONE);
    let weighted = NodeMaterial {
        gravity_scale: 1.0,
        ..NodeMaterial::default()
    };
    sim.set_node_materials(vec![(paper, weighted), (stone, weighted)]);

    for _ in 0..600 {
        sim.tick(DT);
    }

    let paper_y = sim.position_of(paper).unwrap().y;
    let stone_y = sim.position_of(stone).unwrap().y;
    assert!(
        (150.0..200.0).contains(&paper_y),
        "blocked kind should rest on the sieve, at y={paper_y}"
    );
    assert!(
        stone_y > 400.0,
        "other kind should fall straight through, at y={stone_y}"
    );

    assert_eq!(sim.supports_of(paper), vec![Support::Scene(floor)]);
    assert_eq!(sim.supports_of(stone), Vec::<Support>::new());
}
