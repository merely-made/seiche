use super::*;
use crate::{Boundary, NodeKey, Simulation};
use euclid::default::Point2D;

#[derive(Default)]
struct Nodes {
    list: Vec<(NodeKey, Point2D<f32>)>,
}

impl Nodes {
    fn at(&mut self, x: f32, y: f32) -> NodeKey {
        let key = NodeKey::new(self.list.len());
        self.list.push((key, Point2D::new(x, y)));
        key
    }
    fn sync(&self, sim: &mut Simulation) {
        sim.sync_nodes(self.list.iter().copied());
    }
}

fn radius(sim: &Simulation, k: NodeKey) -> f32 {
    sim.position_of(k).unwrap().to_vector().length()
}

pub(super) fn paraboloid() -> ScalarField {
    ScalarField::Scale(
        Box::new(ScalarField::Add(
            Box::new(ScalarField::Mul(
                Box::new(ScalarField::CoordX),
                Box::new(ScalarField::CoordX),
            )),
            Box::new(ScalarField::Mul(
                Box::new(ScalarField::CoordY),
                Box::new(ScalarField::CoordY),
            )),
        )),
        0.5,
    )
}

#[test]
fn attract_to_min_centers_like_boundary() {
    let mut g = Nodes::default();
    let a = g.at(500.0, -300.0);

    let mut boundary_sim = Simulation::new();
    g.sync(&mut boundary_sim);
    boundary_sim.add_force(Boundary { strength: 1.5 });

    let mut coupling_sim = Simulation::new();
    g.sync(&mut coupling_sim);
    coupling_sim.add_force(CouplingForce::new(
        CouplingResponse::AttractToMin,
        1.5,
        [a],
        FieldDefinition::Scalar(paraboloid()),
    ));

    for _ in 0..120 {
        boundary_sim.tick(1.0 / 60.0);
        coupling_sim.tick(1.0 / 60.0);
    }

    let pb = boundary_sim.position_of(a).unwrap();
    let pc = coupling_sim.position_of(a).unwrap();
    assert!(
        radius(&coupling_sim, a) < 500.0,
        "coupling should pull inward"
    );
    assert!(
        (pb - pc).length() < 5.0,
        "coupling diverged from Boundary: {pb:?} vs {pc:?}"
    );
}

#[test]
fn open_response_applies_no_force() {
    let mut g = Nodes::default();
    let a = g.at(300.0, 0.0);

    let mut sim = Simulation::new();
    g.sync(&mut sim);
    sim.add_force(CouplingForce::new(
        CouplingResponse::open("https://mere.computer/ns/coupling#visual/highlight".to_string()),
        1.0,
        [a],
        FieldDefinition::Scalar(paraboloid()),
    ));
    let p0 = sim.position_of(a).unwrap();
    for _ in 0..120 {
        sim.tick(1.0 / 60.0);
    }
    assert!(
        (sim.position_of(a).unwrap() - p0).length() < 1.0e-3,
        "an open-tail response must apply no force"
    );
}

#[test]
fn flow_advect_leaves_a_pinned_body_at_its_kinematic_target() {
    let mut g = Nodes::default();
    let pinned = g.at(0.0, 0.0);
    let free = g.at(100.0, 0.0);
    let mut sim = Simulation::new();
    g.sync(&mut sim);
    sim.add_force(CouplingForce::new(
        CouplingResponse::FlowAdvect,
        1.0,
        [pinned, free],
        FieldDefinition::Vector(VectorField::ConstVec { x: 120.0, y: 0.0 }),
    ));
    let target = Point2D::new(-200.0, 50.0);
    sim.pin(pinned, target);
    let free_start = sim.position_of(free).unwrap();
    for _ in 0..60 {
        sim.tick(1.0 / 60.0);
    }
    let held = sim.position_of(pinned).unwrap();
    assert!(
        (held - target).length() < 1e-3,
        "the pinned body left its target: {held:?}"
    );
    assert!(
        sim.position_of(free).unwrap().x > free_start.x + 10.0,
        "the free body is still advected"
    );
}
