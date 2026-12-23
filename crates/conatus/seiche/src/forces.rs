#[cfg(feature = "engine")]
use rapier2d::prelude::*;
#[cfg(not(feature = "engine"))]
use crate::vector::Vector;

use crate::terms::{floored_inverse, harmonic, spring};
use crate::{Class, Declared, Force, Kernel, Layout, Observable, Term, Topology};
#[cfg(feature = "engine")]
use crate::{ForceContext, RepulsionForces, RepulsionRequest, RepulsionRoute};

#[cfg(feature = "engine")]
fn apply_forces(
    bodies: &mut RigidBodySet,
    nodes: &[(RigidBodyHandle, Vector)],
    forces: &RepulsionForces,
) {
    let (fx, fy) = forces.components();
    for (idx, (handle, _)) in nodes.iter().enumerate() {
        if let Some(body) = bodies.get_mut(*handle) {
            body.add_force(Vector::new(fx[idx], fy[idx]), true);
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct NodeExclusion {
    pub strength: f32,
    pub cutoff: f32,
    pub min_distance: f32,
}

impl Default for NodeExclusion {
    fn default() -> Self {
        Self {
            strength: 220_000.0,
            cutoff: 1_000.0,
            min_distance: 8.0,
        }
    }
}

#[cfg(feature = "engine")]
const LANES: usize = 8;

#[cfg(feature = "engine")]
impl NodeExclusion {
    pub(crate) fn pushes(&self, places: &[Vector]) -> Vec<Vector> {
        let mut pushes = vec![Vector::ZERO; places.len()];
        let mut around = Vec::new();
        crate::near::each_cell(places, self.cutoff, |members, near| {
            around.clear();
            around.extend(near.iter().map(|&node| places[node as usize]));
            for members in members.chunks(LANES) {
                let mut at = [[0.0; LANES]; 2];
                for (lane, &node) in members.iter().enumerate() {
                    let place = places[node as usize];
                    (at[0][lane], at[1][lane]) = (place.x, place.y);
                }
                let [x, y] = self.felt(at, &around);
                for (lane, &node) in members.iter().enumerate() {
                    pushes[node as usize] = Vector::new(x[lane], y[lane]);
                }
            }
        });
        pushes
    }

    fn felt(&self, [x, y]: [[f32; LANES]; 2], around: &[Vector]) -> [[f32; LANES]; 2] {
        let cutoff2 = self.cutoff * self.cutoff;
        let mut felt = [[0.0; LANES]; 2];
        for other in around {
            for lane in 0..LANES {
                let (dx, dy) = (x[lane] - other.x, y[lane] - other.y);
                let distance2 = dx * dx + dy * dy;
                let distance = distance2.sqrt();
                let floored = if distance > self.min_distance {
                    distance
                } else {
                    self.min_distance
                };
                let push = self.strength / (floored * floored);
                let near = distance2 > 0.0 && distance2 <= cutoff2;
                felt[0][lane] += if near { dx / floored * push } else { 0.0 };
                felt[1][lane] += if near { dy / floored * push } else { 0.0 };
            }
        }
        felt
    }
}

impl Force for NodeExclusion {
    #[cfg(feature = "engine")]
    fn apply(&self, ctx: &mut ForceContext<'_>, _dt: f32) {
        let nodes: Vec<(RigidBodyHandle, Vector)> = crate::laws::node_positions(ctx)
            .into_iter()
            .map(|(_, handle, position)| (handle, position))
            .collect();

        if let Some(repulsion) = ctx.repulsion.as_deref_mut()
            && nodes.len() >= repulsion.threshold
        {
            let xs: Vec<f32> = nodes.iter().map(|(_, p)| p.x).collect();
            let ys: Vec<f32> = nodes.iter().map(|(_, p)| p.y).collect();
            let request = RepulsionRequest {
                strength: self.strength,
                cutoff: self.cutoff,
                min_distance: self.min_distance,
            };
            match &mut repulsion.route {
                RepulsionRoute::Sync(solver) => match solver(&xs, &ys, request) {
                    Ok(forces) => {
                        apply_forces(ctx.bodies, &nodes, &forces);
                        return;
                    },
                    Err(error) => tracing::warn!(
                        ?error,
                        nodes = nodes.len(),
                        "staged repulsion failed; falling back to NodeExclusion's CPU law"
                    ),
                },
                RepulsionRoute::Lagged(lane) => {
                    let handles: Vec<RigidBodyHandle> = nodes.iter().map(|(h, _)| *h).collect();
                    if let Some(forces) = lane.step(ctx.step, &handles, &xs, &ys, request) {
                        apply_forces(ctx.bodies, &nodes, forces);
                        return;
                    }
                },
            }
        }

        let places: Vec<Vector> = nodes.iter().map(|(_, place)| *place).collect();
        for ((handle, _), push) in nodes.iter().zip(self.pushes(&places)) {
            if let Some(body) = ctx.bodies.get_mut(*handle) {
                body.add_force(push, true);
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct EdgeSpring {
    pub stiffness: f32,
    pub rest_length: f32,
}

impl Default for EdgeSpring {
    fn default() -> Self {
        Self {
            stiffness: 10.0,
            rest_length: 170.0,
        }
    }
}

impl Force for EdgeSpring {
    #[cfg(feature = "engine")]
    fn apply(&self, ctx: &mut ForceContext<'_>, _dt: f32) {
        for &(a, b) in ctx.edges {
            if a == b {
                continue;
            }
            let (Some(&ha), Some(&hb)) = (ctx.bodies_by_node.get(&a), ctx.bodies_by_node.get(&b))
            else {
                continue;
            };
            let (Some(pa), Some(pb)) = (
                ctx.bodies.get(ha).map(|x| x.translation()),
                ctx.bodies.get(hb).map(|x| x.translation()),
            ) else {
                continue;
            };
            let delta = pb - pa;
            let dist = delta.length();
            if dist < 1e-3 {
                continue;
            }
            let pull = delta / dist * (self.stiffness * (dist - self.rest_length));
            if let Some(body) = ctx.bodies.get_mut(ha) {
                body.add_force(pull, true);
            }
            if let Some(body) = ctx.bodies.get_mut(hb) {
                body.add_force(-pull, true);
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Boundary {
    pub strength: f32,
}

impl Default for Boundary {
    fn default() -> Self {
        Self { strength: 0.08 }
    }
}

impl Force for Boundary {
    #[cfg(feature = "engine")]
    fn apply(&self, ctx: &mut ForceContext<'_>, _dt: f32) {
        let handles: Vec<RigidBodyHandle> = ctx.bodies_by_node.values().copied().collect();
        for handle in handles {
            let Some(pos) = ctx.bodies.get(handle).map(|b| b.translation()) else {
                continue;
            };
            if let Some(body) = ctx.bodies.get_mut(handle) {
                body.add_force(-pos * self.strength, true);
            }
        }
    }
}

impl Declared for NodeExclusion {
    fn scale(&self, _term: usize) -> Option<crate::scale::Scale> {
        Some(crate::scale::Scale {
            reference: crate::scale::Reference::Contact,
            weight: crate::scale::at_contact(self.strength, -2.0),
        })
    }

    fn reweighted(&self, _term: usize, weight: f64) -> Option<Box<dyn Force>> {
        let mut force = *self;
        force.strength = crate::scale::strength_at_contact(weight, -2.0);
        Some(Box::new(force))
    }

    fn terms(&self) -> Vec<Term> {
        vec![Term::force(
            "exclusion",
            Topology::AllPairs {
                cutoff: Some(self.cutoff),
            },
            Kernel::Repulsion { exponent: -2.0 },
            Class::E,
            Observable::Overlaps,
        )]
    }

    fn resident(&self, _term: usize) -> bool {
        true
    }

    fn energy(&self, _term: usize, layout: &Layout<'_>) -> Option<f64> {
        let (s, m, c) = (
            f64::from(self.strength),
            f64::from(self.min_distance),
            f64::from(self.cutoff),
        );
        let mut energy = 0.0;
        for i in 0..layout.nodes.len() {
            for j in (i + 1)..layout.nodes.len() {
                let d = layout.distance(i, j);
                if d <= c {
                    energy += floored_inverse(s, d, m) - s / c;
                }
            }
        }
        Some(energy)
    }
}

impl Declared for EdgeSpring {
    fn scale(&self, _term: usize) -> Option<crate::scale::Scale> {
        Some(crate::scale::Scale {
            reference: crate::scale::Reference::Stretch {
                rest: self.rest_length,
            },
            weight: crate::scale::at_stretch(self.stiffness, self.rest_length),
        })
    }

    fn reweighted(&self, _term: usize, weight: f64) -> Option<Box<dyn Force>> {
        let mut force = *self;
        force.stiffness = crate::scale::stiffness_at_stretch(weight, self.rest_length);
        Some(Box::new(force))
    }

    fn terms(&self) -> Vec<Term> {
        vec![Term::force(
            "edge spring",
            Topology::Edges,
            Kernel::Spring,
            Class::E,
            Observable::PairLength,
        )]
    }

    fn energy(&self, _term: usize, layout: &Layout<'_>) -> Option<f64> {
        let (k, rest) = (f64::from(self.stiffness), f64::from(self.rest_length));
        Some(
            layout
                .edge_indices()
                .into_iter()
                .map(|(i, j)| spring(k, layout.distance(i, j), rest))
                .sum(),
        )
    }
}

impl Declared for Boundary {
    fn scale(&self, _term: usize) -> Option<crate::scale::Scale> {
        Some(crate::scale::Scale {
            reference: crate::scale::Reference::Offset,
            weight: crate::scale::at_offset(self.strength),
        })
    }

    fn reweighted(&self, _term: usize, weight: f64) -> Option<Box<dyn Force>> {
        let mut force = *self;
        force.strength = crate::scale::strength_at_offset(weight);
        Some(Box::new(force))
    }

    fn terms(&self) -> Vec<Term> {
        vec![Term::force(
            "centring",
            Topology::Unary,
            Kernel::Harmonic,
            Class::E,
            Observable::Spread,
        )]
    }

    fn energy(&self, _term: usize, layout: &Layout<'_>) -> Option<f64> {
        Some(harmonic(f64::from(self.strength), layout, |_| {
            Some((0.0, 0.0))
        }))
    }
}
