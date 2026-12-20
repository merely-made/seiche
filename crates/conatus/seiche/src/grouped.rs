use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex};

#[cfg(feature = "engine")]
use rapier2d::prelude::*;
#[cfg(not(feature = "engine"))]
use crate::vector::Vector;

use crate::{Declared, Force, Layout, NodeKey, Term, Topology};
#[cfg(feature = "engine")]
use crate::{ForceContext};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Spread {
    WeightShare,
    #[cfg(test)]
    FullForce,
}

#[derive(Clone, Debug, Default)]
pub struct Partition {
    groups: Vec<(u32, Vec<NodeKey>)>,
    inner_edges: Vec<Vec<(NodeKey, NodeKey)>>,
    outer_edges: Vec<(NodeKey, NodeKey)>,
}

impl Partition {
    pub fn new(
        groups: impl IntoIterator<Item = (NodeKey, u32)>,
        edges: &[(NodeKey, NodeKey)],
    ) -> Self {
        let mut by: BTreeMap<u32, Vec<NodeKey>> = BTreeMap::new();
        for (key, group) in groups {
            by.entry(group).or_default().push(key);
        }
        let groups: Vec<(u32, Vec<NodeKey>)> = by
            .into_iter()
            .map(|(id, mut members)| {
                members.sort_by_key(|k| k.index());
                members.dedup();
                (id, members)
            })
            .collect();
        let of: HashMap<NodeKey, usize> = groups
            .iter()
            .enumerate()
            .flat_map(|(g, (_, members))| members.iter().map(move |&k| (k, g)))
            .collect();
        let mut inner_edges = vec![Vec::new(); groups.len()];
        let mut outer = std::collections::BTreeSet::new();
        for &(a, b) in edges {
            let (Some(&ga), Some(&gb)) = (of.get(&a), of.get(&b)) else {
                continue;
            };
            if a == b {
                continue;
            }
            if ga == gb {
                inner_edges[ga].push((a, b));
            } else {
                outer.insert((ga.min(gb), ga.max(gb)));
            }
        }
        let outer_edges = outer
            .into_iter()
            .map(|(a, b)| (NodeKey::new(a), NodeKey::new(b)))
            .collect();
        Self {
            groups,
            inner_edges,
            outer_edges,
        }
    }

    pub fn len(&self) -> usize {
        self.groups.len()
    }

    pub fn is_empty(&self) -> bool {
        self.groups.is_empty()
    }

    pub fn group(&self, g: usize) -> (&[NodeKey], &[(NodeKey, NodeKey)]) {
        (&self.groups[g].1, &self.inner_edges[g])
    }

    pub fn outer_graph(&self) -> (Vec<NodeKey>, Vec<(NodeKey, NodeKey)>) {
        (
            (0..self.groups.len()).map(NodeKey::new).collect(),
            self.outer_edges.clone(),
        )
    }
}

struct Laws {
    outer: Vec<Box<dyn Force>>,
    inner: Vec<Vec<Box<dyn Force>>>,
}

#[cfg(not(feature = "engine"))]
struct Centroids;

#[cfg(feature = "engine")]
struct Centroids {
    bodies: RigidBodySet,
    colliders: ColliderSet,
    joints: ImpulseJointSet,
    by_group: HashMap<NodeKey, RigidBodyHandle>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Only {
    All,
    Outer(usize, usize),
    Inner(usize, usize),
}

pub struct Grouped {
    partition: Arc<Partition>,
    laws: Arc<Mutex<Laws>>,
    centroids: Arc<Mutex<Centroids>>,
    spread: Spread,
    only: Only,
}

impl Grouped {
    pub fn new(
        partition: Partition,
        outer: Vec<Box<dyn Force>>,
        inner: Vec<Vec<Box<dyn Force>>>,
    ) -> Self {
        assert_eq!(inner.len(), partition.len(), "one inner law per group");
        #[cfg(feature = "engine")]
        let centroids = {
            let mut bodies = RigidBodySet::new();
            let by_group = (0..partition.len())
                .map(|g| {
                    let handle = bodies.insert(RigidBodyBuilder::dynamic().build());
                    (NodeKey::new(g), handle)
                })
                .collect();
            Centroids {
                bodies,
                colliders: ColliderSet::new(),
                joints: ImpulseJointSet::new(),
                by_group,
            }
        };
        #[cfg(not(feature = "engine"))]
        let centroids = Centroids;
        Self {
            partition: Arc::new(partition),
            laws: Arc::new(Mutex::new(Laws { outer, inner })),
            centroids: Arc::new(Mutex::new(centroids)),
            spread: Spread::WeightShare,
            only: Only::All,
        }
    }

    pub fn with_spread(mut self, spread: Spread) -> Self {
        self.spread = spread;
        self
    }

    pub fn partition(&self) -> &Partition {
        &self.partition
    }

    fn laws(&self) -> std::sync::MutexGuard<'_, Laws> {
        self.laws.lock().unwrap_or_else(|p| p.into_inner())
    }

    #[cfg(feature = "engine")]
    fn members(
        &self,
        g: usize,
        bodies_by_node: &HashMap<NodeKey, RigidBodyHandle>,
    ) -> HashMap<NodeKey, RigidBodyHandle> {
        self.partition
            .group(g)
            .0
            .iter()
            .filter_map(|k| Some((*k, *bodies_by_node.get(k)?)))
            .collect()
    }

    #[cfg(feature = "engine")]
    fn run_inner(
        &self,
        laws: &Laws,
        ctx: &mut ForceContext<'_>,
        dt: f32,
        only: Option<(usize, usize)>,
    ) {
        for g in 0..self.partition.len() {
            let members = self.members(g, ctx.bodies_by_node);
            if members.is_empty() {
                continue;
            }
            let mut masked = ForceContext {
                bodies: &mut *ctx.bodies,
                colliders: ctx.colliders,
                joints: &mut *ctx.joints,
                bodies_by_node: &members,
                edges: self.partition.group(g).1,
                repulsion: None,
                step: ctx.step,
                field_clock: ctx.field_clock,
            };
            apply_terms(&laws.inner[g], &mut masked, dt, only);
        }
    }

    #[cfg(feature = "engine")]
    fn run_outer(
        &self,
        laws: &Laws,
        ctx: &mut ForceContext<'_>,
        dt: f32,
        only: Option<(usize, usize)>,
    ) {
        let groups: Vec<Vec<(RigidBodyHandle, Vector, Vector)>> = (0..self.partition.len())
            .map(|g| {
                let mut members: Vec<_> = self
                    .members(g, ctx.bodies_by_node)
                    .into_iter()
                    .filter_map(|(k, h)| {
                        let b = ctx.bodies.get(h)?;
                        Some((k.index(), h, b.translation(), b.linvel()))
                    })
                    .collect();
                members.sort_by_key(|m| m.0);
                members.into_iter().map(|(_, h, x, v)| (h, x, v)).collect()
            })
            .collect();
        let mut world = self.centroids.lock().unwrap_or_else(|p| p.into_inner());
        let world = &mut *world;
        for (g, members) in groups.iter().enumerate() {
            let n = members.len().max(1) as f32;
            let (x, v) = members
                .iter()
                .fold((Vector::ZERO, Vector::ZERO), |(x, v), m| (x + m.1, v + m.2));
            if let Some(body) = world
                .by_group
                .get(&NodeKey::new(g))
                .and_then(|h| world.bodies.get_mut(*h))
            {
                body.reset_forces(false);
                body.set_translation(x / n, false);
                body.set_linvel(v / n, false);
            }
        }
        let (_, outer_edges) = self.partition.outer_graph();
        let mut outer_ctx = ForceContext {
            bodies: &mut world.bodies,
            colliders: &world.colliders,
            joints: &mut world.joints,
            bodies_by_node: &world.by_group,
            edges: &outer_edges,
            repulsion: None,
            step: ctx.step,
            field_clock: ctx.field_clock,
        };
        apply_terms(&laws.outer, &mut outer_ctx, dt, only);
        for (g, members) in groups.iter().enumerate() {
            let Some(force) = world
                .by_group
                .get(&NodeKey::new(g))
                .and_then(|h| world.bodies.get(*h))
                .map(|b| b.user_force())
            else {
                continue;
            };
            if members.is_empty() {
                continue;
            }
            let share = match self.spread {
                Spread::WeightShare => force / members.len() as f32,
                #[cfg(test)]
                Spread::FullForce => force,
            };
            for (handle, _, _) in members {
                if let Some(body) = ctx.bodies.get_mut(*handle) {
                    body.add_force(share, true);
                }
            }
        }
    }

    fn locate(&self, laws: &Laws, term: usize) -> Only {
        let outer = flat_terms(&laws.outer);
        if term < outer.len() {
            let (f, t) = outer[term];
            return Only::Outer(f, t);
        }
        let inner = laws
            .inner
            .first()
            .map(|l| flat_terms(l))
            .unwrap_or_default();
        match inner.get(term - outer.len()) {
            Some(&(f, t)) => Only::Inner(f, t),
            None => Only::All,
        }
    }

    fn group_layout(&self, g: usize, layout: &Layout<'_>) -> Vec<(NodeKey, Vector)> {
        let at: HashMap<NodeKey, Vector> = layout.nodes.iter().copied().collect();
        self.partition
            .group(g)
            .0
            .iter()
            .filter_map(|k| Some((*k, *at.get(k)?)))
            .collect()
    }
}

fn flat_terms(forces: &[Box<dyn Force>]) -> Vec<(usize, usize)> {
    forces
        .iter()
        .enumerate()
        .flat_map(|(f, force)| (0..force.terms().len()).map(move |t| (f, t)))
        .collect()
}

#[cfg(feature = "engine")]
fn apply_terms(
    forces: &[Box<dyn Force>],
    ctx: &mut ForceContext<'_>,
    dt: f32,
    only: Option<(usize, usize)>,
) {
    match only {
        None => {
            for force in forces {
                force.apply(ctx, dt);
            }
        },
        Some((f, t)) => match forces[f].isolate(t) {
            Some(alone) => alone.apply(ctx, dt),
            None => forces[f].apply(ctx, dt),
        },
    }
}

impl Force for Grouped {
    #[cfg(feature = "engine")]
    fn apply(&self, ctx: &mut ForceContext<'_>, dt: f32) {
        let laws = self.laws();
        match self.only {
            Only::All => {
                self.run_inner(&laws, ctx, dt, None);
                self.run_outer(&laws, ctx, dt, None);
            },
            Only::Outer(f, t) => self.run_outer(&laws, ctx, dt, Some((f, t))),
            Only::Inner(f, t) => self.run_inner(&laws, ctx, dt, Some((f, t))),
        }
    }

    fn wants_tick(&self) -> bool {
        let laws = self.laws();
        laws.outer.iter().any(|f| f.wants_tick())
            || laws.inner.iter().flatten().any(|f| f.wants_tick())
    }
}

impl Declared for Grouped {
    fn terms(&self) -> Vec<Term> {
        let laws = self.laws();
        let outer = laws.outer.iter().flat_map(|f| f.terms()).map(|mut term| {
            if term.topology.is_internal() {
                term.topology = Topology::Groups;
            }
            term
        });
        let inner = laws
            .inner
            .first()
            .map(|l| l.iter().flat_map(|f| f.terms()).collect::<Vec<_>>())
            .unwrap_or_default();
        let all: Vec<Term> = outer.chain(inner).collect();
        match self.only {
            Only::All => all,
            only => (0..all.len())
                .find(|&i| self.locate(&laws, i) == only)
                .map(|i| vec![all[i]])
                .unwrap_or_default(),
        }
    }

    fn isolate(&self, term: usize) -> Option<Box<dyn Force>> {
        if self.only != Only::All {
            return None;
        }
        let only = self.locate(&self.laws(), term);
        (only != Only::All).then(|| {
            Box::new(Grouped {
                partition: self.partition.clone(),
                laws: self.laws.clone(),
                centroids: self.centroids.clone(),
                spread: self.spread,
                only,
            }) as Box<dyn Force>
        })
    }

    fn energy(&self, term: usize, layout: &Layout<'_>) -> Option<f64> {
        let laws = self.laws();
        let only = match self.only {
            Only::All => self.locate(&laws, term),
            fixed => fixed,
        };
        match only {
            Only::All => None,
            Only::Outer(f, t) => {
                let centroids: Vec<(NodeKey, Vector)> = (0..self.partition.len())
                    .map(|g| {
                        let members = self.group_layout(g, layout);
                        let n = members.len().max(1) as f32;
                        let c = members.iter().fold(Vector::ZERO, |c, m| c + m.1) / n;
                        (NodeKey::new(g), c)
                    })
                    .collect();
                let (_, edges) = self.partition.outer_graph();
                laws.outer[f].energy(
                    t,
                    &Layout {
                        nodes: &centroids,
                        edges: &edges,
                    },
                )
            },
            Only::Inner(f, t) => (0..self.partition.len())
                .map(|g| {
                    let nodes = self.group_layout(g, layout);
                    laws.inner[g][f].energy(
                        t,
                        &Layout {
                            nodes: &nodes,
                            edges: self.partition.group(g).1,
                        },
                    )
                })
                .sum(),
        }
    }
}

#[cfg(all(test, feature = "engine"))]
mod tests;
