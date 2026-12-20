#[cfg(feature = "engine")]
use rapier2d::prelude::*;

#[cfg(feature = "engine")]
use crate::terms::spring;
#[cfg(feature = "engine")]
use crate::{
    Class, Declared, Force, ForceContext, Kernel, Layout, Observable, Term, Topology,
};
use crate::NodeKey;

pub const DEFAULT_ANCHOR_STIFFNESS: f32 = 12.0;

pub const DEFAULT_ANCHOR_SLACK: f32 = 0.5;

#[derive(Clone, Debug, Default)]
pub struct AnchorSpring {
    anchors: std::collections::HashMap<NodeKey, [f32; 2]>,
    pub stiffness: f32,
    pub slack: f32,
}

impl AnchorSpring {
    pub fn to_spec(&self) -> seiche_model::AnchorSpec {
        let mut anchors: Vec<(NodeKey, (f32, f32))> =
            self.anchors.iter().map(|(k, v)| (*k, (v[0], v[1]))).collect();
        anchors.sort_by_key(|(k, _)| k.index());
        seiche_model::AnchorSpec {
            anchors,
            stiffness: self.stiffness,
            slack: self.slack,
        }
    }

    pub fn from_spec(spec: &seiche_model::AnchorSpec) -> Self {
        let mut spring = Self::new(spec.anchors.iter().copied());
        spring.stiffness = spec.stiffness;
        spring.slack = spec.slack;
        spring
    }

    pub fn new(anchors: impl IntoIterator<Item = (NodeKey, (f32, f32))>) -> Self {
        Self {
            anchors: anchors
                .into_iter()
                .map(|(k, (x, y))| (k, [x, y]))
                .collect(),
            stiffness: DEFAULT_ANCHOR_STIFFNESS,
            slack: DEFAULT_ANCHOR_SLACK,
        }
    }

    pub fn with_stiffness(mut self, stiffness: f32) -> Self {
        self.stiffness = stiffness.max(0.0);
        self
    }

    pub fn len(&self) -> usize {
        self.anchors.len()
    }

    pub fn is_empty(&self) -> bool {
        self.anchors.is_empty()
    }
}

#[cfg(feature = "engine")]
impl Force for AnchorSpring {
    fn apply(&self, ctx: &mut ForceContext<'_>, _dt: f32) {
        if self.stiffness <= 0.0 {
            return;
        }
        for (node, anchor) in &self.anchors {
            let Some(&handle) = ctx.bodies_by_node.get(node) else {
                continue;
            };
            let Some(position) = ctx.bodies.get(handle).map(|b| b.translation()) else {
                continue;
            };
            let offset = Vector::new(anchor[0], anchor[1]) - position;
            let distance = offset.length();
            if distance <= self.slack || distance < 1e-4 {
                continue;
            }
            let pull = offset / distance * (self.stiffness * (distance - self.slack));
            if let Some(body) = ctx.bodies.get_mut(handle) {
                body.add_force(pull, true);
            }
        }
    }
}

#[cfg(feature = "engine")]
impl Declared for AnchorSpring {
    fn scale(&self, _term: usize) -> Option<crate::scale::Scale> {
        Some(crate::scale::Scale {
            reference: crate::scale::Reference::Offset,
            weight: f64::from(self.stiffness) * f64::from(crate::scale::UNIT_LENGTH - self.slack),
        })
    }

    fn reweighted(&self, _term: usize, weight: f64) -> Option<Box<dyn Force>> {
        let mut force = self.clone();
        force.stiffness = (weight / f64::from(crate::scale::UNIT_LENGTH - self.slack)) as f32;
        Some(Box::new(force))
    }

    fn terms(&self) -> Vec<Term> {
        vec![Term::force(
            "anchor",
            Topology::Unary,
            Kernel::Spring,
            Class::E,
            Observable::Residual,
        )]
    }

    fn energy(&self, _term: usize, layout: &Layout<'_>) -> Option<f64> {
        if self.stiffness <= 0.0 {
            return Some(0.0);
        }
        let (k, slack) = (f64::from(self.stiffness), f64::from(self.slack));
        Some(
            layout
                .nodes
                .iter()
                .enumerate()
                .filter_map(|(i, (key, _))| {
                    let anchor = self.anchors.get(key)?;
                    let (x, y) = layout.at(i);
                    let d = (f64::from(anchor[0]) - x).hypot(f64::from(anchor[1]) - y);
                    Some(if d > slack { spring(k, d, slack) } else { 0.0 })
                })
                .sum(),
        )
    }
}

#[cfg(all(test, feature = "engine"))]
mod tests {
    use super::*;

    #[test]
    fn zero_stiffness_is_inert() {
        let force = AnchorSpring::new([(NodeKey::new(0), (10.0, 0.0))]).with_stiffness(0.0);
        assert_eq!(force.stiffness, 0.0);
        assert_eq!(force.len(), 1, "the anchors are kept; only the pull is off");
    }

    #[test]
    fn negative_stiffness_clamps_to_inert() {
        let force = AnchorSpring::new([(NodeKey::new(0), (0.0, 0.0))]).with_stiffness(-5.0);
        assert_eq!(force.stiffness, 0.0, "an anchor never pushes away");
    }

    #[test]
    fn empty_anchors_report_empty() {
        assert!(AnchorSpring::default().is_empty());
    }
}
