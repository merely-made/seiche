use std::collections::HashMap;

#[cfg(feature = "engine")]
use rapier2d::prelude::*;
#[cfg(not(feature = "engine"))]
use crate::vector::Vector;

pub use seiche_model::terms::{
    CONTACTS, Class, Currency, DAMPING, Kernel, Metric, Observable, PIN, State, Term, Topology,
};

use crate::{Force, NodeKey};

#[derive(Clone, Copy, Debug)]
pub struct Layout<'a> {
    pub nodes: &'a [(NodeKey, Vector)],
    pub edges: &'a [(NodeKey, NodeKey)],
}

impl Layout<'_> {
    pub fn index(&self) -> HashMap<NodeKey, usize> {
        self.nodes
            .iter()
            .enumerate()
            .map(|(i, (key, _))| (*key, i))
            .collect()
    }

    pub fn distance(&self, i: usize, j: usize) -> f64 {
        let (a, b) = (self.nodes[i].1, self.nodes[j].1);
        (f64::from(a.x) - f64::from(b.x)).hypot(f64::from(a.y) - f64::from(b.y))
    }

    pub fn at(&self, i: usize) -> (f64, f64) {
        let p = self.nodes[i].1;
        (f64::from(p.x), f64::from(p.y))
    }

    pub fn edge_indices(&self) -> Vec<(usize, usize)> {
        let index = self.index();
        self.edges
            .iter()
            .filter_map(|(a, b)| Some((*index.get(a)?, *index.get(b)?)))
            .filter(|(i, j)| i != j)
            .collect()
    }
}

pub trait Declared {
    fn terms(&self) -> Vec<Term>;

    fn isolate(&self, _term: usize) -> Option<Box<dyn Force>> {
        None
    }

    fn energy(&self, _term: usize, _layout: &Layout<'_>) -> Option<f64> {
        None
    }

    fn metric(&self, _term: usize, _layout: &Layout<'_>) -> Option<Vec<f64>> {
        None
    }

    fn resident(&self, _term: usize) -> bool {
        false
    }

    fn scale(&self, _term: usize) -> Option<crate::scale::Scale> {
        None
    }

    fn reweighted(&self, _term: usize, _weight: f64) -> Option<Box<dyn Force>> {
        None
    }
}

pub(crate) fn floored_inverse(s: f64, d: f64, m: f64) -> f64 {
    if d >= m {
        s / d
    } else {
        s / m + s * (m * m - d * d) / (2.0 * m * m * m)
    }
}

pub(crate) fn floored_log(d: f64, m: f64) -> f64 {
    if d >= m {
        d.ln()
    } else {
        m.ln() - 0.5 + d * d / (2.0 * m * m)
    }
}

pub(crate) fn spring(k: f64, d: f64, rest: f64) -> f64 {
    0.5 * k * (d - rest) * (d - rest)
}

pub(crate) fn harmonic(
    s: f64,
    layout: &Layout<'_>,
    target: impl Fn(usize) -> Option<(f64, f64)>,
) -> f64 {
    (0..layout.nodes.len())
        .filter_map(|i| {
            let (tx, ty) = target(i)?;
            let (x, y) = layout.at(i);
            Some(0.5 * s * ((x - tx).powi(2) + (y - ty).powi(2)))
        })
        .sum()
}
