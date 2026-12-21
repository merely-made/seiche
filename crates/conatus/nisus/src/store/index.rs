use std::{cmp::Ordering, collections::BTreeSet, sync::Arc};

type Point = [i64; 3];

pub(super) trait Key: Ord + Copy {
    type Bounds: Copy + std::fmt::Debug;
    fn compare(&self, other: &Self) -> Ordering {
        self.cmp(other)
    }
    fn bounds(self, children: impl Iterator<Item = Self::Bounds>) -> Self::Bounds;
}

impl Key for u64 {
    type Bounds = ();
    fn bounds(self, _: impl Iterator<Item = ()>) {}
}

impl Key for [u8; 32] {
    type Bounds = ();
    fn bounds(self, _: impl Iterator<Item = ()>) {}
}

impl Key for Point {
    type Bounds = (Point, Point);
    fn compare(&self, other: &Self) -> Ordering {
        let axis = (0..3)
            .min_by_key(|&axis| (self[axis] ^ other[axis]).leading_zeros())
            .unwrap();
        self[axis].cmp(&other[axis])
    }
    fn bounds(self, children: impl Iterator<Item = Self::Bounds>) -> Self::Bounds {
        children.fold((self, self), |(mut low, mut high), (lo, hi)| {
            for i in 0..3 {
                low[i] = low[i].min(lo[i]);
                high[i] = high[i].max(hi[i]);
            }
            (low, high)
        })
    }
}

#[derive(Debug, Clone)]
struct Node<K: Key, V> {
    key: K,
    value: V,
    height: u8,
    count: usize,
    bounds: K::Bounds,
    children: [Tree<K, V>; 2],
}

#[derive(Debug, Clone)]
pub(super) struct Tree<K: Key, V>(Option<Arc<Node<K, V>>>);

impl<K: Key, V> Default for Tree<K, V> {
    fn default() -> Self {
        Self(None)
    }
}

impl<K: Key, V: PartialEq> PartialEq for Tree<K, V> {
    fn eq(&self, other: &Self) -> bool {
        self.len() == other.len() && self.iter().eq(other.iter())
    }
}

impl<K: Key, V> Node<K, V> {
    fn refresh(&mut self) {
        self.height = 1 + self.children[0].height().max(self.children[1].height());
        self.count = 1 + self.children[0].len() + self.children[1].len();
        self.bounds = self.key.bounds(
            self.children
                .iter()
                .filter_map(|c| c.0.as_ref().map(|n| n.bounds)),
        );
    }
}

impl<K: Key, V> Tree<K, V> {
    pub fn len(&self) -> usize {
        self.0.as_ref().map_or(0, |n| n.count)
    }
    fn height(&self) -> u8 {
        self.0.as_ref().map_or(0, |n| n.height)
    }

    pub fn get(&self, key: &K) -> Option<&V> {
        let mut node = self;
        while let Some(n) = &node.0 {
            match key.compare(&n.key) {
                Ordering::Equal => return Some(&n.value),
                ord => node = &n.children[usize::from(ord == Ordering::Greater)],
            }
        }
        None
    }

    fn collect<'a>(
        &'a self,
        out: &mut Vec<(&'a K, &'a V)>,
        allow: &impl Fn(&K::Bounds) -> bool,
        include: &impl Fn(&K) -> bool,
        visits: &mut usize,
    ) {
        let Some(n) = &self.0 else { return };
        *visits += 1;
        if !allow(&n.bounds) {
            return;
        }
        n.children[0].collect(out, allow, include, visits);
        if include(&n.key) {
            out.push((&n.key, &n.value));
        }
        n.children[1].collect(out, allow, include, visits);
    }

    pub fn iter(&self) -> impl Iterator<Item = (&K, &V)> {
        let mut out = Vec::with_capacity(self.len());
        self.collect(&mut out, &|_| true, &|_| true, &mut 0);
        out.sort_unstable_by_key(|(k, _)| **k);
        out.into_iter()
    }

    pub fn bytes(
        &self,
        seen: &mut BTreeSet<usize>,
        extra: &impl Fn(&V, &mut BTreeSet<usize>) -> usize,
    ) -> usize {
        let Some(n) = &self.0 else { return 0 };
        if !seen.insert(Arc::as_ptr(n) as usize) {
            return 0;
        }
        size_of::<Node<K, V>>()
            + 2 * size_of::<usize>()
            + extra(&n.value, seen)
            + n.children
                .iter()
                .map(|c| c.bytes(seen, extra))
                .sum::<usize>()
    }
}

impl<V> Tree<Point, V> {
    pub fn range(&self, min: Point, max: Point, visits: &mut usize) -> Vec<(&Point, &V)> {
        let mut out = Vec::new();
        if (0..3).all(|i| min[i] < max[i]) {
            self.collect(
                &mut out,
                &|(lo, hi)| (0..3).all(|i| hi[i] >= min[i] && lo[i] < max[i]),
                &|k| (0..3).all(|i| min[i] <= k[i] && k[i] < max[i]),
                visits,
            );
            out.sort_unstable_by_key(|(k, _)| **k);
        }
        out
    }
}

impl<K: Key, V: Clone> Tree<K, V> {
    pub fn insert(&mut self, key: K, value: V) -> Option<V> {
        let Some(root) = &mut self.0 else {
            self.0 = Some(Arc::new(Node {
                key,
                value,
                height: 1,
                count: 1,
                bounds: key.bounds(std::iter::empty()),
                children: Default::default(),
            }));
            return None;
        };
        let n = Arc::make_mut(root);
        let cmp = key.compare(&n.key);
        if cmp == Ordering::Equal {
            return Some(std::mem::replace(&mut n.value, value));
        }
        let prev = n.children[usize::from(cmp == Ordering::Greater)].insert(key, value);
        self.balance();
        prev
    }
    pub fn remove(&mut self, key: &K) -> Option<V> {
        let n = Arc::make_mut(self.0.as_mut()?);
        let cmp = key.compare(&n.key);
        let previous = if cmp == Ordering::Equal {
            if let Some(empty) = n.children.iter().position(|c| c.0.is_none()) {
                let previous = n.value.clone();
                *self = std::mem::take(&mut n.children[1 - empty]);
                return Some(previous);
            }
            let mut successor = &n.children[1];
            while let Some(next) = &successor.0 {
                if next.children[0].0.is_none() {
                    break;
                }
                successor = &next.children[0];
            }
            n.key = successor.0.as_ref()?.key;
            let replacement = n.children[1].remove(&n.key)?;
            std::mem::replace(&mut n.value, replacement)
        } else {
            n.children[usize::from(cmp == Ordering::Greater)].remove(key)?
        };
        self.balance();
        Some(previous)
    }
    fn balance(&mut self) {
        let root = Arc::make_mut(self.0.as_mut().unwrap());
        root.refresh();
        let [l, r] = root.children.each_ref().map(Self::height);
        if l.abs_diff(r) <= 1 {
            return;
        }
        let dir = usize::from(r > l);
        let branch = &mut root.children[dir];
        let inner = &branch.0.as_ref().unwrap().children;
        if inner[1 - dir].height() > inner[dir].height() {
            branch.rotate(1 - dir)
        }
        self.rotate(dir)
    }
    fn rotate(&mut self, dir: usize) {
        let mut root = self.0.take().unwrap();
        let n = Arc::make_mut(&mut root);
        let mut pivot = n.children[dir].0.take().unwrap();
        let next = Arc::make_mut(&mut pivot);
        n.children[dir] = std::mem::take(&mut next.children[1 - dir]);
        n.refresh();
        next.children[1 - dir].0 = Some(root);
        next.refresh();
        self.0 = Some(pivot);
    }
}
