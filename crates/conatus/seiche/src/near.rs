use crate::vector::Vector;

const ROOM: f32 = 1.001;

pub(crate) fn each_cell(places: &[Vector], cutoff: f32, mut visit: impl FnMut(&[u32], &[u32])) {
    let side = cutoff * ROOM;
    let cell = |at: &Vector| ((at.y / side).floor() as i32, (at.x / side).floor() as i32);
    let mut nodes: Vec<_> = places.iter().map(cell).zip(0_u32..).collect();
    nodes.sort_unstable();
    let (mut members, mut near) = (Vec::new(), Vec::new());
    for same in nodes.chunk_by(|a, b| a.0 == b.0) {
        let (row, column) = same[0].0;
        let (first, last) = (column.saturating_sub(1), column.saturating_add(1));
        members.clear();
        members.extend(same.iter().map(|(_, node)| *node));
        near.clear();
        for row in row.saturating_sub(1)..=row.saturating_add(1) {
            let from = nodes.partition_point(|(cell, _)| *cell < (row, first));
            let rest = &nodes[from..];
            let to = rest.partition_point(|(cell, _)| *cell <= (row, last));
            near.extend(rest[..to].iter().map(|(_, node)| *node));
        }
        near.sort();
        visit(&members, &near);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn places() -> Vec<Vector> {
        let mut places: Vec<_> = (0..600)
            .map(|node| {
                let (angle, radius) = (node as f32 * 2.399_963, 31.0 * (node as f32).sqrt());
                Vector::new(radius * angle.cos(), radius * angle.sin())
            })
            .collect();
        for x in [-300.0, -100.0, 0.0, 100.0, 200.0, 1.0e6, 1.0e6 + 100.0, 1.0e12] {
            places.extend([Vector::new(x, 0.0), Vector::new(x, -100.0), Vector::new(x, 0.0)]);
        }
        places
    }

    #[test]
    fn every_node_meets_everyone_within_the_cutoff_in_order() {
        let places = places();
        let mut met = vec![None; places.len()];
        each_cell(&places, 100.0, |members, near| {
            assert!(near.is_sorted());
            for &node in members {
                assert!(met[node as usize].replace(near.to_vec()).is_none());
            }
        });
        for (node, near) in met.into_iter().enumerate() {
            let near = near.unwrap();
            assert!(near.len() < places.len() / 2);
            for (other, place) in places.iter().enumerate() {
                if (places[node] - *place).length() <= 100.0 {
                    assert!(near.contains(&(other as u32)), "{node} misses {other}");
                }
            }
        }
    }
}
