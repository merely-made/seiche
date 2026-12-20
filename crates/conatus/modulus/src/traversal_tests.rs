use std::collections::{BTreeMap, BTreeSet};
use std::sync::OnceLock;

use super::*;
use crate::trace::brick_material_at;

mod accumulated;
mod content;
mod exact;
mod scenes;

use accumulated::accumulated;
use exact::{Exact, exact};
use scenes::{
    BOARD_FAR, Ray, Stream, TEXTURE, board_frame, board_map, board_ray, board_sample, material_of,
    stress_scenes,
};

const TIE: f64 = 3.0;

const BANDS: [f64; 6] = [1.0, 2.0, 3.0, 4.0, 8.0, 16.0];

fn landing(hit: Option<BrickHit>) -> Option<([i32; 3], u8, [f32; 3])> {
    hit.map(|hit| (hit.voxel, hit.material, hit.normal))
}

#[derive(Debug, Default)]
struct Tally {
    rays: usize,
    ties: usize,
    faults: usize,
    exhausted: usize,
    widest: f64,
    bands: [usize; 7],
}

impl Tally {
    fn add(&mut self, walked: Option<BrickHit>, truth: &Exact) {
        self.rays += 1;
        if truth.exhausted {
            self.exhausted += 1;
        } else if landing(walked) != landing(truth.hit) {
            self.bands[BANDS.iter().filter(|band| truth.margin >= **band).count()] += 1;
            if truth.margin < TIE {
                self.ties += 1;
            } else {
                self.faults += 1;
                self.widest = self.widest.max(truth.margin);
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Walk {
    Shader,
    Accumulated,
}

struct Walked {
    shader: BrickTrace,
    accumulated: Option<BrickHit>,
    exact: Exact,
}

impl Walked {
    fn by(&self, walk: Walk) -> Option<BrickHit> {
        match (walk, self.shader) {
            (Walk::Shader, BrickTrace::Hit(hit)) => Some(hit),
            (Walk::Shader, _) => None,
            (Walk::Accumulated, _) => self.accumulated,
        }
    }
}

fn walks(map: &BrickMap, far: f32, rays: &[Ray]) -> Vec<Walked> {
    let space = BrickTraceSpace::from_map(map);
    let material = |voxel| brick_material_at(map, voxel);
    rays.iter()
        .map(|&(eye, direction)| Walked {
            shader: map.trace(eye, direction, far),
            accumulated: accumulated(map, far, eye, direction),
            exact: exact(&space, far, eye, direction, material),
        })
        .collect()
}

fn board(texels: &[(u32, u32)]) -> [Vec<Walked>; 3] {
    let rays: Vec<Ray> = texels.iter().map(|&(px, py)| board_ray(px, py)).collect();
    [0, 1, 2].map(|headroom| walks(&board_map(headroom), BOARD_FAR, &rays))
}

fn sampled() -> &'static [Vec<Walked>; 3] {
    static SAMPLE: OnceLock<[Vec<Walked>; 3]> = OnceLock::new();
    SAMPLE.get_or_init(|| board(&board_sample()))
}

fn spread() -> Vec<Walked> {
    stress_scenes(3, 512)
        .iter()
        .flat_map(|scene| walks(&scene.map, scene.far, &scene.rays))
        .collect()
}

fn moved(a: &[Walked], b: &[Walked], walk: Walk) -> usize {
    a.iter()
        .zip(b)
        .filter(|(a, b)| landing(a.by(walk)) != landing(b.by(walk)))
        .count()
}

fn tally(walked: &[Walked], walk: Walk) -> Tally {
    let mut tally = Tally::default();
    for ray in walked {
        tally.add(ray.by(walk), &ray.exact);
    }
    tally
}

#[test]
fn the_board_rays_are_the_probe_s_bit_for_bit() {
    let probe: [((u32, u32), [f64; 3]); 2] = [
        (
            (445, 153),
            [
                428.146_057_128_906_25,
                856.990_722_656_25,
                407.884_948_730_468_75,
            ],
        ),
        (
            (445, 156),
            [
                428.146_057_128_906_25,
                856.174_255_371_093_8,
                407.884_948_730_468_75,
            ],
        ),
    ];
    for ((px, py), eye) in probe {
        assert_eq!(
            board_ray(px, py).0,
            eye.map(|v| v as f32),
            "texel ({px}, {py})"
        );
    }
    assert_eq!(board_frame().len(), (TEXTURE[0] * TEXTURE[1]) as usize);
}

#[test]
fn the_exact_walk_does_not_depend_on_the_headroom() {
    let [zero, one, two] = sampled();
    let exact =
        |walked: &[Walked]| -> Vec<_> { walked.iter().map(|ray| landing(ray.exact.hit)).collect() };
    assert_eq!(exact(zero), exact(one));
    assert_eq!(exact(zero), exact(two));
    assert!(zero.iter().all(|ray| !ray.exact.exhausted));
}

#[test]
fn the_probe_s_texel_lands_on_the_exact_voxel_at_any_headroom() {
    let exact_voxel = Some([-619, 1, -640]);
    let walked = board(&[(445, 153)]);
    let voxel = |headroom: usize, walk| walked[headroom][0].by(walk).map(|hit| hit.voxel);
    assert_eq!(voxel(0, Walk::Accumulated), exact_voxel);
    assert_eq!(voxel(1, Walk::Accumulated), Some([-620, 1, -640]));
    for (headroom, walked) in walked.iter().enumerate() {
        assert_eq!(voxel(headroom, Walk::Shader), exact_voxel);
        assert_eq!(walked[0].exact.hit.map(|hit| hit.voxel), exact_voxel);
    }
}

#[test]
fn headroom_no_longer_moves_a_texel() {
    let [zero, one, two] = sampled();
    let control = Walk::Accumulated;
    assert_eq!(
        (moved(zero, one, control), moved(zero, two, control)),
        (330, 660)
    );
    let shader = Walk::Shader;
    assert_eq!((moved(zero, one, shader), moved(zero, two, shader)), (0, 0));
}

#[test]
fn the_shader_s_walk_leaves_the_exact_walk_only_at_ties() {
    let [zero, one, two] = sampled();
    let spread = spread();
    for walk in [Walk::Accumulated, Walk::Shader] {
        println!(
            "{walk:?}\n board headroom 0: {:?}\n board headroom 1: {:?}\n \
             board headroom 2: {:?}\n spread: {:?}",
            tally(zero, walk),
            tally(one, walk),
            tally(two, walk),
            tally(&spread, walk),
        );
    }
    let control = Walk::Accumulated;
    assert!(tally(one, control).faults > tally(zero, control).faults);
    assert!(tally(&spread, control).faults > 0, "the control drifts");
    for walked in [zero, one, two, &spread] {
        let shader = tally(walked, Walk::Shader);
        assert_eq!((shader.faults, shader.exhausted), (0, 0), "{shader:?}");
        for ray in walked {
            let spent = matches!(ray.shader, BrickTrace::Exhausted);
            assert_eq!(spent, ray.exact.exhausted);
        }
    }
}

#[test]
#[ignore = "a receipt run by hand"]
fn receipt() {
    let [zero, one, two] = board(&board_frame());
    let bands: Vec<Vec<Walked>> = stress_scenes(12, 2048)
        .chunks(12)
        .map(|band| {
            band.iter()
                .flat_map(|scene| walks(&scene.map, scene.far, &scene.rays))
                .collect()
        })
        .collect();
    for walk in [Walk::Accumulated, Walk::Shader] {
        println!(
            "{walk:?}, board frame of {} texels\n headroom 0: {:?}\n headroom 1: {:?}\n \
             headroom 2: {:?}\n moved by headroom 1: {}, by headroom 2: {}",
            zero.len(),
            tally(&zero, walk),
            tally(&one, walk),
            tally(&two, walk),
            moved(&zero, &one, walk),
            moved(&zero, &two, walk),
        );
        for (reach, walked) in bands.iter().enumerate() {
            println!(" spread, reach band {reach}: {:?}", tally(walked, walk));
        }
    }
}
