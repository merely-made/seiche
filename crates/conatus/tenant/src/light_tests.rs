// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! The block's validity and S5a's GPU form over seeded draws: `packed`
//! carries what it is given, and `LIGHT_BLOCK_WGSL` validates under naga
//! with the same layout.

use naga::valid::{Capabilities, ValidationFlags, Validator};

use super::*;

/// splitmix64 from a seed, so every run draws the same.
struct Draws(u64);

impl Draws {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }

    fn real(&mut self, low: f32, high: f32) -> f32 {
        let unit = (self.next() >> 40) as f32 / (1u64 << 24) as f32;
        low + (high - low) * unit
    }

    fn three(&mut self, low: f32, high: f32) -> [f32; 3] {
        [
            self.real(low, high),
            self.real(low, high),
            self.real(low, high),
        ]
    }

    fn flag(&mut self) -> bool {
        self.next() & 1 == 1
    }

    fn block(&mut self, points: usize) -> LightBlock {
        let sun = self.flag().then(|| {
            let mut direction = self.three(-1.0, 1.0);
            if direction == [0.0; 3] {
                direction = [0.0, -1.0, 0.0];
            }
            Sun {
                direction,
                color: self.three(0.0, 1.0),
                intensity: self.real(0.0, 8.0),
                casts_shadows: self.flag(),
            }
        });
        LightBlock {
            sun,
            ambient: Ambient {
                color: self.three(0.0, 1.0),
                intensity: self.real(0.0, 1.0),
            },
            points: (0..points)
                .map(|_| PointLight {
                    position: self.three(-500.0, 500.0),
                    color: self.three(0.0, 1.0),
                    intensity: self.real(0.0, 64.0),
                    radius: self.real(0.01, 64.0),
                    casts_shadows: self.flag(),
                })
                .collect(),
        }
    }
}

fn torch() -> PointLight {
    PointLight {
        position: [1.0, 2.0, 3.0],
        color: [1.0, 0.8, 0.6],
        intensity: 4.0,
        radius: 6.0,
        casts_shadows: true,
    }
}

#[test]
fn validity_rejects_what_the_shaders_cannot_use() {
    let mut block = LightBlock {
        points: vec![torch()],
        ..Default::default()
    };
    assert!(block.is_valid());
    block.points[0].radius = 0.0;
    assert!(!block.is_valid(), "zero radius");
    block.points[0] = torch();
    block.sun = Some(Sun {
        direction: [0.0; 3],
        color: [1.0; 3],
        intensity: 1.0,
        casts_shadows: true,
    });
    assert!(!block.is_valid(), "zero sun direction");
    block.sun = None;
    block.ambient.intensity = f32::NAN;
    assert!(!block.is_valid(), "NaN ambient");
}

fn flag(on: bool) -> f32 {
    if on { 1.0 } else { 0.0 }
}

fn times(color: [f32; 3], intensity: f32) -> [f32; 3] {
    color.map(|c| c * intensity)
}

#[test]
fn packing_carries_the_block_and_zeroes_the_rest() {
    let mut draws = Draws(0x5_a11a);
    for _ in 0..256 {
        let max = draws.below(65) as usize;
        let count = draws.below(max as u64 + 1) as usize;
        let block = draws.block(count);
        let packed = block
            .packed(max)
            .expect("a valid block within the cap packs");
        assert_eq!(packed.len(), LightBlock::packed_len(max));
        assert_eq!(
            packed[0],
            [count as f32, flag(block.sun.is_some()), 0.0, 0.0]
        );
        match block.sun {
            Some(sun) => {
                let d = packed[1];
                let length = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                assert!((length - 1.0).abs() < 1e-6, "sun direction is unit");
                let along =
                    d[0] * sun.direction[0] + d[1] * sun.direction[1] + d[2] * sun.direction[2];
                let norm = sun.direction.iter().map(|x| x * x).sum::<f32>().sqrt();
                assert!(
                    (along - norm).abs() <= 1e-5 * norm,
                    "and points the sun's way"
                );
                assert_eq!(d[3], flag(sun.casts_shadows));
                let [r, g, b] = times(sun.color, sun.intensity);
                assert_eq!(packed[2], [r, g, b, 0.0]);
            },
            None => assert_eq!([packed[1], packed[2]], [[0.0; 4]; 2]),
        }
        let [r, g, b] = times(block.ambient.color, block.ambient.intensity);
        assert_eq!(packed[3], [r, g, b, 0.0]);
        for (i, point) in block.points.iter().enumerate() {
            let [x, y, z] = point.position;
            assert_eq!(packed[4 + 2 * i], [x, y, z, point.radius]);
            let [r, g, b] = times(point.color, point.intensity);
            assert_eq!(packed[5 + 2 * i], [r, g, b, flag(point.casts_shadows)]);
        }
        assert!(
            packed[4 + 2 * count..].iter().all(|v| *v == [0.0; 4]),
            "unused points are zero"
        );
    }
}

#[test]
fn packing_refuses_invalid_blocks_and_too_many_points() {
    let mut draws = Draws(0xbad_11e);
    for _ in 0..128 {
        let max = draws.below(17) as usize;
        let count = draws.below(max as u64 + 1) as usize;
        let mut block = draws.block(count);
        let spoiled = match draws.below(5) {
            0 => {
                block.ambient.intensity = -1.0;
                LightError::Invalid
            },
            1 => {
                block.ambient.color[draws.below(3) as usize] = f32::INFINITY;
                LightError::Invalid
            },
            2 if count > 0 => {
                block.points[draws.below(count as u64) as usize].radius = 0.0;
                LightError::Invalid
            },
            3 => {
                block.ambient.color = [f32::MAX; 3];
                block.ambient.intensity = 4.0;
                LightError::Invalid
            },
            _ => {
                block.points.push(torch());
                block.points.truncate(max + 1);
                while block.points.len() <= max {
                    block.points.push(torch());
                }
                LightError::TooManyPoints {
                    points: max + 1,
                    max,
                }
            },
        };
        assert_eq!(block.packed(max), Err(spoiled));
    }
    let tiny = LightBlock {
        sun: Some(Sun {
            direction: [1e-40, 0.0, -1e-40],
            color: [1.0; 3],
            intensity: 1.0,
            casts_shadows: false,
        }),
        ..Default::default()
    };
    let packed = tiny
        .packed(0)
        .expect("a subnormal direction still has a way");
    let half = std::f32::consts::FRAC_1_SQRT_2;
    assert!((packed[1][0] - half).abs() < 1e-6 && (packed[1][2] + half).abs() < 1e-6);
}

/// The block's WGSL at `points`, with a fragment stage that reads a uniform
/// block through all three functions, so naga checks the uniform layout.
fn module(points: usize) -> naga::Module {
    let source = format!(
        "const LIGHT_POINTS: u32 = {points}u;\n{LIGHT_BLOCK_WGSL}\n\
         @group(0) @binding(0) var<uniform> lights: LightBlock;\n\
         @fragment fn shade(@location(0) position: vec3<f32>, @location(1) normal: vec3<f32>)\n\
         -> @location(0) vec4<f32> {{\n\
             let block = lights;\n\
             var light = light_ambient(block) + light_sun(block, normal);\n\
             for (var i = 0u; i < u32(block.header.x); i += 1u) {{\n\
                 light += light_point(block, i, position, normal);\n\
             }}\n\
             return vec4<f32>(light, 1.0);\n\
         }}\n"
    );
    naga::front::wgsl::parse_str(&source).expect("the WGSL parses")
}

#[test]
fn the_wgsl_validates_and_lays_out_as_packed() {
    let mut draws = Draws(0x11_9417);
    let mut counts: Vec<usize> = (0..12).map(|_| 1 + draws.below(64) as usize).collect();
    counts.extend([1, 64]);
    for points in counts {
        let module = module(points);
        Validator::new(ValidationFlags::all(), Capabilities::empty())
            .validate(&module)
            .unwrap_or_else(|error| panic!("the WGSL validates at {points} points: {error:?}"));
        let named = |name: &str| {
            module
                .types
                .iter()
                .find(|(_, ty)| ty.name.as_deref() == Some(name))
                .map(|(_, ty)| ty.inner.clone())
                .unwrap_or_else(|| panic!("the WGSL declares {name}"))
        };
        let naga::TypeInner::Struct { members, span } = named("LightBlock") else {
            panic!("LightBlock is a struct");
        };
        let layout: Vec<_> = members
            .iter()
            .map(|member| (member.name.clone().unwrap_or_default(), member.offset))
            .collect();
        let expected = ["header", "sun_direction", "sun_color", "ambient", "points"];
        assert_eq!(
            layout,
            expected
                .iter()
                .enumerate()
                .map(|(i, name)| (name.to_string(), 16 * i as u32))
                .collect::<Vec<_>>()
        );
        assert_eq!(span as usize, 16 * LightBlock::packed_len(points));
        let naga::TypeInner::Array { size, stride, .. } = module.types[members[4].ty].inner else {
            panic!("points is an array");
        };
        assert_eq!(stride, 32);
        assert_eq!(
            size,
            naga::ArraySize::Constant(std::num::NonZeroU32::new(points as u32).unwrap())
        );
        let naga::TypeInner::Struct { members, span } = named("LightPoint") else {
            panic!("LightPoint is a struct");
        };
        let offsets: Vec<_> = members.iter().map(|member| member.offset).collect();
        assert_eq!((offsets, span), (vec![0, 16], 32));
    }
}
