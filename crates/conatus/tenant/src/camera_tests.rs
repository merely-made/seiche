// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! The plain camera arithmetic by hand, and (with the `kiss3d` feature)
//! against glam over seeded draws.

use super::*;

fn identity() -> [[f32; 4]; 4] {
    std::array::from_fn(|c| std::array::from_fn(|r| if c == r { 1.0 } else { 0.0 }))
}

/// A quarter turn about y and a translation, under a scaled projection.
fn by_hand() -> Camera {
    let mut view = identity();
    view[0] = [0.0, 0.0, -1.0, 0.0];
    view[2] = [1.0, 0.0, 0.0, 0.0];
    view[3] = [2.0, 3.0, 4.0, 1.0];
    let mut projection = identity();
    projection[0][0] = 0.5;
    projection[1][1] = 0.25;
    projection[2][2] = -0.125;
    projection[3][2] = 1.0;
    Camera {
        view,
        projection,
        near: 0.1,
        far: 100.0,
    }
}

#[test]
fn clip_from_world_is_projection_times_view() {
    let camera = by_hand();
    assert!(camera.is_valid());
    let clip = camera.clip_from_world();
    // Columns: P·v₀, P·v₁, P·v₂, P·v₃.
    assert_eq!(clip[0], [0.0, 0.0, 0.125, 0.0]);
    assert_eq!(clip[1], [0.0, 0.25, 0.0, 0.0]);
    assert_eq!(clip[2], [0.5, 0.0, 0.0, 0.0]);
    assert_eq!(clip[3], [1.0, 0.75, 0.5, 1.0]);
}

#[test]
fn a_scaled_or_projective_view_is_refused() {
    let mut camera = by_hand();
    camera.view[0][2] *= 2.0;
    assert!(!camera.is_valid(), "scaled");
    let mut camera = by_hand();
    camera.view[1][3] = 0.5;
    assert!(!camera.is_valid(), "projective row");
    let mut camera = by_hand();
    camera.projection[2][3] = f32::NAN;
    assert!(!camera.is_valid(), "NaN projection");
    let mut camera = by_hand();
    camera.far = camera.near;
    assert!(!camera.is_valid(), "planes not ordered");
}

#[cfg(feature = "kiss3d")]
mod against_glam {
    use kiss3d::glamx::glam::camera::rh::{proj::directx, view::look_at_mat4};
    use kiss3d::glamx::{Mat4, Vec3, Vec4};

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

        fn real(&mut self, low: f32, high: f32) -> f32 {
            let unit = (self.next() >> 40) as f32 / (1u64 << 24) as f32;
            low + (high - low) * unit
        }

        fn point(&mut self, reach: f32) -> Vec3 {
            Vec3::new(
                self.real(-reach, reach),
                self.real(-reach, reach),
                self.real(-reach, reach),
            )
        }

        /// A look-at view under an orthographic or perspective projection,
        /// spoiled one way in four so validity is tested both ways.
        fn camera(&mut self) -> Camera {
            let eye = self.point(500.0);
            let mut target = self.point(500.0);
            if (target - eye).length() < 1.0 {
                target += Vec3::X * 2.0;
            }
            let forward = (target - eye).normalize();
            let up = if forward.y.abs() > 0.99 {
                Vec3::X
            } else {
                Vec3::Y
            };
            let near = self.real(0.01, 2.0);
            let far = near + self.real(1.0, 1000.0);
            let projection = if self.next() & 1 == 0 {
                let half = Vec3::new(self.real(1.0, 64.0), self.real(1.0, 64.0), 0.0);
                directx::orthographic(-half.x, half.x, -half.y, half.y, near, far)
            } else {
                directx::perspective(self.real(0.2, 2.5), self.real(0.5, 3.0), near, far)
            };
            let mut camera = Camera {
                view: look_at_mat4(eye, target, up).to_cols_array_2d(),
                projection: projection.to_cols_array_2d(),
                near,
                far,
            };
            match self.next() % 8 {
                0 => camera.view[(self.next() % 3) as usize][(self.next() % 3) as usize] *= 1.01,
                1 => camera.view[(self.next() % 3) as usize][3] = 1e-3,
                _ => {},
            }
            camera
        }
    }

    /// The glam form `is_valid` had before S5a.
    fn glam_is_valid(camera: &Camera) -> bool {
        let view = Mat4::from_cols_array_2d(&camera.view);
        let projection = Mat4::from_cols_array_2d(&camera.projection);
        let basis = [
            view.x_axis.truncate(),
            view.y_axis.truncate(),
            view.z_axis.truncate(),
        ];
        let orthonormal = basis.iter().all(|a| (a.length() - 1.0).abs() < 1e-4)
            && basis[0].dot(basis[1]).abs() < 1e-4
            && basis[1].dot(basis[2]).abs() < 1e-4
            && basis[0].dot(basis[2]).abs() < 1e-4;
        view.is_finite()
            && projection.is_finite()
            && orthonormal
            && view.row(3).abs_diff_eq(Vec4::W, 1e-6)
            && camera.near.is_finite()
            && camera.far.is_finite()
            && camera.near < camera.far
    }

    #[test]
    fn the_plain_arithmetic_agrees_with_glam() {
        let mut draws = Draws(0xca_3e7a);
        let (mut valid, mut refused) = (0, 0);
        for _ in 0..2048 {
            let camera = draws.camera();
            let plain = camera.clip_from_world();
            let glam = (Mat4::from_cols_array_2d(&camera.projection)
                * Mat4::from_cols_array_2d(&camera.view))
            .to_cols_array_2d();
            for (a, b) in plain.iter().flatten().zip(glam.iter().flatten()) {
                assert!(
                    a == b || (a - b).abs() <= 1e-6 * b.abs(),
                    "{a} against glam's {b}"
                );
            }
            let answer = camera.is_valid();
            assert_eq!(answer, glam_is_valid(&camera), "{camera:?}");
            if answer { valid += 1 } else { refused += 1 }
        }
        assert!(
            valid > 1000 && refused > 200,
            "both answers drawn: {valid} {refused}"
        );
    }
}
