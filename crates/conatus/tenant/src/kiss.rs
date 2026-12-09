// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! The kiss3d wrapper's halves of the plain types: the caller's camera in
//! kiss3d's shape, and the light block as kiss3d's lights. Behind the
//! `kiss3d` feature with the wrapper (Seiche's hunk seams plan, S5a).

use kiss3d::camera::Camera3d;
use kiss3d::color::Color;
use kiss3d::event::WindowEvent;
use kiss3d::glamx::{Mat4, Pose3, Vec3};
use kiss3d::light::Light;
use kiss3d::scene::SceneNode3d;
use kiss3d::window::Canvas;

use crate::camera::Camera;
use crate::light::LightBlock;

/// [`Camera`] in kiss3d's shape.
pub(crate) struct FixedCamera {
    view: Pose3,
    projection: Mat4,
    clip_from_world: Mat4,
    world_from_clip: Mat4,
    eye: Vec3,
    planes: (f32, f32),
}

impl FixedCamera {
    pub(crate) fn new(camera: &Camera) -> Self {
        let view = Mat4::from_cols_array_2d(&camera.view);
        let projection = Mat4::from_cols_array_2d(&camera.projection);
        let clip_from_world = projection * view;
        Self {
            view: Pose3::from_mat4(view),
            projection,
            clip_from_world,
            world_from_clip: clip_from_world.inverse(),
            eye: view.inverse().w_axis.truncate(),
            planes: (camera.near, camera.far),
        }
    }
}

impl Camera3d for FixedCamera {
    fn handle_event(&mut self, _: &Canvas, _: &WindowEvent) {}

    fn eye(&self) -> Vec3 {
        self.eye
    }

    fn view_transform(&self) -> Pose3 {
        self.view
    }

    fn transformation(&self) -> Mat4 {
        self.clip_from_world
    }

    fn inverse_transformation(&self) -> Mat4 {
        self.world_from_clip
    }

    fn clip_planes(&self) -> (f32, f32) {
        self.planes
    }

    fn update(&mut self, _: &Canvas) {}

    fn view_transform_pair(&self, _pass: usize) -> (Pose3, Mat4) {
        (self.view, self.projection)
    }
}

fn color(rgb: [f32; 3]) -> Color {
    Color::new(rgb[0], rgb[1], rgb[2], 1.0)
}

/// Rebuilds `group`'s children as the block's lights.
pub(crate) fn place(block: &LightBlock, group: &mut SceneNode3d) {
    let children = group.data().children().to_vec();
    for mut child in children {
        child.remove();
    }
    if let Some(sun) = block.sun {
        let light = Light::directional(Vec3::from(sun.direction).normalize())
            .with_color(color(sun.color))
            .with_intensity(sun.intensity)
            .with_casts_shadows(sun.casts_shadows);
        group.add_light(light);
    }
    for point in &block.points {
        let light = Light::point(point.radius)
            .with_color(color(point.color))
            .with_intensity(point.intensity)
            .with_casts_shadows(point.casts_shadows);
        group
            .add_light(light)
            .set_pose(Pose3::from_translation(Vec3::from(point.position)));
    }
}

/// The ambient term as kiss3d takes it.
pub(crate) fn ambient(block: &LightBlock) -> (f32, Color) {
    (block.ambient.intensity, color(block.ambient.color))
}

#[cfg(test)]
mod tests {
    use super::*;
    use kiss3d::glamx::glam::camera::rh::{proj::directx, view::look_at_mat4};

    #[test]
    fn fixed_camera_agrees_with_the_caller() {
        let view = look_at_mat4(Vec3::new(4.0, 5.0, 6.0), Vec3::ZERO, Vec3::Y);
        let projection = directx::orthographic(-8.0, 8.0, -4.5, 4.5, 0.1, 100.0);
        let camera = Camera {
            view: view.to_cols_array_2d(),
            projection: projection.to_cols_array_2d(),
            near: 0.1,
            far: 100.0,
        };
        assert!(camera.is_valid());
        let fixed = FixedCamera::new(&camera);
        let clip = Mat4::from_cols_array_2d(&camera.clip_from_world());
        assert!(fixed.transformation().abs_diff_eq(clip, 1e-5));
        assert!(fixed.eye().abs_diff_eq(Vec3::new(4.0, 5.0, 6.0), 1e-4));
        assert!(
            fixed
                .view
                .to_mat4()
                .abs_diff_eq(Mat4::from_cols_array_2d(&camera.view), 1e-5)
        );
    }
}
