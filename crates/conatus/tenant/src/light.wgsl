// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

// The stack's light block in `tenant::LightBlock::packed`'s layout, and the
// shading every pass shares. Each function gives light before albedo.
// The caller prepends `const LIGHT_POINTS: u32 = N;`.

struct LightPoint {
    // xyz position, w radius.
    position_radius: vec4<f32>,
    // rgb colour × intensity, w casts shadows (0 or 1).
    color_shadows: vec4<f32>,
}

struct LightBlock {
    // x point count, y has sun (0 or 1).
    header: vec4<f32>,
    // xyz unit direction the light travels, w casts shadows.
    sun_direction: vec4<f32>,
    // rgb colour × intensity.
    sun_color: vec4<f32>,
    // rgb colour × intensity.
    ambient: vec4<f32>,
    points: array<LightPoint, LIGHT_POINTS>,
}

// Sun light on a surface facing `normal` (unit), unshadowed.
fn light_sun(block: LightBlock, normal: vec3<f32>) -> vec3<f32> {
    if block.header.y == 0.0 {
        return vec3<f32>(0.0);
    }
    return block.sun_color.rgb * max(dot(normal, -block.sun_direction.xyz), 0.0);
}

fn light_ambient(block: LightBlock) -> vec3<f32> {
    return block.ambient.rgb;
}

// Point `i`'s light at `position` on a surface facing `normal` (unit),
// unshadowed: the inverse square with KHR_lights_punctual's range window,
// saturate(1 - (dist / radius)^4)^2. Zero past the count.
fn light_point(block: LightBlock, i: u32, position: vec3<f32>, normal: vec3<f32>) -> vec3<f32> {
    if i >= min(u32(block.header.x), LIGHT_POINTS) {
        return vec3<f32>(0.0);
    }
    let point = block.points[i];
    let offset = point.position_radius.xyz - position;
    let dist2 = dot(offset, offset);
    let dist = sqrt(dist2);
    let ratio = dist / point.position_radius.w;
    let ratio2 = ratio * ratio;
    let window = saturate(1.0 - ratio2 * ratio2);
    let toward = select(vec3<f32>(0.0), offset / dist, dist > 0.0);
    let facing = max(dot(normal, toward), 0.0);
    return point.color_shadows.rgb * facing * window * window / max(dist2, 1e-4);
}
