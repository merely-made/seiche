struct LightPoint {
    position_radius: vec4<f32>,
    color_shadows: vec4<f32>,
}

struct LightBlock {
    header: vec4<f32>,
    sun_direction: vec4<f32>,
    sun_color: vec4<f32>,
    ambient: vec4<f32>,
    points: array<LightPoint, LIGHT_POINTS>,
}

fn light_sun(block: LightBlock, normal: vec3<f32>) -> vec3<f32> {
    if block.header.y == 0.0 {
        return vec3<f32>(0.0);
    }
    return block.sun_color.rgb * max(dot(normal, -block.sun_direction.xyz), 0.0);
}

fn light_ambient(block: LightBlock) -> vec3<f32> {
    return block.ambient.rgb;
}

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
