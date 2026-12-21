@group(0) @binding(0) var brick_pointers: texture_3d<u32>;
@group(0) @binding(1) var brick_atlas: texture_3d<u32>;

fn brick_material_at(space: BrickTraceSpace, voxel: vec3<i32>) -> u32 {
    let local = voxel - vec3<i32>(space.world_min.xyz);
    if (any(local < vec3<i32>(0))) {
        return 0u;
    }
    let cell = local / 8;
    let limits = vec3<i32>(space.pointer_extent.xyz);
    if (any(cell < vec3<i32>(0)) || any(cell >= limits)) {
        return 0u;
    }
    let slot = textureLoad(brick_pointers, cell + vec3<i32>(space.pointer_base.xyz), 0).x;
    if (slot == 0u) {
        return 0u;
    }
    let index = slot - 1u;
    let sx = space.atlas_slots.x;
    let sz = space.atlas_slots.z;
    let slot_x = index % sx;
    let slot_z = (index / sx) % sz;
    let slot_y = index / (sx * sz);
    let within = local - cell * 8;
    let atlas_at = vec3<i32>(
        i32(slot_x * 8u) + within.x,
        i32(slot_y * 8u) + within.y,
        i32(slot_z * 8u) + within.z,
    );
    return textureLoad(brick_atlas, atlas_at, 0).x;
}
