@group(0) @binding(0) var<storage,read> page_words: array<u32>;

fn brick_probe(space: BrickTraceSpace, voxel: vec3<i32>, skip_material: u32) -> vec2<u32> {
    let pos = voxel - vec3<i32>(space.world_min.xyz);
    if (any(pos < vec3<i32>(0))) {
        return vec2(0u, 8u);
    }
    let local = vec3<u32>(pos);
    let block = local / 8u;
    let size = space.pointer_extent.xyz;
    if (any(block >= size)) {
        return vec2(0u, 8u);
    }
    let base = ((block.y * size.z + block.z) * size.x + block.x) * 4u;
    let len = arrayLength(&page_words);
    if (base + 3u >= len || page_words[base] != space.pointer_base.w) {
        return vec2(256u, 1u);
    }
    let kind_word = page_words[base + 1u];
    let kind = kind_word & 255u;
    let oct8_mask = (kind_word >> 8u) & 255u;
    let offset = page_words[base + 2u];
    let data = page_words[base + 3u];
    if (kind == 1u) {
        return vec2(0u, 8u);
    }
    if (kind == 2u) {
        let uniform_mat = data & 255u;
        if (uniform_mat == 0u || (skip_material != 0u && uniform_mat == skip_material)) {
            return vec2(0u, 8u);
        }
        return vec2(uniform_mat, 1u);
    }
    if (offset >= len) {
        return vec2(256u, 1u);
    }
    let within = local % 8u;
    let oct8 = ((within.y / 4u) * 2u + (within.z / 4u)) * 2u + (within.x / 4u);
    if (oct8_mask != 0u && ((oct8_mask >> oct8) & 1u) == 0u) {
        return vec2(0u, 4u);
    }
    let i = (within.y * 8u + within.z) * 8u + within.x;
    var palette_base = offset;
    var entry = i;
    if (kind == 3u) {
        let has_mask64 = (data & 65536u) != 0u;
        if (has_mask64) {
            if (offset + 2u > len) {
                return vec2(256u, 1u);
            }
            let oct64 = ((within.y / 2u) * 4u + (within.z / 2u)) * 4u + (within.x / 2u);
            let mask_word = page_words[offset + oct64 / 32u];
            if (((mask_word >> (oct64 % 32u)) & 1u) == 0u) {
                return vec2(0u, 2u);
            }
            palette_base = offset + 2u;
        }
        let colors = (data >> 8u) & 255u;
        let bits = data & 255u;
        if (colors > 64u || bits > 6u || colors < 2u) {
            return vec2(256u, 1u);
        }
        let planes = palette_base + (colors + 3u) / 4u;
        if (planes + bits * 16u > len) {
            return vec2(256u, 1u);
        }
        entry = 0u;
        for (var bit = 0u; bit < bits; bit = bit + 1u) {
            entry |= ((page_words[planes + bit * 16u + i / 32u] >> (i % 32u)) & 1u) << bit;
        }
        if (entry >= colors) {
            return vec2(256u, 1u);
        }
    } else if (kind != 4u) {
        return vec2(256u, 1u);
    }
    if (palette_base + entry / 4u >= len) {
        return vec2(256u, 1u);
    }
    let mat = (page_words[palette_base + entry / 4u] >> ((entry % 4u) * 8u)) & 255u;
    if (skip_material != 0u && mat == skip_material) {
        return vec2(0u, 1u);
    }
    return vec2(mat, 1u);
}

fn brick_material_at(space: BrickTraceSpace, voxel: vec3<i32>) -> u32 {
    return brick_probe(space, voxel, 0u).x;
}
