@group(0) @binding(0) var<storage,read> page_words: array<u32>;

fn brick_material_at(space: BrickTraceSpace, voxel: vec3<i32>)->u32 {
    let pos=voxel-vec3<i32>(space.world_min.xyz);
    if(any(pos<vec3<i32>(0))){return 0u;}
    let local=vec3<u32>(pos);
    let block=local/8u;
    let size=space.pointer_extent.xyz;
    if(any(block>=size)){return 0u;}
    let base=((block.y*size.z+block.z)*size.x+block.x)*4u;
    let len=arrayLength(&page_words);
    if(base+3u>=len || page_words[base]!=space.pointer_base.w){return 256u;}
    let kind=page_words[base+1u];
    let offset=page_words[base+2u];
    let data=page_words[base+3u];
    if(kind==1u){return 0u;}
    if(kind==2u){return data;}
    if(offset>=len){return 256u;}
    let i=((local.y%8u*8u+local.z%8u)*8u+local.x%8u);
    var entry=i;
    if(kind==3u){
        let colors=data>>8u;
        let bits=data&255u;
        if(colors>64u || bits>6u || colors<2u){return 256u;}
        let planes=offset+(colors+3u)/4u;
        if(planes+bits*16u>len){return 256u;}
        entry=0u;
        for(var bit=0u;bit<bits;bit++){
            entry|=((page_words[planes+bit*16u+i/32u]>>(i%32u))&1u)<<bit;
        }
        if(entry>=colors){return 256u;}
    }else if(kind!=4u){return 256u;}
    if(offset+entry/4u>=len){return 256u;}
    return (page_words[offset+entry/4u]>>((entry%4u)*8u))&255u;
}
