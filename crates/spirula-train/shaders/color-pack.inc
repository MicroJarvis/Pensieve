// The group owns every color plane and packed word of one 256-row block.
@group(0) @binding(3) var<storage, read_write> packed_color: array<u32>;
@group(0) @binding(4) var<storage, read> color_input: array<u32>;
fn codec_count() -> u32 { return word(0u); }
fn codec_capacity() -> u32 { return word(1u); }
fn codec_cells() -> u32 { return word(2u)-14u; }
fn codec_read(row:u32, plane:u32, field:u32) -> u32 {
    return output[model_word(row,plane*dim+field,dim)];
}
fn codec_write(at:u32, value:u32) { packed_color[at] = value; }
@compute @workgroup_size(64)
fn native_color_pack(@builtin(workgroup_id) group:vec3<u32>, @builtin(local_invocation_index) lane:u32) {
    dim = word(2u);
    let start = group.x * BLOCK;
    for (var row=start+lane; row<min(start+BLOCK,codec_count()); row+=LANES) {
        var valid = true;
        for (var j=11u; j<dim; j++) {
            let index = row*(dim-5u) + select(j-5u,j-8u,j<14u);
            let ok = update_color_value(row,j,bitcast<f32>(color_input[index]));
            valid = valid && ok;
        }
        output[window_publication_row(row)] = select(1u,0u,valid);
    }
    storageBarrier();
    pack_family(group.x,0u,lane);
    workgroupBarrier();
    pack_family(group.x,1u,lane);
    workgroupBarrier();
    pack_family(group.x,6u,lane);
}
