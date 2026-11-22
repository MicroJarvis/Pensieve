
override TILE_SUBGROUP_MODE: u32 = 1u;
const BALLOT_COMPACTION: u32 = 1u;
const SHUFFLE_SWEEP: u32 = 2u;

fn compact_tile_candidates(lane: u32, batch: u32, count: u32, keep: u32, use_subgroup: bool) {
    if use_subgroup && (TILE_SUBGROUP_MODE & BALLOT_COMPACTION) != 0u {
        let ballot = subgroupBallot(keep != 0u).x;
        let preceding = (1u << lane) - 1u;
        if keep != 0u {
            survivors[count + countOneBits(ballot & preceding)] = keep - 1u;
        }
        if lane == 0u { selected_count = count + countOneBits(ballot); }
    } else {
        compact_tile_portable(lane, batch, count, keep);
    }
}

fn sweep_tile_candidates(lane: u32, batch: u32, origin: vec2<u32>, candidate: TileCandidate,
    cutoff: f32, grad: ptr<function, TileGradient>, state_offset: u32, use_subgroup: bool) -> u32 {
    if !use_subgroup || (TILE_SUBGROUP_MODE & SHUFFLE_SWEEP) == 0u {
        sweep_tile_portable(lane, batch, origin, candidate, cutoff, grad);
        return state_offset;
    }
    var state: vec2<f32>;
    let predecessor = max(lane, 1u) - 1u;
    let next_offset = 64u - state_offset;
    for (var diagonal = 0u; diagonal < batch + 63u; diagonal++) {
        state = subgroupShuffle(state, predecessor);
        if lane == 0u && diagonal < 64u { state = tile_pixel[state_offset + diagonal]; }
        if lane < batch && diagonal >= lane && diagonal - lane < 64u {
            let index = diagonal - lane;
            tile_step(index, origin, candidate, cutoff, grad, &state, true);
            if lane + 1u == batch { tile_pixel[next_offset + index] = state; }
        }
    }
    return next_offset;
}

@compute @workgroup_size(32)
fn raster_vjp_tile(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) local_lane: u32,
    @builtin(subgroup_invocation_id) subgroup_lane: u32,
    @builtin(num_subgroups) subgroup_count: u32,
    @builtin(subgroup_size) subgroup_width: u32,
) {
    let use_subgroup = subgroup_count == 1u && subgroup_width == 32u;
    let lane = select(local_lane, subgroup_lane, use_subgroup);
    raster_vjp_tile_impl(group, lane, use_subgroup);
}
