#!/bin/bash
# Sourced from build-host.sh in an isolated archive. Replace only the two
# host translation units; the candidate source, shaders and libraries are read-only.
export R7_BUILD="$out" R7_REPO="$repo"
R7_GATE_SHA=$(shasum -a 256 tools/ae0102/first-step.sh | cut -d' ' -f1)
export R7_GATE_SHA
{
    printf '#define R7_BUILD "%s"\n#define R7_REPO "%s"\n#define R7_GATE_SHA "%s"\n' "$out" "$repo" "$R7_GATE_SHA"
    grep '^static const float kFpboBeta[12] =' "$cpp/src/backend/vulkan/shaders/fpbo.slang"
} > "$out/r7-build.h"
awk '
    /^void engine_fused_proj_bwd_optim_step/ {print "extern void r7_before_update(int, const OptimConfig&);"; fused=1}
    {print}
    fused && /cfg.use_per_splat_bias_correction\);/ {print "    r7_before_update(step, cfg);"; fused=0; ++n}
    END {if(n!=1) exit 1}
' "$cpp/src/engine/EngineOptim.cpp" > "$out/observed-optim.cpp"
awk '
    BEGIN {print "extern void r7_render();\nextern void r7_ssim(const float*);\nextern void r7_loss(const float*, const float*, int, float, int, bool);"}
    /const auto& s = std::get<2>\(render_rgb\);/ {print "    r7_render();"; ++r}
    /readout.issue\(ssim_buf\)/ {print "    r7_ssim(ssim_buf);"; ++s}
    /losses_readout.issue\(total_losses_ptr\)/ {
        print "    r7_loss(total_losses_ptr + (int)LossIndex::RgbLoss, loss_weights_0.data(), loss_weights_0.size(), w_ssim, num_loss_scales, has_mask);"; ++l
    }
    {print}
    END {if(s!=1 || l!=1 || r!=1) exit 1}
' "$cpp/src/backend/vulkan/kernels/PerPixelLoss.cpp" > "$out/observed-loss.cpp"
for unit in optim loss; do
    /usr/bin/c++ "${flags[@]}" -c "$out/observed-$unit.cpp" -o "$out/observed-$unit.o"
done
