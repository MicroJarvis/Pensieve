// Offline observer: unmodified archived TrainerCore.cpp build_step_config /
// scheduled_lr. No algorithm reimplementation in this adapter.
#include <app/TrainerCore.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <optional>
#include <string>
#include <vector>

static void bits(float v) {
  uint32_t u;
  static_assert(sizeof(u) == sizeof(v), "f32");
  std::memcpy(&u, &v, 4);
  std::printf("%u", u);
}
static void emit_optim(const OptimConfig& o) {
  std::printf("\"lr_means\":");
  bits(o.lr_means);
  std::printf(",\"lr_quats\":");
  bits(o.lr_quats);
  std::printf(",\"lr_scales\":");
  bits(o.lr_scales);
  std::printf(",\"lr_opacities\":");
  bits(o.lr_opacities);
  std::printf(",\"lr_dc\":");
  bits(o.lr_features_dc);
  std::printf(",\"lr_sh\":");
  bits(o.lr_features_sh);
  std::printf(",\"lr_sb\":");
  bits(o.lr_features_sb);
  std::printf(",\"eps_tr\":");
  bits(o.eps_tr);
  std::printf(",\"max_gauss_ratio\":");
  bits(o.max_gauss_ratio);
  std::printf(",\"scale_reg\":");
  bits(o.scale_regularization_weight);
  std::printf(",\"mcmc_opacity_reg\":");
  bits(o.mcmc_opacity_reg_weight);
  std::printf(",\"mcmc_scale_reg\":");
  bits(o.mcmc_scale_reg_weight);
  std::printf(",\"erank_reg\":");
  bits(o.erank_reg_weight);
  std::printf(",\"erank_s3\":");
  bits(o.erank_reg_weight_s3);
  std::printf(",\"quat_norm_reg\":");
  bits(o.quat_norm_reg_weight);
  std::printf(",\"dc_reg\":");
  bits(o.dc_reg_weight);
  std::printf(",\"sh_reg\":");
  bits(o.sh_reg_weight);
  std::printf(",\"max_screen_size\":");
  bits(o.max_screen_size);
  std::printf(",\"screen_penalty\":");
  bits(o.max_screen_size_penalty);
  std::printf(",\"scale_agnostic\":%s", o.use_scale_agnostic_mean ? "true" : "false");
  std::printf(",\"color_trust\":%s", o.use_color_trust_region ? "true" : "false");
  std::printf(",\"linear\":%s", o.color_is_linear ? "true" : "false");
  std::printf(",\"per_splat_steps\":%s",
              o.use_per_splat_bias_correction ? "true" : "false");
  std::printf(",\"reg_rendered_only\":%s", o.reg_rendered_only ? "true" : "false");
  std::printf(",\"quantization_level\":%d", o.quantization_level);
  std::printf(",\"use_fused_proj_bwd_optim\":%s",
              o.use_fused_proj_bwd_optim ? "true" : "false");
  std::printf(",\"split_batch\":%s", o.split_batch ? "true" : "false");
}

using spirula::RunState;

struct Case {
  const char* name;
  TrainConfig cfg;
  RunState st;
  int step;
  bool probe_scheduled = false;
  float slr_lr = 0.f;
  std::optional<float> slr_final;
  std::optional<int> slr_warmup;
  int slr_horizon = 1;
};

static std::vector<Case> make_cases() {
  std::vector<Case> out;
  auto push = [&](Case c) { out.push_back(std::move(c)); };

  push(Case{"default_step0", TrainConfig{}, RunState{}, 0});
  push(Case{"default_step1", TrainConfig{}, RunState{}, 1});
  push(Case{"default_step1000", TrainConfig{}, RunState{}, 1000});
  {
    Case c{"max_steps_ne_iters", TrainConfig{}, RunState{}, 100};
    c.cfg.max_steps = 500;
    c.cfg.num_iterations = 30000;
    push(std::move(c));
  }
  {
    Case c{"beyond_lr_horizon", TrainConfig{}, RunState{}, 800};
    c.cfg.max_steps = 500;
    c.cfg.num_iterations = 1000;
    push(std::move(c));
  }
  {
    Case c{"means_final_zero", TrainConfig{}, RunState{}, 100};
    c.cfg.means_lr_final = 0.f;
    push(std::move(c));
  }
  {
    Case c{"means_final_none", TrainConfig{}, RunState{}, 100};
    c.cfg.means_lr_final = std::nullopt;
    push(std::move(c));
  }
  {
    Case c{"sam_off_alpha2", TrainConfig{}, RunState{}, 0};
    c.cfg.use_scale_agnostic_mean = false;
    c.st.train_frame_scale = 2.f;
    push(std::move(c));
  }
  {
    Case c{"linear_trust", TrainConfig{}, RunState{}, 0};
    c.st.splat_linear = true;
    push(std::move(c));
  }
  {
    Case c{"reg_power_neg", TrainConfig{}, RunState{}, 15000};
    c.cfg.opacity_reg_decay_power = -2.f;
    c.cfg.scale_reg_decay_power = -1.f;
    push(std::move(c));
  }
  {
    Case c{"reg_power_zero", TrainConfig{}, RunState{}, 15000};
    c.cfg.opacity_reg_decay_power = 0.f;
    c.cfg.scale_reg_decay_power = 0.f;
    push(std::move(c));
  }
  {
    Case c{"reg_power_pos", TrainConfig{}, RunState{}, 7500};
    c.cfg.opacity_reg_decay_power = 2.f;
    c.cfg.scale_reg_decay_power = 1.5f;
    push(std::move(c));
  }
  {
    Case c{"scales_final_none", TrainConfig{}, RunState{}, 500};
    c.cfg.scales_lr_final = std::nullopt;
    push(std::move(c));
  }
  {
    Case c{"fp32_scalar_effective", TrainConfig{}, RunState{}, 10};
    c.cfg.quantization_level = 0;
    c.cfg.use_fused_proj_bwd_optim = false;
    c.cfg.use_per_splat_bias_correction = false;
    c.cfg.split_batch = false;
    push(std::move(c));
  }
  {
    Case c{"eps_past_horizon", TrainConfig{}, RunState{}, 2000};
    c.cfg.max_steps = 100;
    c.cfg.num_iterations = 5000;
    push(std::move(c));
  }
  {
    Case c{"sam_on_alpha3", TrainConfig{}, RunState{}, 50};
    c.cfg.use_scale_agnostic_mean = true;
    c.st.train_frame_scale = 3.f;
    push(std::move(c));
  }
  {
    Case c{"slr_warmup_boundary", TrainConfig{}, RunState{}, 5};
    c.probe_scheduled = true;
    c.slr_lr = 0.1f;
    c.slr_final = 0.01f;
    c.slr_warmup = 10;
    c.slr_horizon = 100;
    push(std::move(c));
  }
  {
    Case c{"slr_warmup_done", TrainConfig{}, RunState{}, 50};
    c.probe_scheduled = true;
    c.slr_lr = 0.1f;
    c.slr_final = 0.01f;
    c.slr_warmup = 10;
    c.slr_horizon = 100;
    push(std::move(c));
  }
  {
    Case c{"slr_linear_only", TrainConfig{}, RunState{}, 10};
    c.probe_scheduled = true;
    c.slr_lr = 0.2f;
    c.slr_final = std::nullopt;
    c.slr_warmup = 20;
    c.slr_horizon = 100;
    push(std::move(c));
  }
  {
    Case c{"slr_exp_only", TrainConfig{}, RunState{}, 25};
    c.probe_scheduled = true;
    c.slr_lr = 0.2f;
    c.slr_final = 0.002f;
    c.slr_warmup = std::nullopt;
    c.slr_horizon = 100;
    push(std::move(c));
  }
  {
    Case c{"sh_warmup_every_100_step250", TrainConfig{}, RunState{}, 250};
    c.cfg.sh_degree_warmup_every = 100;
    push(std::move(c));
  }
  for (int step : {0, 10, 100, 101}) {
    Case c{"slr_exact_boundaries", TrainConfig{}, RunState{}, step};
    c.probe_scheduled = true;
    c.slr_lr = 0.1f;
    c.slr_final = 0.01f;
    c.slr_warmup = 10;
    c.slr_horizon = 100;
    push(std::move(c));
  }
  {
    Case c{"zero_initial_lr", TrainConfig{}, RunState{}, 7};
    c.cfg.means_lr = 0.f;
    push(std::move(c));
  }
  {
    Case c{"effective_overrides", TrainConfig{}, RunState{}, 7};
    c.cfg.means_lr = 0.003f;
    c.cfg.scales_lr = 0.006f; c.cfg.scales_lr_final = 0.0001f;
    c.cfg.quats_lr = 0.001f; c.cfg.opacities_lr = 0.007f;
    c.cfg.features_dc_lr = 0.004f; c.cfg.features_sh_lr = 0.002f;
    c.cfg.features_sb_lr = 0.009f; c.cfg.opacity_reg = 0.013f;
    c.cfg.scale_reg = 0.017f; c.cfg.erank_reg = 0.021f;
    c.cfg.erank_reg_s3 = 0.023f; c.cfg.quat_norm_reg = 0.027f;
    c.cfg.dc_reg = 0.029f; c.cfg.sh_reg = 0.031f;
    c.cfg.max_gauss_ratio = 6.f; c.cfg.scale_regularization_weight = 0.033f;
    c.cfg.max_screen_size = 0.2f; c.cfg.max_screen_size_penalty = 0.035f;
    c.cfg.reg_rendered_only = false;
    c.st.train_frame_scale = 2.5f; c.st.splat_linear = true;
    push(std::move(c));
  }
  return out;
}

int main() {
  auto cases = make_cases();
  std::printf("{\"schema\":\"spirula.native_step_schedule.v1\",\"cases\":[");
  for (size_t i = 0; i < cases.size(); i++) {
    auto& c = cases[i];
    std::printf("%s{\"name\":\"%s\",\"step\":%d,\"train_frame_scale\":", i ? "," : "",
                c.name, c.step);
    bits(c.st.train_frame_scale);
    std::printf(",\"splat_linear\":%s", c.st.splat_linear ? "true" : "false");
    std::printf(",\"num_iterations\":%d", c.cfg.num_iterations);
    std::printf(",\"max_steps\":");
    if (c.cfg.max_steps)
      std::printf("%d", *c.cfg.max_steps);
    else
      std::printf("null");
    std::printf(",\"means_lr\":");
    bits(c.cfg.means_lr);
    std::printf(",\"means_lr_final\":");
    if (c.cfg.means_lr_final)
      bits(*c.cfg.means_lr_final);
    else
      std::printf("null");
    std::printf(",\"use_scale_agnostic_mean\":%s",
                c.cfg.use_scale_agnostic_mean ? "true" : "false");
    std::printf(",\"sh_degree_warmup_every\":%d", c.cfg.sh_degree_warmup_every);
    std::printf(",\"opacity_reg_decay_power\":");
    bits(c.cfg.opacity_reg_decay_power);
    std::printf(",\"scale_reg_decay_power\":");
    bits(c.cfg.scale_reg_decay_power);
    std::printf(",\"input_optimizer\":{");
#define INPUT_FLOAT(field) std::printf("\"" #field "\":"); bits(c.cfg.field); std::printf(",");
    INPUT_FLOAT(scales_lr) INPUT_FLOAT(quats_lr) INPUT_FLOAT(opacities_lr)
    INPUT_FLOAT(features_dc_lr) INPUT_FLOAT(features_sh_lr) INPUT_FLOAT(features_sb_lr)
    INPUT_FLOAT(opacity_reg) INPUT_FLOAT(scale_reg) INPUT_FLOAT(erank_reg)
    INPUT_FLOAT(erank_reg_s3) INPUT_FLOAT(quat_norm_reg) INPUT_FLOAT(dc_reg)
    INPUT_FLOAT(sh_reg) INPUT_FLOAT(max_gauss_ratio)
    INPUT_FLOAT(scale_regularization_weight) INPUT_FLOAT(max_screen_size)
    INPUT_FLOAT(max_screen_size_penalty)
#undef INPUT_FLOAT
    std::printf("\"scales_lr_final\":");
    if(c.cfg.scales_lr_final) bits(*c.cfg.scales_lr_final); else std::printf("null");
    std::printf(",\"reg_rendered_only\":%s}", c.cfg.reg_rendered_only ? "true" : "false");
    if (c.probe_scheduled) {
      float v = spirula::scheduled_lr(c.step, c.slr_horizon, c.slr_lr, c.slr_final,
                                        c.slr_warmup);
      std::printf(",\"kind\":\"scheduled_lr\",\"scheduled_lr\":");
      bits(v);
      std::printf(",\"slr_horizon\":%d,\"slr_lr\":", c.slr_horizon);
      bits(c.slr_lr);
      std::printf(",\"slr_final\":");
      if (c.slr_final)
        bits(*c.slr_final);
      else
        std::printf("null");
      std::printf(",\"slr_warmup\":");
      if (c.slr_warmup)
        std::printf("%d", *c.slr_warmup);
      else
        std::printf("null");
    } else {
      auto sc = spirula::build_step_config(c.cfg, c.st, c.step);
      int lr_h = c.cfg.max_steps.value_or(c.cfg.num_iterations);
      int active_sh = c.step / std::max(c.cfg.sh_degree_warmup_every, 1);
      std::printf(
          ",\"kind\":\"build_step_config\",\"lr_horizon\":%d,\"active_sh_"
          "uncapped\":%d,\"optim\":{",
          lr_h, active_sh);
      emit_optim(sc.optim);
      std::printf("}");
    }
    std::printf("}");
  }
  std::printf("]}\n");
  return 0;
}
