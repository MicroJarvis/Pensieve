// Observe only: every decision/message comes from the pinned production object.
#include "app/TrainerCore.h"
#include "config/TrainConfigJson.h"
#include <cstdio>
#include <functional>
#include <limits>
#include <string>

int main() {
    std::printf("{\"schema\":\"spirula.reference-config-admission.v1\",\"backend_profile\":\"SS_BACKEND_VULKAN\",\"cases\":[");
    bool first = true;
    auto probe = [&](const char* id, const char* overrides, const char* rust_field,
                     const std::function<void(TrainConfig&)>& change, const char* preset = "") {
        TrainConfig c;
        change(c);
        const std::string message = spirula::train_config_unsupported(c);
        std::printf("%s{\"id\":%s,\"overrides_json\":%s,\"rust_field\":%s,\"preset\":%s,\"accepted\":%s,\"reference_message\":%s}",
            first ? "" : ",", json_quote(id).c_str(), json_quote(overrides).c_str(),
            json_quote(rust_field).c_str(), json_quote(preset).c_str(), message.empty() ? "true" : "false", json_quote(message).c_str());
        first = false;
    };
    probe("default", "{}", "", [](TrainConfig&) {});
#define BOOL_CASE(name) \
    probe(#name "-on", "{\"" #name "\":true}", #name, [](TrainConfig& c) { c.name = true; }); \
    probe(#name "-off", "{\"" #name "\":false}", "", [](TrainConfig& c) { c.name = false; });
    BOOL_CASE(use_bvh)
    BOOL_CASE(use_camera_optimizer)
    BOOL_CASE(deblur_training_images)
#undef BOOL_CASE
    for (const char* value : {"", "sh", "all", "cpu", "gpu", " "}) {
        std::string override = "{\"optimizer_offload\":" + json_quote(value) + "}";
        std::string id = "offload-" + std::string(value);
        probe(id.c_str(), override.c_str(), *value ? "optimizer_offload" : "", [=](TrainConfig& c) { c.optimizer_offload = value; });
    }
    for (const char* value : {"cpu", "disk", "gpu"}) {
        std::string override = "{\"cache_images\":" + json_quote(value) + "}";
        std::string id = "cache-" + std::string(value);
        probe(id.c_str(), override.c_str(), std::string(value) == "gpu" ? "cache_images" : "", [=](TrainConfig& c) { c.cache_images = value; });
    }
    for (const char* value : {"points", "cameras", ""}) {
        std::string override = "{\"train_frame\":" + json_quote(value) + "}";
        std::string id = "frame-" + std::string(value);
        probe(id.c_str(), override.c_str(), std::string(value) == "points" ? "" : "train_frame", [=](TrainConfig& c) { c.train_frame = value; });
    }
    for (const char* value : {"3dgs", "mip", "3dgut", "2dgs"}) {
        std::string override = "{\"primitive\":" + json_quote(value) + "}";
        std::string id = "primitive-" + std::string(value);
        probe(id.c_str(), override.c_str(), std::string(value) == "2dgs" ? "primitive" : "", [=](TrainConfig& c) { c.primitive = value; });
    }
    for (int value : {-1, 0, 1, 2}) {
        std::string override = "{\"quantization_level\":" + std::to_string(value) + "}";
        std::string id = "quantization-" + std::to_string(value);
        probe(id.c_str(), override.c_str(), value == 0 || value == 1 ? "" : "quantization_level", [=](TrainConfig& c) { c.quantization_level = value; });
    }
    for (int value : {-1, 0, 1, 8, 9}) {
        std::string override = "{\"sb_lobes\":" + std::to_string(value) + "}";
        std::string id = "sb-" + std::to_string(value);
        probe(id.c_str(), override.c_str(), value < 0 || value > 8 ? "sb_lobes" : "", [=](TrainConfig& c) { c.sb_lobes = value; });
    }
    for (bool revised : {false, true}) {
        for (const char* criterion : {"opacity", "either", "visibility"}) {
            std::string override = "{\"use_revised_densification\":" + std::string(revised ? "true" : "false") + ",\"dead_criterion\":" + json_quote(criterion) + "}";
            std::string id = "dead-" + std::string(criterion) + (revised ? "-revised" : "-legacy");
            probe(id.c_str(), override.c_str(), !revised && std::string(criterion) != "opacity" ? "dead_criterion" : "", [=](TrainConfig& c) { c.use_revised_densification = revised; c.dead_criterion = criterion; });
        }
    }
    // Each learned-score conjunct is changed independently, with learned=false
    // controls proving that the shared guard is conditional.
    for (bool learned : {false, true}) {
        const std::string prefix = learned ? "learned-on-" : "learned-off-";
        const std::string base = "{\"densify_learned_score\":" + std::string(learned ? "true" : "false");
        auto learned_probe = [&](const char* suffix, const char* extra, bool invalid,
                                 const std::function<void(TrainConfig&)>& change) {
            const std::string id = prefix + suffix;
            const std::string override = base + extra + "}";
            probe(id.c_str(), override.c_str(), learned && invalid ? "densify_learned_score" : "", [=](TrainConfig& c) {
                c.densify_learned_score = learned;
                change(c);
            });
        };
        learned_probe("valid", "", false, [](TrainConfig&) {});
        learned_probe("no-revised", ",\"use_revised_densification\":false,\"dead_criterion\":\"opacity\"", true, [](TrainConfig& c) { c.use_revised_densification = false; c.dead_criterion = "opacity"; });
        learned_probe("no-map", ",\"densify_loss_map_mode\":\"none\"", true, [](TrainConfig& c) { c.densify_loss_map_mode = "none"; });
        learned_probe("world-gradient", ",\"densify_score_blend_world_grad\":0.5", true, [](TrainConfig& c) { c.densify_score_blend_world_grad = .5f; });
        learned_probe("score-zero", ",\"densify_score_power\":0", true, [](TrainConfig& c) { c.densify_score_power = 0.f; });
        learned_probe("score-negative", ",\"densify_score_power\":-1", true, [](TrainConfig& c) { c.densify_score_power = -1.f; });
        learned_probe("score-nan", ",\"densify_score_power\":NaN", true, [](TrainConfig& c) { c.densify_score_power = std::numeric_limits<float>::quiet_NaN(); });
        learned_probe("map-zero", ",\"densify_loss_map_power\":0", true, [](TrainConfig& c) { c.densify_loss_map_power = 0.f; });
        learned_probe("map-negative", ",\"densify_loss_map_power\":-1", true, [](TrainConfig& c) { c.densify_loss_map_power = -1.f; });
        learned_probe("map-nan", ",\"densify_loss_map_power\":NaN", true, [](TrainConfig& c) { c.densify_loss_map_power = std::numeric_limits<float>::quiet_NaN(); });
    }
    probe("precedence-bvh-camera", "{\"use_bvh\":true,\"use_camera_optimizer\":true}", "use_bvh", [](TrainConfig& c) { c.use_bvh = c.use_camera_optimizer = true; });
    probe("precedence-camera-deblur", "{\"use_camera_optimizer\":true,\"deblur_training_images\":true}", "use_camera_optimizer", [](TrainConfig& c) { c.use_camera_optimizer = c.deblur_training_images = true; });
    probe("precedence-dead-learned", "{\"dead_criterion\":\"either\",\"use_revised_densification\":false,\"densify_learned_score\":true}", "dead_criterion", [](TrainConfig& c) { c.use_revised_densification = false; c.dead_criterion = "either"; c.densify_learned_score = true; });
    probe("academic-baseline-default", "{}", "dead_criterion", [](TrainConfig& c) {
        train_apply_preset(c, "academic-baseline");
        train_resolve_macros(c, {});
    }, "academic-baseline");
    probe("academic-baseline-opacity", "{\"dead_criterion\":\"opacity\"}", "", [](TrainConfig& c) {
        train_apply_preset(c, "academic-baseline");
        train_resolve_macros(c, {});
        c.dead_criterion = "opacity";
    }, "academic-baseline");
    std::puts("]}");
}
