// Offline configuration oracle. All preset/macro behavior comes from the pin.
#include <cmath>
#include <cstdio>
#include <set>
#include "config/TrainConfigJson.h"

int main(int argc, char** argv) {
    if (argc == 2 && std::string(argv[1]) == "--qualities") {
        std::printf("{\"schema\":\"spirula.quality-config-golden.v1\","
                    "\"reference_commit\":\"9a24f09927944a795e7ba1bd8243a625bf419479\",\"cases\":[");
        bool first = true;
        for (const char* quality : {"default", "low", "medium", "high", "ultra"}) {
            TrainConfig c;
            if (!train_apply_preset(c, "3dgs")) return 2;
            std::set<std::string> seen;
            if (std::string(quality) != "default") {
                c.quality = quality;
                seen.insert("quality");
            }
            train_resolve_macros(c, seen);
            std::string effective = "{";
            for (const auto& [name, value] : train_config_json_pairs(c)) {
                if (effective.size() > 1) effective += ',';
                effective += json_quote(name) + ':' + value;
            }
            effective += '}';
            std::printf("%s{\"quality\":%s,\"effective_json\":%s}",
                        first ? "" : ",", json_quote(quality).c_str(),
                        json_quote(effective).c_str());
            first = false;
        }
        std::puts("]}");
        return 0;
    }
    if (argc != 1) return 2;
    std::printf("{\"schema\":\"spirula.strategy-config-golden.v1\","
                "\"reference_commit\":\"9a24f09927944a795e7ba1bd8243a625bf419479\",\"cases\":[");
    const char* presets[] = {"3dgs", "360-camera", "in-the-wild", "centered-object",
                             "hdr", "synthetic", "meshing", "academic-baseline"};
    bool first = true;
    for (const char* preset : presets) {
        for (bool overrides : {false, true}) {
            TrainConfig c;
            if (!train_apply_preset(c, preset)) return 2;
            std::set<std::string> seen;
            const std::string input = overrides
                ? "{\"quality\":\"low\",\"cap_max\":1234,\"background_mode\":\"random\","
                  "\"apply_loss_for_mask\":false,\"depth_distortion_reg\":0.125}"
                : "{}";
            if (overrides) {
                c.quality = "low";
                c.cap_max = 1234;
                c.background_mode = "random";
                c.apply_loss_for_mask = false;
                c.depth_distortion_reg = 0.125f;
                seen = {"quality", "cap_max", "background_mode", "apply_loss_for_mask",
                        "depth_distortion_reg"};
            }
            train_resolve_macros(c, seen);
            std::string effective = "{";
            for (const auto& [name, value] : train_config_json_pairs(c)) {
                if (effective.size() > 1) effective += ',';
                effective += json_quote(name) + ':' + value;
            }
            effective += '}';
            std::printf("%s{\"preset\":%s,\"input_json\":%s,\"effective_json\":%s}",
                        first ? "" : ",", json_quote(preset).c_str(),
                        json_quote(input).c_str(), json_quote(effective).c_str());
            first = false;
        }
    }
    std::puts("]}");
}
