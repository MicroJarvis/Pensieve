// Observe TrainerSession::check_config; do not copy its schedule parser.
#include "app/TrainerCore.h"
#include "config/TrainConfigJson.h"
#include <cstdio>
#include <functional>
#include <limits>
#include <string>
#include <vector>

int main() {
    std::printf("{\"schema\":\"spirula.reference-session-resolution.v1\",\"cases\":[");
    bool first = true;
    auto probe = [&](const std::string& id, const std::string& overrides,
                     const char* rust_field, const std::function<void(TrainConfig&)>& change) {
        spirula::TrainerSession session;
        session.log_fn = [](const std::string&) {};
        change(session.cfg);
        std::string message;
        try { session.check_config(); }
        catch (const std::exception& e) { message = e.what(); }
        std::printf("%s{\"id\":%s,\"overrides_json\":%s,\"rust_field\":%s,\"accepted\":%s,\"reference_message\":%s}",
            first ? "" : ",", json_quote(id).c_str(), json_quote(overrides).c_str(),
            json_quote(rust_field).c_str(), message.empty() ? "true" : "false", json_quote(message).c_str());
        first = false;
    };
    for (bool enabled : {false, true}) {
        const std::string prefix = enabled ? "on-" : "off-";
        const std::string base = "{\"progressive_resolution\":" + std::string(enabled ? "true" : "false");
        for (int start : {-2, 0, 1, 2, 3, 4, 64, 128, 1073741824}) {
            const bool invalid = start < 2 || (start & (start - 1));
            probe(prefix + "start-" + std::to_string(start), base + ",\"progressive_resolution_start\":" + std::to_string(start) + "}",
                enabled && invalid ? "progressive_resolution_start" : "", [=](TrainConfig& c) { c.progressive_resolution = enabled; c.progressive_resolution_start = start; });
        }
        const std::vector<std::pair<std::string,float>> fractions = {
            {"-1", -1.f}, {"0", 0.f}, {"1e-40", 1e-40f}, {"0.3", .3f}, {"1", 1.f}, {"1.001", 1.001f},
            {"Infinity", std::numeric_limits<float>::infinity()}, {"NaN", std::numeric_limits<float>::quiet_NaN()}};
        for (const auto& [text, value] : fractions) {
            const bool invalid = !(value > 0.f) || value > 1.f;
            probe(prefix + "full-" + text, base + ",\"progressive_resolution_full_at\":" + text + "}",
                enabled && invalid ? "progressive_resolution_full_at" : "", [=](TrainConfig& c) { c.progressive_resolution = enabled; c.progressive_resolution_full_at = value; });
        }
        const std::vector<std::pair<std::string,bool>> schedules = {
            {"", true}, {"0:4, 30:2 90:1", true}, {"90:1, 0:4, 30:2", true}, {"30:2", true},
            {"0:4,30:4", true}, {"+0:+4 +30:+2", true}, {"-0:2", true}, {"0:64 9223372036854775807:1", true},
            {"  ,\t", false}, {"\n\r\v\f", false}, {"0:2,0:1", false}, {"0:2,0:2", false},
            {"0:2,10:4", false}, {"x", false}, {"-1:2", false}, {"0:0", false}, {"0:65", false},
            {"0:2.0", false}, {"0:2:1", false}, {"0:", false}, {":2", false}, {"0: 2", false},
            {"9223372036854775808:1", false}, {"0:9223372036854775808", false}, {"0:0x2", false},
            {"0:2x", false}, {"1e2:1", false}};
        for (size_t index = 0; index < schedules.size(); ++index) {
            const auto& [text, valid] = schedules[index];
            probe(prefix + "schedule-" + std::to_string(index), base + ",\"progressive_resolution_schedule\":" + json_quote(text) + "}",
                enabled && !valid ? "progressive_resolution_schedule" : "", [=](TrainConfig& c) { c.progressive_resolution = enabled; c.progressive_resolution_schedule = text; });
        }
    }
    probe("manual-bypasses-automatic", "{\"progressive_resolution\":true,\"progressive_resolution_start\":3,\"progressive_resolution_full_at\":0,\"progressive_resolution_schedule\":\"0:2\"}", "", [](TrainConfig& c) {
        c.progressive_resolution = true; c.progressive_resolution_start = 3; c.progressive_resolution_full_at = 0; c.progressive_resolution_schedule = "0:2";
    });
    probe("start-before-fraction", "{\"progressive_resolution\":true,\"progressive_resolution_start\":3,\"progressive_resolution_full_at\":0}", "progressive_resolution_start", [](TrainConfig& c) {
        c.progressive_resolution = true; c.progressive_resolution_start = 3; c.progressive_resolution_full_at = 0;
    });
    probe("common-before-schedule", "{\"use_bvh\":true,\"progressive_resolution\":true,\"progressive_resolution_schedule\":\"bad\"}", "use_bvh", [](TrainConfig& c) {
        c.use_bvh = true; c.progressive_resolution = true; c.progressive_resolution_schedule = "bad";
    });
    std::puts("]}");
}
