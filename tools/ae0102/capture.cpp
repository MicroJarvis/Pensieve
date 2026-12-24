// Link the candidate TrainerCore and engine. The private DataManager copy adds
// read-only taps at issue, worker dequeue and ready publication.
#include <atomic>
#include <chrono>
#include <sys/resource.h>
#include "shaders/screen_layout.h"
#include <mach-o/dyld.h>
#include <spawn.h>
#include <sys/wait.h>
#include <r7-build.h>
static std::atomic<int> first_issue{-1}, first_dequeue{-1}, first_complete{-1};
#include "app/TrainerCore.h"
#include "backend/api/BackendRuntime.h"
#include "readback.h"
#include "config/TrainConfigJson.h"
#include "core/Sha256.h"
#include <r7-observed.inc>
#include "engine/Engine.h"
#include "engine/EngineState.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

static uint64_t read_u64(std::istream& in) {
    uint64_t value = 0;
    in.read(reinterpret_cast<char*>(&value), sizeof value);
    if (!in) throw std::runtime_error("points3D.bin truncated while reading id");
    return value;
}

static std::vector<uint64_t> point_ids(const std::string& data) {
    std::ifstream in(fs::path(data) / "sparse/0/points3D.bin", std::ios::binary);
    if (!in) throw std::runtime_error("cannot open points3D.bin");
    const uint64_t count = read_u64(in);
    std::vector<uint64_t> ids;
    ids.reserve(static_cast<size_t>(count));
    for (uint64_t i = 0; i < count; ++i) {
        ids.push_back(read_u64(in));
        in.ignore(sizeof(double) * 3 + 3 + sizeof(double));
        const uint64_t track = read_u64(in);
        in.ignore(static_cast<std::streamoff>(track * 8));
    }
    return ids;
}

static void write_rows(const fs::path& path, const std::vector<uint64_t>& ids,
                       const std::vector<float>& means,
                       const std::vector<float>& quats,
                       const std::vector<float>& scales,
                       const std::vector<float>& opacities,
                       const std::vector<float>& dc,
                       const std::vector<float>& sh,
                       int64_t count, size_t sh_width) {
    if (ids.size() < static_cast<size_t>(count) || means.size() < static_cast<size_t>(count) * 3 ||
        quats.size() < static_cast<size_t>(count) * 4 || scales.size() < static_cast<size_t>(count) * 3 ||
        opacities.size() < static_cast<size_t>(count) || dc.size() < static_cast<size_t>(count) * 3 ||
        sh.size() < static_cast<size_t>(count) * sh_width)
        throw std::runtime_error("production tensor rows are incomplete");
    std::ofstream out(path, std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    auto put = [&](const float* p, size_t n) {
        out.write(reinterpret_cast<const char*>(p), static_cast<std::streamsize>(n * sizeof(float)));
    };
    for (int64_t i = 0; i < count; ++i) {
        out.write(reinterpret_cast<const char*>(&ids[static_cast<size_t>(i)]), sizeof(uint64_t));
        put(&means[static_cast<size_t>(i) * 3], 3);
        put(&quats[static_cast<size_t>(i) * 4], 4);
        put(&scales[static_cast<size_t>(i) * 3], 3);
        put(&opacities[static_cast<size_t>(i)], 1);
        put(&dc[static_cast<size_t>(i) * 3], 3);
        put(&sh[static_cast<size_t>(i) * sh_width], sh_width);
    }
    out.close();
}

static std::string json_string(const std::string& value) {
    std::string out;
    out.reserve(value.size() + 2);
    out.push_back('"');
    for (const unsigned char c : value) {
        switch (c) {
        case '\\': out += "\\\\"; break;
        case '"': out += "\\\""; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default:
            if (c < 0x20) {
                out += "\\u00";
                const char* hex = "0123456789abcdef";
                out.push_back(hex[c >> 4]);
                out.push_back(hex[c & 0xf]);
            } else {
                out.push_back(static_cast<char>(c));
            }
        }
    }
    out.push_back('"');
    return out;
}

struct ConsumedFrame {
    int32_t frame_index = -1;
    int32_t image_id;
    int width, height;
    std::string frame_name;
    std::string rgb_sha256;
};
static std::vector<std::string> planned_frames;

static void check_route(const DataManagerConfig& dm) {
    if (dm.cache_mode != CacheMode::DISK || dm.train_batch_size != 1 || dm.workers_rgb != 1 ||
        dm.prefetch_batches != 4 || dm.deficit_sampling || dm.load_masks || dm.load_depths ||
        dm.load_normals || !dm.resolution_stages.empty() || !dm.seed)
        throw std::runtime_error("expected fresh DISK uniform RGB-only B1 FIFO");
}

static ConsumedFrame observe_delivery(DataManager& loader, const spirula::TrainerSession& session,
                                      const fs::path& out, bool capture) {
    auto& impl = *loader._impl;
    check_route(impl._cfg);
    if (!impl._last_train_step_held || impl._last_train_step_held->subs.size() != 1 ||
        !impl._last_train_step_held->subs.front())
        throw std::runtime_error("missing retained production step");
    const auto& batch = *impl._last_train_step_held->subs.front();
    const auto slot = batch.indices.at(0);
    const auto& ds = session.ds;
    if (batch.indices.size() != 1 || slot < 0 || batch.input_width != ds.widths.at(slot) ||
        batch.input_height != ds.heights.at(slot) || batch.rgb_buffer.size() != 979 * 546 * 3 ||
        impl._image_filenames.at(slot) != ds.image_filenames.at(slot))
        throw std::runtime_error("invalid consumed RGB identity");
    const auto name = fs::path(impl._image_filenames.at(slot)).filename().generic_string();
    std::map<std::string, int32_t> images;
    for (const auto& [id, image] : read_images_binary(session.cfg.data + "/sparse/0")) {
        if (!images.emplace(image.name, id).second) throw std::runtime_error("ambiguous image name");
    }
    spirula::Sha256 sha;
    sha.update(batch.rgb_buffer.data(), batch.rgb_buffer.size());
    ConsumedFrame frame{slot, images.at(name), batch.input_width, batch.input_height, name, sha.hex()};
    std::ofstream pixels(out / "cpp.rgb", std::ios::binary);
    pixels.exceptions(std::ios::badbit | std::ios::failbit);
    pixels.write(reinterpret_cast<const char*>(batch.rgb_buffer.data()), batch.rgb_buffer.size());
    pixels.close();
    std::ofstream file(out / "cpp-interface.json");
    file.exceptions(std::ios::badbit | std::ios::failbit);
    std::lock_guard<std::mutex> lock(impl._sampling_mu);
    if (impl._train_groups.size() != 1 || impl._train_schedule.size() != 219 || impl._issued >= 219)
        throw std::runtime_error("unexpected sampler epoch");
    // Measure the distance to the live state using a separate engine, never drawing from the loader.
    std::mt19937_64 replay(impl._cfg.seed);
    size_t draws = 0;
    while (!(replay == impl._rng) && draws < 4096) { replay(); ++draws; }
    if (!(replay == impl._rng)) throw std::runtime_error("unmapped MT state");
    file << std::setprecision(17) << "{\"mode\":\"" << (capture ? "capture" : "check")
         << "\",\"production_entry\":\"TrainerSession::training_data_config\",\"count\":" << ds.points.num()
         << ",\"dataset\":" << json_string(session.cfg.data)
         << ",\"frame_path\":" << json_string(impl._image_filenames.at(slot))
         << ",\"requested_seed\":null,\"seed\":" << impl._cfg.seed << ",\"draws\":" << draws
         << ",\"cursor\":" << impl._rng.__i_ << ",\"mt64\":\"" << impl._rng << "\",\"issued\":" << first_issue
         << ",\"dequeued\":" << first_dequeue << ",\"completed\":" << first_complete << ",\"delivered\":" << slot
         << ",\"workers\":" << impl._cfg.workers_rgb << ",\"prefetch\":" << impl._cfg.prefetch_batches
         << ",\"frame_contract_check\":{\"frame_index\":" << slot << ",\"frame_id\":" << frame.image_id
         << ",\"frame_name\":" << json_string(name) << ",\"frame_rgb_sha256\":" << json_string(frame.rgb_sha256)
         << ",\"frame_width\":" << frame.width << ",\"frame_height\":" << frame.height << "},\"order\":[";
    for (size_t i=0; i<219; ++i) file << (i ? "," : "") << impl._train_schedule[i].at(0).picks.at(0);
    file << "],\"grouped\":[";
    for (size_t i=0; i<219; ++i) file << (i ? "," : "") << impl._train_groups[0].indices.at(i);
    file << "],\"frames\":[";
    for (int i : impl._train_indices) {
        file << (i == impl._train_indices.front() ? "" : ",") << "{\"index\":" << i
             << ",\"name\":" << fs::path(ds.image_filenames.at(i)).filename()
             << ",\"size\":[" << ds.widths.at(i) << ',' << ds.heights.at(i) << "],\"K\":[";
        for (int j=0; j<4; ++j) file << (j ? "," : "") << ds.intrins.at(4*i+j);
        file << "],\"c2w\":[";
        for (int j=0; j<12; ++j) file << (j ? "," : "") << ds.c2w.at(12*i+j);
        file << "]}";
    }
    // Forecast uniform single-group B1 on copies, never touch the live sampler.
    auto group = impl._train_groups[0].indices;
    auto rng = impl._rng;
    std::shuffle(group.begin(), group.end(), rng);
    std::shuffle(group.begin(), group.end(), rng);
    file << "],\"order300\":[";
    for (int i=0; i<300; ++i) {
        int index = i<219 ? impl._train_schedule[i].at(0).picks.at(0) : group.at(i-219);
        planned_frames.push_back(fs::path(ds.image_filenames.at(index)).filename().string());
        file << (i ? "," : "") << json_string(planned_frames.back());
    }
    file << "]}\n";
    file.close();
    if (first_issue != slot || first_dequeue != slot || first_complete != slot ||
        impl._train_schedule.front().at(0).picks.at(0) != slot)
        throw std::runtime_error("DISK FIFO first-delivery mismatch");
    return frame;
}

static void check_first_delivery(spirula::TrainerSession& session, const fs::path& out,
                                 const std::vector<uint64_t>& ids) {
    const auto& ds = session.ds;
    const auto& post = session.post;
    const auto dm = session.training_data_config();
    check_route(dm);
    const auto seeds = session.seed_world(spirula::resolve_color(session.cfg));
    if (seeds.num != 136029 || seeds.num != ds.points.num() || ids.size() != seeds.num)
        throw std::runtime_error("initial model size mismatch");
    write_rows(out / "cpp.bin", ids, seeds.means, seeds.quats, seeds.scales, seeds.opacities,
               seeds.features_dc, seeds.features_sh, seeds.num, 45);
    DataManager loader(dm, ds.camera_models, ds.camera_distortions, ds.image_filenames,
        {}, {}, {}, ds.widths, ds.heights, {}, {}, post.viewmats, post.intrins, post.dist_coeffs,
        {}, {}, {}, post.input_intrins, post.input_dist_coeffs, post.redistort_models,
        post.redistort_params, ds.train_indices, ds.val_indices);
    loader.next_train_step();
    observe_delivery(loader, session, out, false);
}

// The public progress readout is one iteration late. The isolated build taps
// the two current device scalars at issue, without changing gradients or weights.
static struct {
    fs::path out;
    const spirula::TrainerSession* session = nullptr;
    OptimConfig rates;
    int updates = 0, losses = 0, similarities = 0, renders = 0;
    float weighted_rgb, ssim, rgb_weight, ssim_weight;
    std::vector<float> before;
} observed;

void r7_ssim(const float* scalar) {
    if (++observed.similarities != observed.updates + 1) throw std::runtime_error("unexpected SSIM count");
    observed.ssim = download("loss.ssim", scalar, 1).front();
}

void r7_loss(const float* rgb, const float* weights, int length, float ssim, int scales, bool mask) {
    if (++observed.losses != observed.updates + 1 || scales != 1 || mask || ssim != 0.2f)
        throw std::runtime_error("unexpected R7 reduction");
    // Later steps carry the normal warm-up coefficients even though Truck
    // has no normal targets. Keep the first-update zero checks unchanged.
    const auto expected = spirula::build_loss_weights(observed.session->cfg, observed.losses - 1);
    if (length != expected.size()) throw std::runtime_error("unexpected weight count");
    for (int i = 0; i < length; ++i) {
        if (weights[i] != expected[i] || (observed.losses == 1 &&
            weights[i] != (i == (int)LossWeightIndex::RgbSupL1 ? 0.8f : 0.0f)))
            throw std::runtime_error("unexpected active loss term");
    }
    observed.rgb_weight = weights[(int)LossWeightIndex::RgbSupL1];
    observed.ssim_weight = ssim;
    observed.weighted_rgb = download("loss.rgb", rgb, 1).front();
}

// Save active packed cells and bounds in native order. SH uses entire
// 256-splat blocks, paired and transposed exactly as in core/Tensor.h.
template <class Storage, class Decode>
static void unpack(const std::string& field, const Storage& q, size_t count, int width, bool sh,
                   std::ofstream& raw, Decode decode) {
    const size_t blocks = (count + 255) / 256;
    const size_t cells = sh ? sh_fpbo_cells(count, 15) : count * width;
    if (!q.initialized() || q.n_cells < (int64_t)cells || q.n_bounds < (int64_t)blocks)
        throw std::runtime_error("incomplete FPBO storage");
    auto bytes = download(field + ".packed", q.packed_ptr(), cells * Storage::kBytesPerCell);
    auto bounds = download(field + ".bounds", q.bounds_ptr(), blocks);
    raw.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    raw.write(reinterpret_cast<const char*>(bounds.data()), blocks * sizeof(bounds[0]));
    const auto address = sh_quant_addr(15, 0);
    for (size_t i = 0; i < count; ++i) {
        for (int j = 0; j < width; ++j) {
            auto cell = sh ? address.cell(address.base(i), j) : i * width + j;
            decode(i, j, bytes.data(), cell, bounds[i / 256]);
        }
    }
}

static std::vector<float> moments(int age, size_t count, std::ofstream& raw) {
    const auto& opt = engine().optim;
    if (!opt.fused_state_active || !opt.use_per_splat_bias_correction ||
        opt.sh_optim_bits != 8 || opt.non_sh_optim_bits != 16 || engine().world.sh_value_bits != 16)
        throw std::runtime_error("unexpected FPBO codec");
    const std::string stage = age == 0 ? "S0.optimizer." : "S1.optimizer.";
    auto ages = download(stage + "age", opt.bias_correction_steps.data_ptr(), count);
    if (!std::all_of(ages.begin(), ages.end(), [age](int a) { return a == age; }))
        throw std::runtime_error("inconsistent per-splat optimizer ages");
    raw.write(reinterpret_cast<const char*>(ages.data()), ages.size() * sizeof(int32_t));
    std::vector<float> rows(count * 118);
    auto attr = [&](const char* name, const auto& q, int offset, int width) {
        using Codec = std::decay_t<decltype(q)>;
        unpack(stage + name, q, count, width, offset == 14, raw, [&](size_t i, int j, auto p, auto cell, float4 bounds) {
            const auto pair = Codec::decode_g1g2(p, cell, bounds);
            if (!std::isfinite(pair.x) || !std::isfinite(pair.y) || pair.y < 0 ||
                (age == 0 && (pair.x != 0 || pair.y != 0)))
                throw std::runtime_error("invalid Adam state");
            rows[118*i + offset + j] = pair.x;
            rows[118*i + 59 + offset + j] = pair.y;
        });
    };
    attr("means", opt.means_quant_state_fpbo, 0, 3);
    attr("quats", opt.quats_quant_state_fpbo, 3, 4);
    attr("scales", opt.scales_quant_state_fpbo, 7, 3);
    attr("opacities", opt.opacities_quant_state_fpbo, 10, 1);
    attr("features_dc", opt.features_dc_quant_state_fpbo, 11, 3);
    attr("sh", opt.sh_quant_state_fpbo, 14, 45);
    return rows;
}

static std::ofstream binary(const fs::path& path) {
    std::ofstream stream(path, std::ios::binary);
    stream.exceptions(std::ios::failbit | std::ios::badbit);
    return stream;
}

static void world(const std::vector<uint64_t>& ids, const char* name, std::ofstream& raw) {
    size_t count = ids.size();
    const auto& w = engine().world;
    const std::string stage = std::string(name) + ".";
    auto field = [&](const char* label, const auto& attr, size_t width) {
        return download(stage + label, reinterpret_cast<const float*>(attr.data_ptr()), count * width);
    };
    std::vector<float> sh(count * 45);
    unpack(stage + "features_sh", w.features_sh_quant16_fpbo, count, 45, true, raw,
        [&](size_t i, int j, auto p, auto cell, float2 bounds) {
            sh[i*45+j] = QuantizedTensor<16, 256>::decode_v(p, cell, bounds);
        });
    write_rows(observed.out / name, ids, field("means", w.means, 3), field("quats", w.quats, 4),
               field("scales", w.scales, 3), field("opacities", w.opacities, 1), field("features_dc", w.features_dc, 3), sh, count, 45);
}

static std::vector<uint64_t> active_ids;
static bool checkpoint(int n) {
    return n == 1 || n == 10 || n == 50 || n == 100 || n == 200 || n == 300;
}

template<class T>
static void save_array(const std::string& name, const std::vector<T>& values) {
    auto file = binary(observed.out / ("cpp." + name));
    file.write(reinterpret_cast<const char*>(values.data()), values.size() * sizeof(T));
    file.close();
}

// Before the backward pass can reuse the forward image storage.
void r7_render() {
    const int n = ++observed.renders;
    if (n != observed.updates + 1) throw std::runtime_error("unexpected render count");
    if (!checkpoint(n)) return;
    const auto& f = engine().fwd;
    const auto& rgb = std::get<0>(f.renders);
    if (!rgb.data_ptr() || rgb.numel() != 979*546) throw std::runtime_error("wrong render extent");
    std::vector<float> image(979*546*3);
    engine_copy_render_to_host(TorchTensorView((uint64_t)image.data(), 4, {1,546,979,3}), {}, {}, {}, {});
    check_backend("loss image");
    save_array("render" + std::to_string(n), image);
    if (n == 1) {
        auto rows = f.gaussian_ids.size();
        const auto& screen = f.splats_s.at(0);
        if (!engine().packed || rows <= 0 || rows > 136029 || screen.numel() != rows*SCR2_STRIDE)
            throw std::runtime_error("invalid packed forward projection");
        save_array("indices", download("gaussian_ids", f.gaussian_ids.data_ptr(), rows));
        save_array("projection", download("projection", screen.data_ptr(), screen.numel()));
    }
}

void r7_before_update(int step, const OptimConfig& cfg) {
    if (step != observed.updates || ++observed.updates > 300 || !cfg.use_fused_proj_bwd_optim || cfg.split_batch ||
        cfg.quantization_level != 1 || active_ids.size() != engine().cur_num_splats)
        throw std::runtime_error("unexpected FPBO boundary");
    if (step != 0) return;
    const auto& v = engine().fwd.v_splats_s.at(0);
    if (v.numel() != engine().fwd.gaussian_ids.size()*SCR2_STRIDE)
        throw std::runtime_error("invalid screen gradient extent");
    save_array("screen_gradient", download("screen gradient", v.data_ptr(), v.numel()));
    observed.rates = cfg;
    auto raw = binary(observed.out / "cpp.packed0");
    observed.before = moments(0, active_ids.size(), raw);
    world(active_ids, "cpp.S0", raw);
    raw.close();
    if (spirula::sha256_file((observed.out / "cpp.S0").string()) !=
        spirula::sha256_file((fs::path(R7_BUILD).parent_path() / "interface/cpp/cpp.bin").string()))
        throw std::runtime_error("initial state differs from CPU");
}

static void finish_step(const ConsumedFrame& frame, int step, int completed, int iterations) {
    if (observed.updates != 1 || observed.losses != 1 || observed.similarities != 1 ||
        engine().cur_num_splats != active_ids.size()) throw std::runtime_error("incomplete first step");
    auto raw = binary(observed.out / "cpp.packed1");
    auto after = moments(completed, active_ids.size(), raw);
    world(active_ids, "cpp.S1", raw);
    raw.close();
    auto opt = binary(observed.out / "cpp.optimizer");
    for (size_t i = 0; i < active_ids.size(); ++i) {
        opt.write(reinterpret_cast<const char*>(&active_ids[i]), 8);
        opt.write(reinterpret_cast<const char*>(&observed.before[118*i]), 118*4);
        opt.write(reinterpret_cast<const char*>(&after[118*i]), 118*4);
    }
    opt.close();
    const auto& cfg = observed.rates;
    const double weighted_ssim = observed.ssim_weight * (1.0 - observed.ssim);
    auto file = binary(observed.out / "cpp.measurement");
    file << std::setprecision(17) << "{\"event\":\"on_step\",\"step\":" << step
         << ",\"commit_count\":" << completed << ",\"iterations\":" << iterations
         << ",\"count\":" << active_ids.size() << ",\"optimizer_age\":" << completed
         << ",\"image_id\":" << frame.image_id << ",\"rgb\":" << json_string(frame.rgb_sha256)
         << ",\"rates\":{\"means\":" << cfg.lr_means << ",\"rotation\":" << cfg.lr_quats
         << ",\"scale\":" << cfg.lr_scales << ",\"opacity\":" << cfg.lr_opacities
         << ",\"dc\":" << cfg.lr_features_dc << ",\"sh\":" << cfg.lr_features_sh
         << ",\"beta1_power\":" << std::pow(kFpboBeta1, completed)
         << ",\"beta2_power\":" << std::pow(kFpboBeta2, completed)
         << "},\"loss\":{\"rgb_l1\":" << double(observed.weighted_rgb) / observed.rgb_weight
         << ",\"ssim\":" << observed.ssim << ",\"one_minus_ssim\":" << 1.0 - observed.ssim
         << ",\"weighted_rgb\":" << observed.weighted_rgb << ",\"weighted_ssim\":" << weighted_ssim
         << ",\"total\":" << observed.weighted_rgb + weighted_ssim << "}}\n";
    file.close();
}

static void run_checked(std::vector<std::string> command) {
    std::vector<char*> args;
    for (auto& arg : command) args.push_back(arg.data());
    args.push_back(nullptr);
    char path[] = "PATH=/usr/bin:/bin:/opt/homebrew/bin";
    char home[] = "HOME=/Users/tfjiang";
    char locale[] = "LC_ALL=C";
    char* env[] = {path, home, locale, nullptr};
    pid_t pid;
    int status;
    if (posix_spawn(&pid, args.front(), nullptr, nullptr, args.data(), env) ||
        waitpid(pid, &status, 0) != pid || !WIFEXITED(status) || WEXITSTATUS(status))
        throw std::runtime_error("R7 gate rejected");
}

static void authorize(char** argv) {
    char image[PATH_MAX];
    uint32_t size = sizeof(image);
    const std::string gate = R7_REPO "/tools/ae0102/first-step.sh";
    if (_NSGetExecutablePath(image, &size) || spirula::sha256_file(gate) != R7_GATE_SHA)
        throw std::runtime_error("untrusted R7 executable or gate");
    run_checked({"/bin/bash", gate, R7_REPO, R7_BUILD, argv[1], "cpp",
                 fs::canonical(image).string(), argv[2], argv[3], argv[4]});
}

int main(int argc, char** argv, char** env) {
    try {
        if (argc != 5) return 2;
        const std::string mode = argv[1];
        const bool capture = mode == "--capture";
        if (capture) {
            for (; *env; ++env) {
                const std::string entry(*env);
                const auto key = entry.substr(0, entry.find('='));
                if (key != "HOME" && key != "PATH" && key != "LC_ALL")
                    throw std::runtime_error("expected clean R7 process environment");
            }
        }
        if (mode != "--check") {
            if (!capture && mode != "--preflight" && mode != "--review") return 2;
            authorize(argv);
            if (!capture) return 0;
        }
        const fs::path config_path = argv[2], dataset = argv[3], out = argv[4];
        if (spirula::sha256_file(config_path.string()) != "996091bfe29c1f87f23a99993841507e96b3f94bf34add384a6eaa481451cc5a")
            throw std::runtime_error("untrusted R7 C++ config");
        std::ifstream config(config_path);
        std::string text(std::istreambuf_iterator<char>{config}, {});
        spirula::TrainerSession session;
        train_config_from_json(json_parse(text), session.cfg);
        if (session.cfg.data != dataset.string() || session.cfg.num_iterations != 30000 ||
            session.cfg.quality != "medium" || session.cfg.eval_interval != 8 ||
            session.cfg.sh_degree != 3 || session.cfg.sb_lobes != 0)
            throw std::runtime_error("probe config identity does not match frozen R7 recipe");
        const auto ids = point_ids(dataset.string());
        if (ids.empty()) throw std::runtime_error("empty point identity");
        if (!fs::create_directory(out)) throw std::runtime_error("expected fresh output");
        session.out_dir_override = (out / "training").string();
        session.write_config_json = false;
        session.load_dataset();
        if (!session.cfg.resume.empty() || !session.ds.val_indices.empty() || session.post.any_warp ||
            session.ds.train_indices.size() != 219 || session.cfg.view_sampling != "uniform" ||
            session.cfg.progressive_resolution || session.has_mask || session.has_normal || session.has_depth)
            throw std::runtime_error("invalid Truck route");
        if (!capture) {
            check_first_delivery(session, out, ids);
            return 0;
        }
        session.setup_engine();
        if (!engine().dm) throw std::runtime_error("missing production loader");
        check_route(engine().dm->_impl->_cfg);
        if (engine_get_cur_num_splats() != ids.size() || engine_get_num_sh() != 15)
            throw std::runtime_error("production model identity mismatch");
        observed.out = out;
        observed.session = &session;
        active_ids = ids;
        auto curve = binary(out / "cpp.curve");
        curve << std::setprecision(17);
        const auto start = std::chrono::steady_clock::now();
        spirula::TrainerCallbacks callbacks;
        int completed = 0;
        callbacks.on_step = [&](const spirula::TrainerProgress& progress) {
            session.save_on_stop.store(false);
            const int n = ++completed;
            if (n > 300 || progress.step != n-1 || session.cur_step.load() != n || progress.total_steps != 30000 ||
                observed.updates != n || observed.losses != n || observed.similarities != n || observed.renders != n ||
                progress.num_splats != 136029 || !std::isfinite(observed.weighted_rgb) || !std::isfinite(observed.ssim))
                throw std::runtime_error("unexpected optimizer boundary");
            if (n == 300) session.stop_requested.store(true);
            auto& loader = *engine().dm;
            if (n == 1) finish_step(observe_delivery(loader, session, out, true), 0, 1, progress.total_steps);
            const auto& batch = *loader._impl->_last_train_step_held->subs.at(0);
            if (batch.indices.size()!=1 || batch.rgb_buffer.size()!=979*546*3)
                throw std::runtime_error("bad B1 frame");
            const auto name = fs::path(session.ds.image_filenames.at(batch.indices.at(0))).filename().string();
            if (name != planned_frames.at(n-1)) throw std::runtime_error("unexpected camera order at " + std::to_string(n));
            spirula::Sha256 hash;
            hash.update(batch.rgb_buffer.data(), batch.rgb_buffer.size());
            if (checkpoint(n) && n != 1) {
                const auto suffix = std::to_string(n);
                save_array("rgb" + suffix, batch.rgb_buffer);
                auto raw = binary(out / ("cpp.sh" + suffix));
                world(ids, ("cpp.S" + suffix).c_str(), raw);
                raw.close();
            }
            check_before_seal();
            struct rusage usage{};
            if (getrusage(RUSAGE_SELF, &usage)) throw std::runtime_error("missing peak RSS");
            const auto elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
            curve << "{\"step\":" << n << ",\"name\":" << json_string(name) << ",\"rgb\":" << json_string(hash.hex())
                  << ",\"loss\":" << observed.weighted_rgb + observed.ssim_weight*(1.0-observed.ssim)
                  << ",\"count\":" << progress.num_splats << ",\"seconds\":" << elapsed << ",\"rss\":" << usage.ru_maxrss << "}" << std::endl;
        };
        session.train(callbacks);
        if (completed != 300) throw std::runtime_error("incomplete training window");
        curve.close();
        check_before_seal();
        run_checked({R7_BUILD "/step-validator", "finish-cpp", fs::path(R7_BUILD).parent_path().string()});
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
