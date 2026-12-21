// Link the candidate TrainerCore and engine. The private DataManager copy adds
// read-only taps at issue, worker dequeue and ready publication.
#include <atomic>
static std::atomic<int> first_issue{-1}, first_dequeue{-1}, first_complete{-1};
#include "app/TrainerCore.h"
#include "backend/api/BackendRuntime.h"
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
}

template <typename T>
static std::vector<float> read_device(const T& value, size_t count) {
    std::vector<float> out(count);
    if (count != 0 && value.data_ptr() != nullptr)
        backend::memcpy_sync(out.data(), value.data_ptr(), count * sizeof(float),
                             backend::MemcpyKind::DeviceToHost);
    return out;
}

static std::vector<float> copy_world(int64_t capacity, int sh_cells, bool gradients) {
    const int sh_width = sh_cells * 3;
    std::vector<float> means(static_cast<size_t>(capacity) * 3);
    std::vector<float> quats(static_cast<size_t>(capacity) * 4);
    std::vector<float> scales(static_cast<size_t>(capacity) * 3);
    std::vector<float> opacities(static_cast<size_t>(capacity));
    std::vector<float> dc(static_cast<size_t>(capacity) * 3);
    std::vector<float> sh(static_cast<size_t>(capacity) * sh_width);
    auto tv = [](void* ptr, std::vector<int64_t> shape) -> TorchTensorView {
        return {static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ptr)), sizeof(float), std::move(shape)};
    };
    if (gradients) {
        engine_copy_grads_to_host(tv(means.data(), {capacity, 3}), tv(quats.data(), {capacity, 4}),
                                  tv(scales.data(), {capacity, 3}), tv(opacities.data(), {capacity, 1}),
                                  tv(dc.data(), {capacity, 3}), tv(sh.data(), {capacity, sh_cells, 3}));
    } else {
        engine_copy_splats_to_host(tv(means.data(), {capacity, 3}), tv(quats.data(), {capacity, 4}),
                                   tv(scales.data(), {capacity, 3}), tv(opacities.data(), {capacity, 1}),
                                   tv(dc.data(), {capacity, 3}), tv(sh.data(), {capacity, sh_cells, 3}));
    }
    std::vector<float> rows;
    rows.reserve(static_cast<size_t>(capacity) * (14 + sh_width));
    for (int64_t i = 0; i < capacity; ++i) {
        rows.insert(rows.end(), &means[static_cast<size_t>(i) * 3], &means[static_cast<size_t>(i + 1) * 3]);
        rows.insert(rows.end(), &quats[static_cast<size_t>(i) * 4], &quats[static_cast<size_t>(i + 1) * 4]);
        rows.insert(rows.end(), &scales[static_cast<size_t>(i) * 3], &scales[static_cast<size_t>(i + 1) * 3]);
        rows.push_back(opacities[static_cast<size_t>(i)]);
        rows.insert(rows.end(), &dc[static_cast<size_t>(i) * 3], &dc[static_cast<size_t>(i + 1) * 3]);
        rows.insert(rows.end(), &sh[static_cast<size_t>(i) * sh_width], &sh[static_cast<size_t>(i + 1) * sh_width]);
    }
    return rows;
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

static void write_json(const fs::path& path, const std::map<std::string, float>& losses,
                       int64_t count, int step, const ConsumedFrame& frame) {
    std::ofstream out(path);
    out << std::setprecision(17) << "{\"event\":\"on_step\",\"step\":" << step
        << ",\"count\":" << count << ",\"frame_index\":" << frame.frame_index
        << ",\"frame_id\":" << frame.image_id << ",\"frame_name\":"
        << json_string(frame.frame_name) << ",\"frame_rgb_sha256\":"
        << json_string(frame.rgb_sha256) << ",\"losses\":{";
    bool first = true;
    for (const auto& [name, value] : losses) {
        if (!first) out << ',';
        first = false;
        out << '"' << name << "\":" << value;
    }
    out << "}}\n";
}

int main(int argc, char** argv) {
    try {
        // Only CPU delivery is admitted during independent review.
        if (argc != 5 || std::string(argv[1]) != "--check")
            return 2;
        const bool capture = std::string(argv[1]) == "--capture";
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
        const int64_t capacity = engine_get_max_num_splats();
        const int64_t count = engine_get_cur_num_splats();
        const int sh_cells = engine_get_num_sh();
        const int sh_width = sh_cells * 3;
        if (count != static_cast<int64_t>(ids.size()) || sh_cells != 15)
            throw std::runtime_error("production model identity mismatch");
        auto write_state = [&](const char* name) {
            auto rows = copy_world(capacity, sh_cells, false);
            std::vector<uint64_t> active(ids.begin(), ids.begin() + count);
            std::vector<float> means(static_cast<size_t>(capacity) * 3), quats(static_cast<size_t>(capacity) * 4),
                scales(static_cast<size_t>(capacity) * 3), opacities(static_cast<size_t>(capacity)), dc(static_cast<size_t>(capacity) * 3),
                sh(static_cast<size_t>(capacity) * sh_width);
            size_t p = 0;
            for (int64_t i = 0; i < capacity; ++i) {
                std::copy_n(&rows[static_cast<size_t>(i) * (14 + sh_width)], 3, &means[static_cast<size_t>(i) * 3]); p += 3;
                std::copy_n(&rows[static_cast<size_t>(i) * (14 + sh_width) + 3], 4, &quats[static_cast<size_t>(i) * 4]);
                std::copy_n(&rows[static_cast<size_t>(i) * (14 + sh_width) + 7], 3, &scales[static_cast<size_t>(i) * 3]);
                opacities[static_cast<size_t>(i)] = rows[static_cast<size_t>(i) * (14 + sh_width) + 10];
                std::copy_n(&rows[static_cast<size_t>(i) * (14 + sh_width) + 11], 3, &dc[static_cast<size_t>(i) * 3]);
                std::copy_n(&rows[static_cast<size_t>(i) * (14 + sh_width) + 14], sh_width, &sh[static_cast<size_t>(i) * sh_width]);
            }
            write_rows(out / (std::string("cpp.") + name), active, means, quats, scales, opacities, dc, sh, count, sh_width);
        };
        write_state("S0");
        std::map<std::string, float> losses;
        spirula::TrainerCallbacks callbacks;
        int completed = 0;
        callbacks.on_step = [&](const spirula::TrainerProgress& progress) {
            session.save_on_stop.store(false);
            session.stop_requested.store(true);
            if (++completed != 1 || progress.step != 0 || session.cur_step.load() != 1 || progress.total_steps != 30000)
                throw std::runtime_error("unexpected optimizer boundary");
            losses = progress.losses;
        };
        session.train(callbacks);
        if (completed != 1) throw std::runtime_error("missing production callback");
        const auto frame = observe_delivery(*engine().dm, session, out, true);
        write_state("S1");
        auto s0 = fs::file_size(out / "cpp.S0");
        auto s1 = fs::file_size(out / "cpp.S1");
        if (s0 != s1) throw std::runtime_error("S0/S1 row sizes differ");
        std::ifstream a(out / "cpp.S0", std::ios::binary), b(out / "cpp.S1", std::ios::binary);
        std::ofstream d(out / "cpp.delta", std::ios::binary);
        std::vector<char> ba(8 + (14 + sh_width) * sizeof(float)), bb(ba.size());
        while (a.read(ba.data(), ba.size()) && b.read(bb.data(), bb.size())) {
            d.write(ba.data(), 8);
            const float* x = reinterpret_cast<const float*>(ba.data() + 8);
            const float* y = reinterpret_cast<const float*>(bb.data() + 8);
            for (size_t i = 0; i < 14 + static_cast<size_t>(sh_width); ++i) {
                const float value = y[i] - x[i];
                d.write(reinterpret_cast<const char*>(&value), sizeof value);
            }
        }
        // The optimizer export is direct production-device state, with exact
        // pre-step zero moments followed by the post-step m/v rows.
        auto optimizer_rows = [&](bool second) {
            const auto& o = engine().optim;
            const auto& means = second ? o.g2_means : o.g1_means;
            const auto& quats = second ? o.g2_quats : o.g1_quats;
            const auto& scales = second ? o.g2_scales : o.g1_scales;
            const auto& opacities = second ? o.g2_opacities : o.g1_opacities;
            const auto& dc = second ? o.g2_features_dc : o.g1_features_dc;
            const auto& sh = second ? o.g2_features_sh : o.g1_features_sh;
            std::vector<float> m = read_device(means, static_cast<size_t>(count) * 3);
            std::vector<float> q = read_device(quats, static_cast<size_t>(count) * 4);
            std::vector<float> s = read_device(scales, static_cast<size_t>(count) * 3);
            std::vector<float> a = read_device(opacities, static_cast<size_t>(count));
            std::vector<float> c = read_device(dc, static_cast<size_t>(count) * 3);
            std::vector<float> h = read_device(sh, static_cast<size_t>(count) * sh_width);
            std::vector<float> rows;
            rows.reserve(static_cast<size_t>(count) * (14 + sh_width));
            for (int64_t i = 0; i < count; ++i) {
                rows.insert(rows.end(), &m[static_cast<size_t>(i) * 3], &m[static_cast<size_t>(i + 1) * 3]);
                rows.insert(rows.end(), &q[static_cast<size_t>(i) * 4], &q[static_cast<size_t>(i + 1) * 4]);
                rows.insert(rows.end(), &s[static_cast<size_t>(i) * 3], &s[static_cast<size_t>(i + 1) * 3]);
                rows.push_back(a[static_cast<size_t>(i)]);
                rows.insert(rows.end(), &c[static_cast<size_t>(i) * 3], &c[static_cast<size_t>(i + 1) * 3]);
                rows.insert(rows.end(), &h[static_cast<size_t>(i) * sh_width], &h[static_cast<size_t>(i + 1) * sh_width]);
            }
            return rows;
        };
        auto export_opt = [&](std::ofstream& dst) {
            const auto m = optimizer_rows(false), v = optimizer_rows(true);
            for (int64_t i = 0; i < count; ++i) {
                const uint64_t id = ids[static_cast<size_t>(i)]; dst.write(reinterpret_cast<const char*>(&id), 8);
                std::vector<float> zero(2 * (14 + sh_width), 0.0f);
                dst.write(reinterpret_cast<const char*>(zero.data()), zero.size() * sizeof(float));
                dst.write(reinterpret_cast<const char*>(&m[static_cast<size_t>(i) * (14 + sh_width)]), (14 + sh_width) * sizeof(float));
                dst.write(reinterpret_cast<const char*>(&v[static_cast<size_t>(i) * (14 + sh_width)]), (14 + sh_width) * sizeof(float));
            }
        };
        std::ofstream opt(out / "cpp.optimizer", std::ios::binary);
        export_opt(opt);
        opt.close();
        write_json(out / "cpp.loss", losses, count, 0, frame);
        write_json(out / "cpp.event", losses, count, 0, frame);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
