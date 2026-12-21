// Independent C++ production probe. This source lives outside the frozen
// reference checkout and links its archived production objects without
// modifying them. --check performs only host-side argument and identity
// checks. --capture executes setup_engine() and exactly one TrainerSession
// train_step(0), when the caller has already passed the external gate.
#include "app/TrainerCore.cpp"
#include "backend/api/BackendRuntime.h"
#include "config/TrainConfigJson.h"
#include "core/Sha256.h"
#include "data/DataManager.cpp"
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
    if (!out) throw std::runtime_error("cannot create " + path.string());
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
    std::string frame_name;
    std::string rgb_sha256;
};

static ConsumedFrame consumed_frame() {
    if (!engine().dm || !engine().dm->_impl || !engine().dm->_impl->_last_train_step_held ||
        engine().dm->_impl->_last_train_step_held->subs.size() != 1 ||
        !engine().dm->_impl->_last_train_step_held->subs.front())
        throw std::runtime_error("production sampler did not retain exactly one consumed batch");
    const auto& batch = *engine().dm->_impl->_last_train_step_held->subs.front();
    if (batch.indices.size() != 1 || batch.indices.front() < 0 ||
        static_cast<size_t>(batch.indices.front()) >= engine().dm->_impl->_image_filenames.size() ||
        batch.rgb_buffer.empty())
        throw std::runtime_error("retained consumed batch lacks a single frame and RGB payload");
    spirula::Sha256 sha;
    sha.update(batch.rgb_buffer.data(), batch.rgb_buffer.size());
    return {batch.indices.front(),
            fs::path(engine().dm->_impl->_image_filenames[static_cast<size_t>(batch.indices.front())])
                .filename().generic_string(),
            sha.hex()};
}

static void write_json(const fs::path& path, const std::map<std::string, float>& losses,
                       int64_t count, int step, const ConsumedFrame& frame) {
    std::ofstream out(path);
    out << std::setprecision(17) << "{\"event\":\"on_step\",\"step\":" << step
        << ",\"count\":" << count << ",\"frame_index\":" << frame.frame_index
        << ",\"frame_id\":" << frame.frame_index << ",\"frame_name\":"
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
        if (argc != 5 || (std::string(argv[1]) != "--check" && std::string(argv[1]) != "--capture"))
            return 2;
        const bool capture = std::string(argv[1]) == "--capture";
        const fs::path config_path = argv[2], dataset = argv[3], out = argv[4];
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
        fs::create_directories(out);
        std::ofstream check(out / "cpp-interface.json");
        check << "{\"mode\":\"" << (capture ? "capture" : "check")
              << "\",\"production_entry\":\"TrainerSession::setup_engine+train_step\""
              << ",\"count\":" << ids.size() << "}\n";
        check.close();
        if (!capture) return 0;

        session.out_dir_override = (out / "training").string();
        session.write_config_json = false;
        session.load_dataset();
        session.setup_engine();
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
        {
            std::lock_guard<std::mutex> lock(session.engine_mutex);
            losses = session.train_step(0);
        }
        const ConsumedFrame frame = consumed_frame();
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
                std::vector<float> zero(14 + sh_width, 0.0f);
                dst.write(reinterpret_cast<const char*>(zero.data()), zero.size() * sizeof(float) * 2);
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
        std::ofstream err("probe-error.txt"); err << e.what() << '\n';
        return 1;
    }
}
