// Compile with -fno-access-control: original definitions and layout are intact.
// This include resolves to the admitted source, never a rewritten local copy.
#include "data/DataManager.cpp"
#include <sstream>
#include <locale>

static void rng_indices(std::ostream& out, const std::vector<int32_t>& ids) {
    out << '[';
    for (size_t i=0;i<ids.size();++i) out << (i ? "," : "") << ids[i];
    out << ']';
}
void s00_observe_data_manager(DataManager& manager, std::ostream& out) {
    auto& impl = *manager._impl;
    std::lock_guard<std::mutex> guard(impl._sampling_mu);
    if (impl._cfg.cache_mode != CacheMode::CPU) throw std::runtime_error("CPU observation only");
    std::ostringstream raw;
    raw.imbue(std::locale::classic());
    raw << impl._rng;
    std::istringstream input(raw.str());
    input.imbue(std::locale::classic());
    std::mt19937_64 restored;
    input >> restored;
    if (input.fail() || restored != impl._rng) throw std::runtime_error("RNG stream roundtrip differs");
    auto untouched = impl._rng;
    auto preview = untouched;
    out << "{\"seed\":" << impl._cfg.seed
        << ",\"cache_mode\":" << int(impl._cfg.cache_mode)
        << ",\"train_batch_size\":" << impl._cfg.train_batch_size
        << ",\"deficit_sampling\":" << (impl._cfg.deficit_sampling ? "true":"false")
        << ",\"first_step\":" << impl._cfg.first_step
        << ",\"issued\":" << impl._issued
        << ",\"schedule_cursor\":" << impl._train_sched_cursor
        << ",\"last_divisor\":" << impl._last_train_divisor.load()
        << ",\"rng_state\":\"" << raw.str() << "\",\"peek\":[";
    for (int i=0;i<624;++i) {
        auto value = preview();
        if (restored() != value) throw std::runtime_error("restored RNG continuation differs");
        if (i<8) out << (i ? ",":"") << '"' << value << '"';
    }
    out << "],\"train_indices\":";rng_indices(out,impl._train_indices);
    out << ",\"val_indices\":";rng_indices(out,impl._val_indices);
    out << ",\"groups\":[";
    for (size_t i=0;i<impl._train_groups.size();++i) {
        auto& group=impl._train_groups[i];
        out << (i ? ",":"") << "{\"width\":" << group.width << ",\"height\":" << group.height
            << ",\"model\":" << int(group.model) << ",\"distortion\":" << int(group.distortion)
            << ",\"redistort\":" << (group.redistort ? "true":"false") << ",\"K\":" << group.K
            << ",\"cursor\":" << group.cursor << ",\"indices\":";
        rng_indices(out,group.indices);out << '}';
    }
    out << "],\"schedule\":[";
    for (size_t i=0;i<impl._train_schedule.size();++i) {
        out << (i ? ",":"") << '[';
        const auto& step=impl._train_schedule[i];
        for (size_t j=0;j<step.size();++j) {
            const auto& sub=step[j];
            out << (j ? ",":"") << "{\"group\":" << sub.group << ",\"divisor\":" << sub.divisor << ",\"picks\":";
            rng_indices(out,sub.picks);out << '}';
        }
        out << ']';
    }
    out << "]}";
    if (impl._rng != untouched) throw std::runtime_error("observer changed live RNG");
}
