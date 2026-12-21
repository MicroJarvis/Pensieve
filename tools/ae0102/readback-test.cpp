// Host-only backend for the production probe's readback boundary.
#include <cstdio>
#include <cstring>
#include <string>
#include <utility>

namespace backend {
enum class MemcpyKind { DeviceToHost };
static const char* pending = nullptr;
static bool fail = false, partial = false;
const char* last_error() { return std::exchange(pending, nullptr); }
void memcpy_sync(void* dst, const void* src, size_t size, MemcpyKind) {
    if (!fail) {
        std::memcpy(dst, src, size);
        return;
    }
    if (partial) std::memcpy(dst, src, size / 2);
    pending = partial ? "partial D2H" : "first D2H error";
}
}
#include "readback.h"

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    const std::string fault = argv[1];
    try {
        for (const std::string field : {"loss.rgb", "loss.ssim", "S1.optimizer.age",
                 "S1.optimizer.means.packed", "S1.optimizer.means.bounds",
                 "S1.features_sh.packed", "S1.features_sh.bounds", "cpp.S1.means"}) {
            backend::partial = fault == "partial" && field == "cpp.S1.means";
            backend::fail = fault == field || backend::partial;
            const float values[] = {backend::partial ? 7.0f : 0.0f, 0, 0, 0};
            auto result = download(field, values, field.find("loss.") == 0 ? 1 : 4);
            if (backend::pending) return 3; // An error must throw before data escapes.
            if (result.front() != values[0]) return 4;
        }
        if (fault == "terminal") backend::pending = "late backend error";
        check_before_seal();
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
