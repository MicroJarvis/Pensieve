// Calls the entire unmodified archived EngineLoss.cpp compilation unit.
// No copied scale resolver algorithm; linker dead-strips unrelated engine code.
#include <engine/EngineInternal.h>
#include <cstdint>
#include <cstdio>
#include <utility>

int main() {
  std::puts("{\"scope\":\"original_engine_resolve_num_loss_scales\",\"cases\":[");
  bool first = true;
  for (int explicit_scales : {1, 2, 4})
    for (int threshold : {-1, 0, 1, 2, 1920})
      for (auto hw : {std::pair<int64_t, int64_t>{1, 1}, {64, 48},
                      {1919, 3000}, {1920, 3000}, {3839, 5000}, {3840, 5000},
                      {7679, 10000}, {7680, 10000}, {15360, 16000}}) {
        std::printf(
            "%s{\"explicit_scales\":%d,\"min_pixels\":%d,\"height\":%lld,"
            "\"width\":%lld,\"actual_scales\":%d}",
            first ? "" : ",\n", explicit_scales, threshold,
            (long long)hw.first, (long long)hw.second,
            engine_resolve_num_loss_scales(explicit_scales, threshold, hw.first,
                                          hw.second));
        first = false;
      }
  std::puts("\n]}");
}
