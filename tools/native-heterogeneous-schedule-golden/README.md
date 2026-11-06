# Pinned heterogeneous uniform schedule observer

This offline development tool freshly compiles **unmodified** pinned
`DataManager.cpp` and calls actual `next_train_step` in CPU cache mode with no
validation draws. It reuses the existing batch observer's media/config setup,
not a copy of the schedule algorithm. Rust never invokes C++ or this tool at runtime.

```sh
SPIRULA_REFERENCE_REPO=<pinned-checkout> MOLTENVK_DIR=<static-moltenvk-root> \
python3 tools/native-heterogeneous-schedule-golden/build.py \
  --root <fresh-external-root> --compile-build <retained-exact-source-build> \
  --portable-capture <verified-native-batch-schedule-capture> \
  --out <candidate-json>
```

The root must be fresh and outside both repositories. The reference HEAD must
be `9a24f09927944a795e7ba1bd8243a625bf419479`, with no tracked modifications.
Every archived source is compared to the compile database's original source.
Standalone portable objects may have been cleaned: the portable capture's
archive is checked against its recorded SHA-256, then **each archive member**
is checked against the recorded object SHA-256. Its old `native.o` is replaced
by a freshly compiled pinned DataManager object. The observer, commands, full
origin provenance, compiler/header identities, linked libraries and new binary
hashes are retained. This inherits the origin capture's broader backend build
assumptions; it does not independently establish full S00 GPU provenance.

Twenty-one cases cover 2/4/5/7/33/129/257 shape groups, B2/B4/B7, two seeds and
three epochs, recording ordered sub-batches and every consumed image ID. Full
chunks, equal-length tails, first-fit packing and shuffled mixed steps are all
observed. Another 80 cases sort non-arithmetic vector-containing fragments with
the exact same length comparator as DataManager. They record both `std::sort`
and `make_heap` + `sort_heap` permutations at lengths 0–5, 23/24/25,
127/128/129, 257 and 1,025, including equal/ascending/descending/zigzag/random
weights. This proves the Apple libc++ tie profile, rather than assuming Rust's
unstable sort produces the same equal-key order.

The private Rust tail sort is adapted from the recorded libc++ non-arithmetic
algorithms, with bounded cancellation checks and no new public sorting API.
Its LLVM license is retained next to the module. The sampling profile is
explicitly the captured Apple libc++ behavior on every Rust host, not an
assertion that all C++ standard libraries shuffle or sort ties identically.
