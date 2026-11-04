# Score-conditioning primitive accuracy (offline)

Versioned offline checker for **`primitive-contract-v1`**.

This tool does **not** change production conditioning math, absolute `2e-5`
gates, registry/Naga, or discrete refinement decisions. It does **not**
complete S07 / P5-F02.

## What it proves (narrow)

For **positive-normal** scalar bases, a power or fit result may:

- match the exact `power==1` identity / `power==0 → 1` branch bits, or
- lie inside a WGSL-derived enclosure built from directed Decimal arithmetic
  (log2 / mul brackets / exp2 / division accuracy from
  [WGSL floating-point accuracy](https://www.w3.org/TR/WGSL/#floating-point-accuracy);
  snapshot SHA-256 `fb2dba9e6c07884a60aa78424b561c5ed9c6997810edd1da37d6a08ae68623b4`).

## Prerequisites

- Exact pre-primitive input bits and discrete branch/order identity must be
  established separately (quantile rank, clip, FTZ policy are out of scope).
- Unknown strategy divergences cannot be validated by a primitive envelope.

## Exclusions → UNCLASSIFIED or REJECT (never PASS)

Subnormal / zero / negative / nonfinite / overflow, result or intermediate
intervals that leave the positive-normal finite domain (including
min-normal² zero-crossing enclosures), and malformed schema.

## Dual reporting

`check-holdout` always prints:

1. **strict abs 2e-5** native↔CPU/GPU miss counts (evidence retained), and
2. **primitive** PASS/FAIL/UNCLASSIFIED/REJECT tallies.

A primitive PASS does **not** clear absolute-gate misses.

## Run

```bash
cd tools/score-conditioning-accuracy
python3 -m score_cond_accuracy.cli check-holdout
python3 -m unittest discover -s tests -v
```

Stdlib only (`decimal`, `json`, `struct`, `unittest`). No runtime Python in
the training crate; no C++/Metal dependency for the checker itself.

## Holdout

`fixtures/holdout-2560.json` — 16 powers × 128 + 4 fit × 128 = 2560 points
with per-backend input bits + native/CPU/GPU outputs. **Actual LCG seed**
`0x51eeda12` (=1374607890). Original external capture JSON mislabeled
`raw_capture_reported_seed=1374603794`; that label is preserved as metadata
only — point arrays are unchanged and LCG-replay verified. `power_bits` is
authoritative. Error constants were **not** fitted to this sample.

## CLI exits

| Code | Meaning |
|---|---|
| 0 | schema ok and every classification PASS |
| 1 | FAIL/REJECT present |
| 2 | schema/load error |
| 3 | incomplete (any UNCLASSIFIED / not all PASS) |
