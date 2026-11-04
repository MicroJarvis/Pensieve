# primitive-contract-v1

Status: **offline candidate** for independent review. Not admitted into
production conditioning tests until frozen.

## Schema id

`primitive-contract-v1` (holdout documents also declare
`spirula.primitive-holdout.v1`).

## Admitted expressions

| Mode | Meaning | Gate |
|---|---|---|
| `power` with `power_bits == 1.0f` | Identity branch | Exact equal bits |
| `power` with `power_bits == ±0.0f` | Positive-normal base | Exact `1.0f` bits |
| `power` otherwise | `exp2(power * log2(x))` using **f32 power_bits** | WGSL-derived enclosure; result interval ⊆ positive normals |
| `fit` | `x / max(fit, x * (1/10000)_f32)` | Division 2.5 ULP; denom in `[min_normal, 2^126]` |

Authoritative `power_bits` / per-backend `*_in_bits` are required. Optional human
`power` floats are accepted only when their f32 pack equals `power_bits`.
Preprimitive native/cpu/gpu input bits must be bit-identical before envelopes.

## Domain

Positive-normal finite bases only. Intermediate log / product / exp ranges
and the final enclosure must stay certifiable; otherwise **UNCLASSIFIED**.
Crossing-zero enclosures (e.g. min-normal squared under the outward pad) are
UNCLASSIFIED — never PASS.

## Non-goals

- Not a waiver of absolute `2e-5` map gates or historical classic/options/boundary misses.
- Not PSNR / wall-time / discrete densify decision equivalence.
- Not a formal proof; Decimal ln/exp padding is diagnostic.
- Not FTZ / subnormal / NaN-power semantics (separate branch tests).

## Citations

- WGSL floating-point accuracy: https://www.w3.org/TR/WGSL/#floating-point-accuracy
- Decimal transcendental rounding: https://docs.python.org/3/library/decimal.html#decimal.Decimal.exp
- Audit context: `docs/phase-5/score-conditioning-arithmetic-audit.md`
