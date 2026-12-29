use super::*;
use pensieve_application::dataset::context::Error;

fn offset(bytes: &[u8], tag: &[u8; 4]) -> usize {
    let mut i = 16;
    while i < bytes.len() - 32 {
        if &bytes[i..i + 4] == tag {
            return i + 12;
        }
        i += 12 + u64::from_le_bytes(bytes[i + 4..i + 12].try_into().unwrap()) as usize;
    }
    panic!("missing block {tag:?}");
}

pub fn matrix(gpu: &Gpu, gate: &mut StepBoundary<'_>, inputs: Inputs<'_>, saved: &[u8]) {
    use Rejection::*;
    let s = gate.capture().unwrap();
    let report = gate.last_report().unwrap();
    let before = ledger(gpu);
    let unchanged = |gate: &StepBoundary<'_>, name: &str, expected: Error| {
        assert_eq!(inputs.capture(gate).unwrap(), saved);
        assert_eq!(gate.last_report().unwrap(), report);
        assert_eq!(ledger(gpu), before);
        println!("REJECT177 {name} {expected:?} unchanged ledger={before:?}");
    };
    let mut reject = |name: &str, bytes: &[u8], expected: Error| {
        assert_eq!(inputs.restore(gate, bytes, 2), Err(expected), "{name}");
        unchanged(gate, name, expected);
    };
    reject("truncated", &saved[..saved.len() - 1], Error::Truncated);
    let mut bad = saved.to_vec();
    bad[offset(saved, b"MEAC")] ^= 1;
    reject("damage", &bad, Error::Integrity);
    let mut mutations = vec![];
    let mut alter = |name: &str, tag: &[u8; 4], delta: isize, value: &[u8], expected: Rejection| {
        let mut bad = saved.to_vec();
        let i = offset(saved, tag).checked_add_signed(delta).unwrap();
        assert_ne!(&bad[i..i + value.len()], value, "{name}");
        bad[i..i + value.len()].copy_from_slice(value);
        mutations.push((name.to_owned(), bad, expected));
    };
    alter("version", b"ENGN", -24, &2u32.to_le_bytes(), Version);
    alter("dtype", b"TYPE", 0, &[1], Dtype);
    alter("dataset", b"DATA", 0, &[0; 32], Dataset);
    alter("lineage", b"RUNS", 29, &[0; 32], Branch);
    alter("degree", b"SHLV", 0, &2u64.to_le_bytes(), Degree);
    alter("count", b"SIZE", 0, &7u64.to_le_bytes(), Dimensions);
    alter("cursor", b"CURS", 0, &0u64.to_le_bytes(), Cursor);
    alter("topology", b"GENS", 0, &9u64.to_le_bytes(), Generation);
    alter("highwater", b"GENS", 16, &0u64.to_le_bytes(), Identity);
    let start = offset(saved, b"PIDS");
    alter("duplicate", b"PIDS", 8, &saved[start..start + 8], Identity);
    let mut order = saved[start..start + 16].to_vec();
    order.rotate_left(8);
    alter("order", b"PIDS", 0, &order, Identity);
    for id in [0, u64::MAX] {
        alter(&format!("id-{id}"), b"PIDS", 0, &id.to_le_bytes(), Identity);
    }
    for value in [0, STEPS + 1, i32::MAX as u32 + 1, u32::MAX] {
        alter(
            &format!("step-{value}"),
            b"STEP",
            0,
            &value.to_le_bytes(),
            Step,
        );
        alter(
            &format!("updates-{value}"),
            b"ADAM",
            0,
            &value.to_le_bytes(),
            AdamCount,
        );
    }
    alter("wrong-updates", b"ADAM", 0, &3u32.to_le_bytes(), AdamCount);
    for (i, rate) in [0., -1., f64::NAN, f64::INFINITY, f64::MAX, 1e-300, -0.]
        .into_iter()
        .enumerate()
    {
        alter(
            &format!("rate-{i}"),
            b"CONF",
            i as isize * 8,
            &rate.to_le_bytes(),
            Configuration,
        );
    }
    alter("duration", b"CONF", 56, &0u32.to_le_bytes(), Configuration);
    for (tag, field) in [
        (b"TRNS", Field::Transform),
        (b"COEF", Field::Sh),
        (b"OPAC", Field::Opacity),
        (b"MEAT", Field::MeanTransform),
        (b"MEAC", Field::MeanSh),
        (b"MEAO", Field::MeanOpacity),
        (b"VART", Field::VarianceTransform),
        (b"VARC", Field::VarianceSh),
        (b"VARO", Field::VarianceOpacity),
    ] {
        alter(
            &format!("{field:?}-size"),
            tag,
            -8,
            &0u64.to_le_bytes(),
            Dimensions,
        );
        for value in [f32::NAN, f32::INFINITY] {
            alter(
                &format!("{field:?}-{value}"),
                tag,
                0,
                &value.to_le_bytes(),
                Value(field),
            );
        }
        if tag.starts_with(b"VAR") {
            alter(
                &format!("{field:?}-negative"),
                tag,
                0,
                &(-1f32).to_le_bytes(),
                Value(field),
            );
        }
    }
    let expanded = std::mem::size_of_val(s.model.sh()) as u64;
    alter(
        "expanded-variance",
        b"VARC",
        -8,
        &expanded.to_le_bytes(),
        Dimensions,
    );
    alter("loss", b"LOSS", 0, &f32::NAN.to_le_bytes(), OutOfSync);
    if s.manifest.split_parent.is_some() {
        alter("child-reset", b"VARC", 0, &1f32.to_le_bytes(), Refinement);
        alter("history", b"POSO", 0, &42f32.to_le_bytes(), Refinement);
    }
    // Batch recompute PCTX digests. Every semantic rejection must
    // reach its intended validator, never short circuit at the checksum.
    let end = saved.len() - 32;
    let hashes = trace::hashes(mutations.iter().map(|(_, b, _)| &b[..end]));
    for ((name, mut bad, expected), hash) in mutations.into_iter().zip(hashes) {
        for (i, b) in bad[end..].iter_mut().enumerate() {
            *b = u8::from_str_radix(&hash[2 * i..2 * i + 2], 16).unwrap();
        }
        reject(&name, &bad, expected.into());
    }
    // Byte length alone cannot distinguish [N] from [N,1,1].
    for (name, shape) in [
        ("variance-rank", vec![s.model.len()]),
        ("variance-axes", vec![1, s.model.len(), 1]),
    ] {
        let mut bad = s.clone();
        bad.adam.second[1].shape = shape;
        assert_eq!(
            gate.restore(bad, report, gate.split_history(), None),
            Err(Dimensions)
        );
        unchanged(gate, name, Dimensions.into());
    }
    let mut bad = report;
    bad.rates.position = bad.rates.position.next_up();
    assert_eq!(
        gate.restore(s, bad, gate.split_history(), None),
        Err(OutOfSync)
    );
    unchanged(gate, "applied-rate", OutOfSync.into());
    // Permit the temporary statistics allocation, then fail model staging.
    let available = gpu.ledger().budget().bytes() - before[2] - before[3];
    let pressure = gpu.ledger().reserve(available - 64).unwrap();
    let result = inputs.restore(gate, saved, 2);
    drop(pressure);
    assert_eq!(result, Err(Upload.into()));
    unchanged(gate, "gpu-budget", Upload.into());
}

// Independent positive probe after the terminal-step comparisons. A numeric
// equality test would accept a canonicalized +0 in any of these nine lanes.
pub fn signed_zero(gate: &mut StepBoundary<'_>, inputs: Inputs<'_>, saved: &[u8]) {
    let mut bytes = saved.to_vec();
    for tag in [
        b"TRNS", b"COEF", b"OPAC", b"MEAT", b"MEAC", b"MEAO", b"VART", b"VARC", b"VARO",
    ] {
        let i = offset(saved, tag);
        bytes[i..i + 4].copy_from_slice(&(-0f32).to_le_bytes());
    }
    let end = bytes.len() - 32;
    let hash = trace::hashes([&bytes[..end]]).pop().unwrap();
    for (i, b) in bytes[end..].iter_mut().enumerate() {
        *b = u8::from_str_radix(&hash[2 * i..2 * i + 2], 16).unwrap();
    }
    inputs.restore(gate, &bytes, 2).unwrap();
    assert_eq!(inputs.capture(gate).unwrap(), bytes);
    inputs.restore(gate, saved, 2).unwrap();
    assert_eq!(inputs.capture(gate).unwrap(), saved);
    println!("SIGNED177 negative_zero=9 exact=true original_restored=true");
}
