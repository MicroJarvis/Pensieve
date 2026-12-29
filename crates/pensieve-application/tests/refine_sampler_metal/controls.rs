use super::*;
use pensieve_application::dataset::context::Error;

pub fn block(bytes: &[u8], tag: &[u8; 4]) -> usize {
    let mut i = 16;
    while i < bytes.len() - 32 {
        if &bytes[i..i + 4] == tag {
            return i + 12;
        }
        i += 12 + u64::from_le_bytes(bytes[i + 4..i + 12].try_into().unwrap()) as usize;
    }
    panic!("missing tag {tag:?}");
}

pub fn reject(inputs: Inputs<'_>, gate: &mut StepBoundary<'_>, saved: &[u8]) {
    let split = gate.contract().split_step.is_some();
    let mut check = |bad: &[u8], expected: Error| {
        assert_eq!(inputs.restore(gate, bad, 2), Err(expected));
        assert_eq!(inputs.capture(gate).unwrap(), saved);
        println!("REJECT178 {expected:?} unchanged");
    };
    for len in [0, 3, 11, saved.len() / 2, saved.len() - 1] {
        check(&saved[..len], Error::Truncated);
    }
    let mut corrupt = saved.to_vec();
    corrupt[24] ^= 1;
    check(&corrupt, Error::Integrity);
    corrupt.push(1);
    check(&corrupt, Error::Layout);
    let mut alter = |tag: &[u8; 4], offset: isize, bytes: &[u8], expected: Error| {
        let mut bad = saved.to_vec();
        let start = block(&bad, tag).checked_add_signed(offset).unwrap();
        assert_ne!(&bad[start..start + bytes.len()], bytes);
        bad[start..start + bytes.len()].copy_from_slice(bytes);
        let n = bad.len() - 32;
        let digest = Sha256::digest(&bad[..n]);
        bad[n..].copy_from_slice(&digest);
        check(&bad, expected);
    };
    use Rejection::*;
    for (tag, error) in [
        (b"DATA", Dataset),
        (b"VIEW", Dataset),
        (b"RUNS", Branch),
        (b"CONF", Configuration),
        (b"SIZE", Dimensions),
        (b"TYPE", Dtype),
        (b"BBOX", Bounds),
        (b"FILT", Filter),
        (b"SHLV", Degree),
        (b"STEP", Step),
        (b"EPCH", Cursor),
        (b"CURS", Cursor),
        (b"ADAM", AdamCount),
        (b"GENS", Generation),
        (b"PIDS", Identity),
        (b"REFN", Refinement),
        (b"PARN", Identity),
        (b"SEEN", OutOfSync),
        (b"SAMP", OutOfSync),
    ] {
        alter(tag, 0, &[0xfe], error.into());
    }
    alter(b"ENGN", -24, &[9], Version.into());
    alter(b"TRNS", -8, &u64::MAX.to_le_bytes(), Dimensions.into());
    alter(b"COEF", -12, b"TRNS", Error::Layout);
    alter(b"CAMS", 0, &[0xfe], Error::Camera);
    alter(b"SHLV", 16, &[1], Degree.into());
    alter(b"PERM", 0, &u64::MAX.to_le_bytes(), Error::Permutation);
    let start = block(saved, b"PERM");
    alter(b"PERM", 8, &saved[start..start + 8], Error::Permutation);
    let mut swapped = saved[start..start + 16].to_vec();
    swapped.rotate_left(8);
    alter(b"PERM", 0, &swapped, Error::Permutation);
    for offset in [0, 8, 16] {
        alter(b"RNGS", offset, &u64::MAX.to_le_bytes(), Error::Rng);
    }
    alter(b"NATV", 16, &[1], Error::Rng);
    alter(b"HEAD", 0, &[7], Error::Prefetch);
    alter(b"HEAD", 8, &[9], Error::Prefetch);
    alter(
        b"VART",
        0,
        &(-1f32).to_le_bytes(),
        Value(Field::VarianceTransform).into(),
    );
    alter(
        b"TRNS",
        0,
        &f32::NAN.to_le_bytes(),
        Value(Field::Transform).into(),
    );
    alter(
        b"RADI",
        0,
        &(-1f32).to_le_bytes(),
        Value(Field::Radius).into(),
    );
    if split {
        alter(b"MEAT", 0, &1f32.to_le_bytes(), Refinement.into());
        alter(
            b"VISA",
            0,
            &1f32.to_le_bytes(),
            Value(Field::Visibility).into(),
        );
        alter(b"POSO", 0, &(-42f32).to_le_bytes(), Refinement.into());
    }
    assert_eq!(inputs.restore(gate, saved, 0), Err(Error::Prefetch));
    assert_eq!(inputs.capture(gate).unwrap(), saved);
    println!("REJECT178 PrefetchCapacity unchanged");
}
