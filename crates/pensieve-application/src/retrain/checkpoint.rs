//! Immutable step files. The SHA-256 trailer covers the run record, step
//! number and all FP32 planes. Step zero is the independent initial asset.
use super::*;
use pensieve_engine::retrain::{AdamState, Plane};

pub(super) fn encode(record: &Record, state: &Checkpoint) -> Result<Vec<u8>, Error> {
    state.validate().map_err(training_error)?;
    delivery::validate_model(&state.model)?;
    let mut bytes = Vec::new();
    bytes.extend(Sha256::digest(serde_json::to_vec(record)?));
    bytes.extend(state.completed.to_le_bytes());
    encode_bake(&state.model, &mut bytes)?;
    let adam = state
        .adam
        .as_ref()
        .ok_or("cannot publish empty optimizer")?;
    for plane in adam
        .first
        .iter()
        .chain(&adam.second)
        .chain(&state.statistics)
    {
        bytes.extend(plane.values.iter().flat_map(|v| v.to_le_bytes()));
    }
    bytes.extend(Sha256::digest(&bytes));
    Ok(bytes)
}

pub(super) fn load(root: &Path, record: &Record, step: u32) -> Result<(Checkpoint, String), Error> {
    let bytes = read(&root.join(format!("step-{step}.bin")))?;
    let n = record.points;
    let k = record.sh_count;
    let model_len = n.checked_mul(4 * (11 + 3 * k)).ok_or("invalid size")?;
    if step == 0
        || step > record.steps
        || n.checked_mul(4 * (37 + 6 * k))
            .and_then(|x| x.checked_add(68))
            != Some(bytes.len())
        || bytes[..32] != Sha256::digest(serde_json::to_vec(record)?)[..]
        || bytes[32..36] != step.to_le_bytes()
        || bytes[bytes.len() - 32..] != Sha256::digest(&bytes[..bytes.len() - 32])[..]
    {
        return Err("invalid checkpoint binding or digest".into());
    }
    let model = decode_bake(&bytes[36..36 + model_len], n, k)?;
    delivery::validate_model(&model)?;
    let mut iter = bytes[36 + model_len..bytes.len() - 32]
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(f32::from_le_bytes);
    let mut plane = |shape: &[usize]| Plane {
        shape: shape.to_vec(),
        values: iter.by_ref().take(shape.iter().product()).collect(),
    };
    let adam = AdamState {
        first: [plane(&[n, 10]), plane(&[n, k, 3]), plane(&[n])],
        second: [plane(&[n, 10]), plane(&[n, 1, 1]), plane(&[n])],
    };
    let statistics = std::array::from_fn(|_| plane(&[n]));
    let state = Checkpoint {
        completed: step,
        model,
        adam: Some(adam),
        statistics,
    };
    state.validate().map_err(training_error)?;
    Ok((state, sha(&bytes)))
}
