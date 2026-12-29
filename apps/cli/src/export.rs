use super::*;
use pensieve_engine::PackedGaussians;

pub(super) fn export(
    path: &Path,
    run: u64,
    step: u32,
    output: &Path,
    sog_version: u32,
    viewer: &BrushViewer,
) -> Result<Value, Error> {
    let p = Project::open_read_only(path).map_err(storage)?;
    let pos = p
        .checkpoint_position(&run.to_string(), step)
        .map_err(storage)?;
    let points = p.gaussian_asset(pos.version).map_err(storage)?.points;
    let model = points.parameters();
    let cancel = Cancellation::default();
    let dest = std::path::absolute(output).map_err(invalid)?;
    let parent = dest
        .parent()
        .ok_or_else(|| invalid("missing output parent"))?
        .canonicalize()
        .map_err(invalid)?;
    if parent.starts_with(path.canonicalize().map_err(invalid)?)
        || parent.starts_with(
            path.with_extension("pensieve.generations")
                .canonicalize()
                .map_err(invalid)?,
        )
    {
        return Err(invalid("export outside the project"));
    }
    let stage = tempfile::tempdir_in(parent).map_err(invalid)?;
    let ply = stage.path().join("model.ply");
    let sog = stage.path().join("model.sog");
    viewer
        .export_asset(&points, pos.version, &ply, Default::default(), &cancel)
        .map_err(invalid)?;
    let options = pensieve_io::sog::SogWriteOptions {
        version: sog_version.try_into().map_err(invalid)?,
    };
    pensieve_io::sog::write_noclobber(&sog, model, options, &cancel).map_err(invalid)?;
    let a = pensieve_io::ply::read(&fs::read(ply).map_err(invalid)?, &BrushPly).map_err(invalid)?;
    let b = pensieve_io::sog::read(&sog).map_err(invalid)?;
    let report = json!({"position":pos,"source":stats(model),"ply":compare(model,&a)?,"sog":compare(model,&b.model)?,"format":format!("{:?}",b.version)});
    // V3's 24-bit exponential map can exceed the 1.2 degree contract
    // for near-identity rotations. Never commit that pair as successful.
    if report["sog"]["max_error"]["rotation_degrees"]
        .as_f64()
        .is_none_or(|e| e > 1.2)
    {
        return Err(("sog_rotation", report.to_string()));
    }
    p.publish_exports(stage, &dest).map_err(storage)?;
    Ok(report)
}
fn stats(m: &PackedGaussians) -> Value {
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    for v in m.transforms().as_chunks::<10>().0.iter() {
        for i in 0..3 {
            lo[i] = lo[i].min(v[i]);
            hi[i] = hi[i].max(v[i]);
        }
    }
    json!({"points":m.len(),"sh":m.sh_count(),"min":lo,"max":hi})
}
fn compare(source: &PackedGaussians, actual: &PackedGaussians) -> Result<Value, Error> {
    if source.len() != actual.len() || source.sh_count() != actual.sh_count() {
        return Err(invalid("export shape"));
    }
    let mut xyz = [0_f32; 3];
    let mut scale = 0_f32;
    let mut degrees = 0_f64;
    let dot = |a: &[f32], b: &[f32]| {
        a.iter()
            .zip(b)
            .map(|(&x, &y)| f64::from(x) * f64::from(y))
            .sum::<f64>()
    };
    for (a, b) in source
        .transforms()
        .as_chunks::<10>()
        .0
        .iter()
        .zip(actual.transforms().as_chunks::<10>().0.iter())
    {
        for i in 0..3 {
            xyz[i] = xyz[i].max((a[i] - b[i]).abs());
            scale = scale.max((a[i + 7] - b[i + 7]).abs());
        }
        let (u, v) = (&a[3..7], &b[3..7]);
        let cos = dot(u, v).abs() / (dot(u, u) * dot(v, v)).sqrt();
        if !cos.is_finite() {
            return Err(invalid("export rotation"));
        }
        degrees = degrees.max(2. * cos.min(1.).acos().to_degrees());
    }
    let error = |a: &[f32], b: &[f32], f: fn(f32) -> f32| {
        a.iter()
            .zip(b)
            .map(|(&x, &y)| (f(x) - f(y)).abs())
            .fold(0_f32, f32::max)
    };
    let sh = error(source.sh(), actual.sh(), |x| x);
    let opacity = error(source.opacity_logits(), actual.opacity_logits(), |x| {
        1. / (1. + (-x).exp())
    });
    let linear = |dc: f32| {
        let v = 0.5 + dc / (4. * std::f32::consts::PI).sqrt();
        if v <= 0.04045 {
            v / 12.92
        } else {
            ((v + 0.055) / 1.055).powf(2.4)
        }
    };
    let width = source.sh_count() * 3;
    let dc = source
        .sh()
        .chunks_exact(width)
        .zip(actual.sh().chunks_exact(width))
        .map(|(a, b)| error(&a[..3], &b[..3], linear))
        .fold(0_f32, f32::max);
    let mut result = stats(actual);
    result["max_error"] = json!({"xyz":xyz,"rotation_degrees":degrees,"log_scale":scale,"sh":sh,"opacity":opacity,"dc_linear":dc});
    Ok(result)
}
