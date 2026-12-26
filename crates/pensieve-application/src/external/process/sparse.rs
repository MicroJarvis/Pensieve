//! Fixed #123 protocol, inside the #121 lifetime, deadline and process group boundary.
use super::*;
use pensieve_io::colmap::{Masks, read};
use pensieve_reconstruction::{Scale, ScalePolicy};

fn regular(path: &Path) -> bool {
    fs::symlink_metadata(path).is_ok_and(|m| m.is_file() && m.len() > 0)
}

pub(super) fn solve(
    monitor: &mut Monitor<'_>,
    executable: PathBuf,
    input: PathBuf,
    workspace: tempfile::TempDir,
    probe: &Path,
    work: &Path,
) -> Result<Candidate, Problem> {
    if matches!(monitor.job.source, Source::Tool(..)) {
        colmap::check_build(&executable).map_err(Problem::Colmap)?;
        colmap::check_inputs(&input).map_err(Problem::Colmap)?;
    }
    monitor.stage = Stage::Version;
    monitor.invoke(Command::new(&executable).current_dir(probe).arg("-h"))?;
    let version = monitor
        .version
        .take()
        .filter(|v| v == colmap::BANNER)
        .ok_or(Problem::InvalidVersion)?;
    (monitor.observe)(Event::Version(version.clone()));

    let images = input.join("images");
    let database = work.join("database.db");
    let sparse = work.join("sparse");
    let output = sparse.join("0");
    let command = |name: &str| {
        let mut c = Command::new(&executable);
        c.current_dir(work)
            .arg(name)
            .arg("--database_path")
            .arg(&database);
        c
    };
    monitor.stage = Stage::Extract;
    monitor.invoke(
        command("feature_extractor")
            .arg("--image_path")
            .arg(&images)
            .args([
                "--ImageReader.single_camera",
                "1",
                "--ImageReader.camera_model",
                "PINHOLE",
                "--ImageReader.camera_params",
                "720,720,400,300",
                "--FeatureExtraction.type",
                "SIFT",
                "--FeatureExtraction.use_gpu",
                "0",
                "--FeatureExtraction.num_threads",
                "1",
            ]),
    )?;
    if !regular(&database) {
        return Err(Problem::InvalidOutput);
    }
    (monitor.observe)(Event::Progress(30));

    monitor.stage = Stage::Match;
    monitor.invoke(command("exhaustive_matcher").args([
        "--FeatureMatching.type",
        "SIFT_BRUTEFORCE",
        "--FeatureMatching.use_gpu",
        "0",
        "--FeatureMatching.num_threads",
        "1",
    ]))?;
    if !regular(&database) {
        return Err(Problem::InvalidOutput);
    }
    (monitor.observe)(Event::Progress(60));

    monitor.stage = Stage::Map;
    fs::create_dir(&sparse).map_err(io_problem)?;
    monitor.invoke(
        command("mapper")
            .arg("--image_path")
            .arg(&images)
            .arg("--output_path")
            .arg(&sparse)
            .args([
                "--Mapper.num_threads",
                "1",
                "--Mapper.random_seed",
                "123",
                "--Mapper.multiple_models",
                "0",
                "--Mapper.min_model_size",
                "8",
                "--Mapper.ba_use_gpu",
                "0",
                "--Mapper.ba_refine_focal_length",
                "0",
                "--Mapper.ba_refine_principal_point",
                "0",
                "--Mapper.ba_refine_extra_params",
                "0",
                "--Mapper.init_min_tri_angle",
                "6",
            ]),
    )?;
    monitor.stage = Stage::Output;
    if !regular(&database)
        || !fs::symlink_metadata(&sparse).is_ok_and(|m| m.is_dir())
        || fs::read_dir(&sparse).map_err(io_problem)?.count() != 1
        || !fs::symlink_metadata(&output).is_ok_and(|m| m.is_dir())
    {
        return Err(Problem::InvalidOutput);
    }
    (monitor.observe)(Event::Progress(90));
    monitor.stage = Stage::Import;
    monitor.check()?;
    let model = read(
        &output,
        &input,
        Masks::None,
        colmap::VERSION,
        Scale::Unknown,
        ScalePolicy::AllowUnknown,
    )
    .map_err(|e| Problem::Import(Box::new(e)))?;
    let metrics = colmap::measure(&model).map_err(Problem::Colmap)?;
    monitor.check()?;
    (monitor.observe)(Event::Progress(100));
    Ok(Candidate {
        executable,
        version,
        output,
        reconstruction: Some((model, metrics)),
        _workspace: workspace,
    })
}
