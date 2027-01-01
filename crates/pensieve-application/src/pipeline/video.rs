use super::Error;
use pensieve_core::Cancellation;
use serde::Deserialize;
use std::{
    ffi::OsStr,
    fs,
    path::{Path, PathBuf},
    time::Duration,
};

pub const DEFAULT_MAX_FRAMES: u32 = 32;
pub const MIN_VIDEO_FRAMES: u32 = 3;
pub const MAX_VIDEO_FRAMES: u32 = 64;
pub const SUPPORTED_VIDEO_EXTENSIONS: &[&str] = &["mp4", "mov", "m4v", "mkv", "webm", "avi"];

const PROBE_TIMEOUT: Duration = Duration::from_secs(30);
const EXTRACT_TIMEOUT: Duration = Duration::from_secs(300);
const MAX_TOOL_OUTPUT_LINES: usize = 512;
const FALLBACK_PASSTHROUGH_CAP: u32 = 512;

#[cfg(unix)]
const DEFAULT_FALLBACK_DIRS: &[&str] = &["/opt/homebrew/bin", "/usr/local/bin"];
#[cfg(not(unix))]
const DEFAULT_FALLBACK_DIRS: &[&str] = &[];

pub fn is_video_path(path: &Path) -> bool {
    path.extension()
        .and_then(|s| s.to_str())
        .is_some_and(|ext| {
            SUPPORTED_VIDEO_EXTENSIONS
                .iter()
                .any(|supported| ext.eq_ignore_ascii_case(supported))
        })
}

pub fn validate_max_frames(max_frames: u32) -> Result<u32, Error> {
    if !(MIN_VIDEO_FRAMES..=MAX_VIDEO_FRAMES).contains(&max_frames) {
        return Err(format!(
            "max_frames must be between {MIN_VIDEO_FRAMES} and {MAX_VIDEO_FRAMES}, got {max_frames} / 视频帧上限必须在 {MIN_VIDEO_FRAMES} 到 {MAX_VIDEO_FRAMES} 之间，当前为 {max_frames}"
        )
        .into());
    }
    Ok(max_frames)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VideoTools {
    pub ffmpeg: PathBuf,
    pub ffprobe: Option<PathBuf>,
}

impl VideoTools {
    pub fn discover() -> Result<Self, Error> {
        let ffmpeg_env = std::env::var_os("PENSIEVE_FFMPEG");
        let ffprobe_env = std::env::var_os("PENSIEVE_FFPROBE");
        let path_env = std::env::var_os("PATH");
        let fallback: Vec<&Path> = DEFAULT_FALLBACK_DIRS.iter().map(Path::new).collect();
        Self::discover_with(
            ffmpeg_env.as_deref(),
            ffprobe_env.as_deref(),
            path_env.as_deref(),
            &fallback,
        )
    }

    pub fn discover_with(
        ffmpeg_env: Option<&OsStr>,
        ffprobe_env: Option<&OsStr>,
        path_env: Option<&OsStr>,
        fallback_dirs: &[&Path],
    ) -> Result<Self, Error> {
        let ffmpeg = resolve_ffmpeg(ffmpeg_env, path_env, fallback_dirs)?;
        let ffprobe = resolve_ffprobe(ffprobe_env, &ffmpeg, path_env, fallback_dirs)?;
        Ok(Self { ffmpeg, ffprobe })
    }
}

fn is_executable_file(path: &Path) -> bool {
    let Ok(meta) = fs::metadata(path) else {
        return false;
    };
    if !meta.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        meta.permissions().mode() & 0o111 != 0
    }
    #[cfg(not(unix))]
    {
        true
    }
}

fn find_in_dirs(name: &str, path_env: Option<&OsStr>, fallback_dirs: &[&Path]) -> Option<PathBuf> {
    if let Some(paths) = path_env {
        for dir in std::env::split_paths(paths) {
            if dir.as_os_str().is_empty() {
                continue;
            }
            let candidate = dir.join(name);
            if is_executable_file(&candidate) {
                return Some(candidate);
            }
        }
    }
    for dir in fallback_dirs {
        let candidate = dir.join(name);
        if is_executable_file(&candidate) {
            return Some(candidate);
        }
    }
    None
}

fn resolve_ffmpeg(
    ffmpeg_env: Option<&OsStr>,
    path_env: Option<&OsStr>,
    fallback_dirs: &[&Path],
) -> Result<PathBuf, Error> {
    if let Some(raw) = ffmpeg_env {
        if raw.is_empty() {
            return Err(
                "PENSIEVE_FFMPEG is set but empty. Install ffmpeg (for example: brew install ffmpeg) or set PENSIEVE_FFMPEG to a valid ffmpeg executable."
                    .into(),
            );
        }
        let path = PathBuf::from(raw);
        if is_executable_file(&path) {
            return Ok(path);
        }
        return Err(format!(
            "PENSIEVE_FFMPEG points to '{}' which does not exist or is not executable. Install ffmpeg or update PENSIEVE_FFMPEG.",
            path.display()
        )
        .into());
    }
    find_in_dirs("ffmpeg", path_env, fallback_dirs).ok_or_else(|| {
        "ffmpeg not found in PATH, /opt/homebrew/bin, or /usr/local/bin. Install ffmpeg (for example: brew install ffmpeg) or set PENSIEVE_FFMPEG to the ffmpeg executable."
            .into()
    })
}

fn resolve_ffprobe(
    ffprobe_env: Option<&OsStr>,
    ffmpeg: &Path,
    path_env: Option<&OsStr>,
    fallback_dirs: &[&Path],
) -> Result<Option<PathBuf>, Error> {
    if let Some(raw) = ffprobe_env {
        if raw.is_empty() {
            return Ok(None);
        }
        let path = PathBuf::from(raw);
        if is_executable_file(&path) {
            return Ok(Some(path));
        }
        return Err(format!(
            "PENSIEVE_FFPROBE points to '{}' which does not exist or is not executable.",
            path.display()
        )
        .into());
    }
    if let Some(dir) = ffmpeg.parent() {
        let sibling = dir.join("ffprobe");
        if is_executable_file(&sibling) {
            return Ok(Some(sibling));
        }
    }
    if let Ok(canon) = ffmpeg.canonicalize()
        && let Some(dir) = canon.parent()
    {
        let sibling = dir.join("ffprobe");
        if is_executable_file(&sibling) {
            return Ok(Some(sibling));
        }
    }
    Ok(find_in_dirs("ffprobe", path_env, fallback_dirs))
}

#[derive(Debug, Default, Clone, Copy, PartialEq)]
struct ProbeInfo {
    duration_secs: Option<f64>,
    nb_frames: Option<u64>,
    source_fps: Option<f64>,
}

impl ProbeInfo {
    fn estimated_frames(self) -> Option<u64> {
        if let Some(n) = self.nb_frames
            && n > 0
        {
            return Some(n);
        }
        if let (Some(duration), Some(fps)) = (self.duration_secs, self.source_fps)
            && duration.is_finite()
            && duration > 0.0
            && fps.is_finite()
            && fps > 0.0
        {
            return Some((duration * fps).round().max(1.0) as u64);
        }
        None
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum SamplingPlan {
    Passthrough { cap: u32 },
    UniformFps { fps: f64, cap: u32 },
}

fn plan_sampling(probe: ProbeInfo, max_frames: u32) -> SamplingPlan {
    let safety_cap = max_frames.saturating_mul(4).max(128);
    if let Some(estimated) = probe.estimated_frames()
        && estimated <= u64::from(max_frames)
    {
        return SamplingPlan::Passthrough { cap: safety_cap };
    }
    if let Some(duration) = probe.duration_secs
        && duration.is_finite()
        && duration > 0.0
    {
        let target_fps = f64::from(max_frames) / duration;
        if let Some(source_fps) = probe.source_fps
            && source_fps.is_finite()
            && source_fps > 0.0
            && target_fps >= source_fps * 0.98
        {
            return SamplingPlan::Passthrough { cap: safety_cap };
        }
        return SamplingPlan::UniformFps {
            fps: target_fps,
            cap: safety_cap,
        };
    }
    SamplingPlan::Passthrough {
        cap: FALLBACK_PASSTHROUGH_CAP.max(max_frames),
    }
}

#[derive(Debug, Deserialize)]
struct FfprobeJson {
    #[serde(default)]
    streams: Vec<FfprobeStream>,
    #[serde(default)]
    format: Option<FfprobeFormat>,
}

#[derive(Debug, Deserialize)]
struct FfprobeStream {
    #[serde(default)]
    duration: Option<String>,
    #[serde(default)]
    nb_frames: Option<String>,
    #[serde(default)]
    avg_frame_rate: Option<String>,
    #[serde(default)]
    r_frame_rate: Option<String>,
}

#[derive(Debug, Deserialize)]
struct FfprobeFormat {
    #[serde(default)]
    duration: Option<String>,
}

fn parse_positive_f64(raw: Option<&str>) -> Option<f64> {
    let val = raw?.trim().parse::<f64>().ok()?;
    (val.is_finite() && val > 0.0).then_some(val)
}

fn parse_positive_u64(raw: Option<&str>) -> Option<u64> {
    let val = raw?.trim().parse::<u64>().ok()?;
    (val > 0).then_some(val)
}

fn parse_rational_fps(raw: Option<&str>) -> Option<f64> {
    let text = raw?.trim();
    if let Some((num, den)) = text.split_once('/') {
        let num = num.trim().parse::<f64>().ok()?;
        let den = den.trim().parse::<f64>().ok()?;
        if den > 0.0 && num > 0.0 && num.is_finite() && den.is_finite() {
            let fps = num / den;
            return (fps.is_finite() && fps > 0.0).then_some(fps);
        }
        None
    } else {
        parse_positive_f64(Some(text))
    }
}

fn parse_ffprobe_json(json_text: &str) -> Result<ProbeInfo, Error> {
    let parsed: FfprobeJson = serde_json::from_str(json_text)
        .map_err(|e| format!("failed to parse ffprobe JSON: {e}"))?;
    let Some(stream) = parsed.streams.first() else {
        return Err("video file contains no video stream".into());
    };
    let nb_frames = parse_positive_u64(stream.nb_frames.as_deref());
    let mut source_fps = parse_rational_fps(stream.avg_frame_rate.as_deref())
        .or_else(|| parse_rational_fps(stream.r_frame_rate.as_deref()));
    let mut duration_secs = parse_positive_f64(stream.duration.as_deref()).or_else(|| {
        parsed
            .format
            .as_ref()
            .and_then(|f| parse_positive_f64(f.duration.as_deref()))
    });
    if duration_secs.is_none()
        && let (Some(frames), Some(fps)) = (nb_frames, source_fps)
    {
        duration_secs = Some(frames as f64 / fps);
    }
    if source_fps.is_none()
        && let (Some(frames), Some(duration)) = (nb_frames, duration_secs)
    {
        source_fps = Some(frames as f64 / duration);
    }
    Ok(ProbeInfo {
        duration_secs,
        nb_frames,
        source_fps,
    })
}

fn parse_ffmpeg_stderr_probe(lines: &[String]) -> ProbeInfo {
    let mut duration_secs = None;
    let mut source_fps = None;
    for line in lines {
        if duration_secs.is_none()
            && let Some(idx) = line.find("Duration:")
        {
            let rest = line[idx + "Duration:".len()..].trim_start();
            let token = rest.split(',').next().unwrap_or("").trim();
            let parts: Vec<&str> = token.split(':').collect();
            if parts.len() == 3
                && let (Ok(h), Ok(m), Ok(s)) = (
                    parts[0].parse::<f64>(),
                    parts[1].parse::<f64>(),
                    parts[2].parse::<f64>(),
                )
            {
                let total = h * 3600.0 + m * 60.0 + s;
                if total.is_finite() && total > 0.0 {
                    duration_secs = Some(total);
                }
            }
        }
        if source_fps.is_none() && line.contains("Video:") {
            for segment in line.split(',') {
                let seg = segment.trim();
                if let Some(num) = seg.strip_suffix(" fps")
                    && let Some(fps) = parse_positive_f64(Some(num))
                {
                    source_fps = Some(fps);
                    break;
                }
            }
        }
    }
    ProbeInfo {
        duration_secs,
        nb_frames: None,
        source_fps,
    }
}

pub struct ExtractedFrames {
    dir: tempfile::TempDir,
    frames: Vec<PathBuf>,
}

impl ExtractedFrames {
    pub fn dir(&self) -> &Path {
        self.dir.path()
    }

    pub fn frames(&self) -> &[PathBuf] {
        &self.frames
    }
}

pub fn extract_video_frames(
    video: &Path,
    max_frames: u32,
    cancel: &Cancellation,
) -> Result<ExtractedFrames, Error> {
    let tools = VideoTools::discover()?;
    extract_video_frames_with_tools(video, max_frames, &tools, None, cancel)
}

pub fn extract_video_frames_in(
    video: &Path,
    max_frames: u32,
    temp_parent: &Path,
    cancel: &Cancellation,
) -> Result<ExtractedFrames, Error> {
    let tools = VideoTools::discover()?;
    extract_video_frames_with_tools(video, max_frames, &tools, Some(temp_parent), cancel)
}

#[cfg(unix)]
pub fn extract_video_frames_with_tools(
    video: &Path,
    max_frames: u32,
    tools: &VideoTools,
    temp_parent: Option<&Path>,
    cancel: &Cancellation,
) -> Result<ExtractedFrames, Error> {
    cancel.check()?;
    let max_frames = validate_max_frames(max_frames)?;
    if !is_video_path(video) {
        return Err(format!(
            "unsupported video format '{}' (supported: .mp4, .mov, .m4v, .mkv, .webm, .avi)",
            video.display()
        )
        .into());
    }
    let meta = fs::metadata(video)
        .map_err(|e| format!("{}: cannot access video file: {e}", video.display()))?;
    if !meta.is_file() {
        return Err(format!("{}: expected a video file", video.display()).into());
    }
    let canonical_video = video
        .canonicalize()
        .map_err(|e| format!("{}: {e}", video.display()))?;

    let mut builder = tempfile::Builder::new();
    builder.prefix("pensieve-video-frames-");
    let dir = match temp_parent {
        Some(parent) => builder.tempdir_in(parent)?,
        None => builder.tempdir()?,
    };

    let probe = probe_video(&canonical_video, tools, cancel)?;
    let plan = plan_sampling(probe, max_frames);

    run_ffmpeg_extract(&canonical_video, dir.path(), &tools.ffmpeg, plan, cancel)?;
    let mut frames = collect_extracted_frames(dir.path())?;

    // If a duration-based fps filter produced fewer than 3 frames (e.g. due to
    // inaccurate container duration metadata), retry once with passthrough so
    // short valid clips still succeed before failing on < 3 frames.
    if frames.len() < MIN_VIDEO_FRAMES as usize && matches!(plan, SamplingPlan::UniformFps { .. }) {
        clear_dir_files(dir.path())?;
        let fallback_plan = SamplingPlan::Passthrough {
            cap: max_frames.saturating_mul(4).max(128),
        };
        run_ffmpeg_extract(
            &canonical_video,
            dir.path(),
            &tools.ffmpeg,
            fallback_plan,
            cancel,
        )?;
        frames = collect_extracted_frames(dir.path())?;
    }

    cancel.check()?;
    if frames.len() < MIN_VIDEO_FRAMES as usize {
        return Err(format!(
            "video '{}' yielded fewer than {} frames (got {}); at least {} frames are required for reconstruction",
            video.display(),
            MIN_VIDEO_FRAMES,
            frames.len(),
            MIN_VIDEO_FRAMES
        )
        .into());
    }
    if frames.len() > max_frames as usize {
        frames = thin_frames_uniformly(frames, max_frames as usize)?;
    }

    Ok(ExtractedFrames { dir, frames })
}

#[cfg(not(unix))]
pub fn extract_video_frames_with_tools(
    _: &Path,
    _: u32,
    _: &VideoTools,
    _: Option<&Path>,
    _: &Cancellation,
) -> Result<ExtractedFrames, Error> {
    Err("video frame extraction requires a Unix process supervisor".into())
}

#[cfg(unix)]
fn probe_video(
    video: &Path,
    tools: &VideoTools,
    cancel: &Cancellation,
) -> Result<ProbeInfo, Error> {
    use std::process::Command;
    cancel.check()?;
    if let Some(ffprobe) = &tools.ffprobe {
        let mut cmd = Command::new(ffprobe);
        cmd.args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=duration,nb_frames,avg_frame_rate,r_frame_rate,width,height:format=duration",
            "-of",
            "json",
        ])
        .arg(video);
        match crate::external::monitor_tool(&mut cmd, PROBE_TIMEOUT, cancel, MAX_TOOL_OUTPUT_LINES)
        {
            Ok(out) => {
                let joined = out.stdout.join("\n");
                return parse_ffprobe_json(&joined);
            }
            Err((problem, out)) => {
                if cancel.is_cancelled() {
                    cancel.check()?;
                }
                return Err(format_tool_failure("ffprobe", video, problem, &out.stderr).into());
            }
        }
    }

    // Safe fallback when ffprobe is not installed: inspect stderr from `ffmpeg -i`.
    let mut cmd = Command::new(&tools.ffmpeg);
    cmd.args(["-hide_banner", "-nostdin", "-i"]).arg(video);
    match crate::external::monitor_tool(&mut cmd, PROBE_TIMEOUT, cancel, MAX_TOOL_OUTPUT_LINES) {
        Ok(out) => Ok(parse_ffmpeg_stderr_probe(&out.stderr)),
        Err((problem, out)) => {
            if cancel.is_cancelled() {
                cancel.check()?;
            }
            // `ffmpeg -i <file>` without an output exits non-zero even on valid inputs.
            let info = parse_ffmpeg_stderr_probe(&out.stderr);
            if info.duration_secs.is_some() || info.source_fps.is_some() {
                Ok(info)
            } else if matches!(problem, crate::external::Problem::Exit { .. }) {
                Ok(ProbeInfo::default())
            } else {
                Err(format_tool_failure("ffmpeg probe", video, problem, &out.stderr).into())
            }
        }
    }
}

#[cfg(unix)]
fn run_ffmpeg_extract(
    video: &Path,
    out_dir: &Path,
    ffmpeg: &Path,
    plan: SamplingPlan,
    cancel: &Cancellation,
) -> Result<(), Error> {
    use std::process::Command;
    cancel.check()?;
    let pattern = out_dir.join("frame_%04d.png");
    let mut cmd = Command::new(ffmpeg);
    cmd.args([
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-y",
        "-autorotate",
        "-i",
    ])
    .arg(video)
    .args(["-map", "0:v:0", "-an", "-sn", "-dn"]);
    match plan {
        SamplingPlan::Passthrough { cap } => {
            cmd.args(["-fps_mode", "passthrough"])
                .args(["-pix_fmt", "rgb24"])
                .args(["-frames:v", &cap.to_string()]);
        }
        SamplingPlan::UniformFps { fps, cap } => {
            let filter = format!("fps={fps:.9}");
            cmd.args(["-vf", &filter])
                .args(["-pix_fmt", "rgb24"])
                .args(["-frames:v", &cap.to_string()]);
        }
    }
    cmd.arg(&pattern);
    match crate::external::monitor_tool(&mut cmd, EXTRACT_TIMEOUT, cancel, MAX_TOOL_OUTPUT_LINES) {
        Ok(_) => Ok(()),
        Err((problem, out)) => {
            if cancel.is_cancelled() {
                cancel.check()?;
            }
            Err(format_tool_failure("ffmpeg", video, problem, &out.stderr).into())
        }
    }
}

#[cfg(unix)]
fn format_tool_failure(
    tool: &str,
    video: &Path,
    problem: crate::external::Problem,
    stderr: &[String],
) -> String {
    let detail = stderr
        .iter()
        .rev()
        .find(|line| !line.trim().is_empty())
        .map(|s| s.trim())
        .unwrap_or("");
    if detail.is_empty() {
        format!("{tool} failed on '{}': {problem:?}", video.display())
    } else {
        format!(
            "{tool} failed on '{}': {problem:?} ({detail})",
            video.display()
        )
    }
}

fn collect_extracted_frames(dir: &Path) -> Result<Vec<PathBuf>, Error> {
    let mut frames = Vec::new();
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if entry.file_type()?.is_file()
            && path
                .extension()
                .and_then(|s| s.to_str())
                .is_some_and(|ext| ext.eq_ignore_ascii_case("png"))
        {
            frames.push(path);
        }
    }
    frames.sort();
    Ok(frames)
}

fn clear_dir_files(dir: &Path) -> Result<(), Error> {
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if entry.file_type()?.is_file() {
            fs::remove_file(path)?;
        }
    }
    Ok(())
}

/// Deterministically select `target` indices uniformly spanning `0..total`,
/// always preserving the first (`0`) and last (`total - 1`) frames.
fn uniform_indices(total: usize, target: usize) -> Vec<usize> {
    assert!(target >= 2 && total >= target);
    (0..target)
        .map(|k| (k * (total - 1) + (target - 1) / 2) / (target - 1))
        .collect()
}

fn thin_frames_uniformly(frames: Vec<PathBuf>, target: usize) -> Result<Vec<PathBuf>, Error> {
    let keep = uniform_indices(frames.len(), target);
    let mut keep_flags = vec![false; frames.len()];
    for idx in keep {
        keep_flags[idx] = true;
    }
    let mut retained = Vec::with_capacity(target);
    for (idx, path) in frames.into_iter().enumerate() {
        if keep_flags[idx] {
            retained.push(path);
        } else {
            fs::remove_file(path)?;
        }
    }
    Ok(retained)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn supported_video_extensions_are_case_insensitive() {
        for name in [
            "clip.mp4",
            "clip.MP4",
            "clip.mov",
            "clip.MOV",
            "clip.m4v",
            "clip.M4V",
            "clip.mkv",
            "clip.MKV",
            "clip.webm",
            "clip.WEBM",
            "clip.avi",
            "clip.AVI",
        ] {
            assert!(is_video_path(Path::new(name)), "{name}");
        }
        for name in [
            "scene.ply",
            "scene.sog",
            "job.json",
            "notes.txt",
            "photo.png",
            "folder",
        ] {
            assert!(!is_video_path(Path::new(name)), "{name}");
        }
    }

    #[test]
    fn uniform_indices_span_head_to_tail_strictly() {
        let idx = uniform_indices(100, 10);
        assert_eq!(idx.len(), 10);
        assert_eq!(idx[0], 0);
        assert_eq!(idx[9], 99);
        assert!(idx.windows(2).all(|w| w[0] < w[1]));

        let two = uniform_indices(50, 2);
        assert_eq!(two, vec![0, 49]);
    }

    #[test]
    fn plan_sampling_avoids_upsampling_short_clips_and_spans_long_clips() {
        let short = ProbeInfo {
            duration_secs: Some(0.5),
            nb_frames: Some(15),
            source_fps: Some(30.0),
        };
        assert!(matches!(
            plan_sampling(short, 32),
            SamplingPlan::Passthrough { .. }
        ));

        let long = ProbeInfo {
            duration_secs: Some(10.0),
            nb_frames: Some(300),
            source_fps: Some(30.0),
        };
        match plan_sampling(long, 20) {
            SamplingPlan::UniformFps { fps, .. } => assert!((fps - 2.0).abs() < 1e-9),
            other => panic!("expected UniformFps, got {other:?}"),
        }
    }

    #[test]
    fn frame_limit_rejects_out_of_range_values_with_bilingual_reason() {
        let error = validate_max_frames(65).unwrap_err().to_string();
        assert!(error.contains("max_frames must be between 3 and 64"));
        assert!(error.contains("视频帧上限必须在 3 到 64 之间"));
        assert!(validate_max_frames(2).is_err());
        assert_eq!(validate_max_frames(3).unwrap(), 3);
        assert_eq!(validate_max_frames(64).unwrap(), 64);
    }

    #[test]
    fn parse_ffprobe_and_ffmpeg_stderr_metadata() {
        let json = r#"{
            "streams": [{"duration": "6.000000", "nb_frames": "180", "avg_frame_rate": "30/1"}],
            "format": {"duration": "6.000000"}
        }"#;
        let info = parse_ffprobe_json(json).unwrap();
        assert_eq!(info.duration_secs, Some(6.0));
        assert_eq!(info.nb_frames, Some(180));
        assert_eq!(info.source_fps, Some(30.0));

        let lines = vec![
            "  Duration: 00:01:05.50, start: 0.000000, bitrate: 1234 kb/s".to_owned(),
            "  Stream #0:0: Video: h264, yuv420p, 1920x1080, 29.97 fps, 29.97 tbr".to_owned(),
        ];
        let fallback = parse_ffmpeg_stderr_probe(&lines);
        assert!((fallback.duration_secs.unwrap() - 65.5).abs() < 1e-6);
        assert!((fallback.source_fps.unwrap() - 29.97).abs() < 1e-6);
    }
}
