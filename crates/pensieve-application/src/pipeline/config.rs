use super::{Error, TrainingConfig, check_format, video};
use serde::{
    Deserialize, Deserializer, Serialize, Serializer,
    de::{MapAccess, SeqAccess, Visitor, value::MapAccessDeserializer},
};
use serde_json::value::RawValue;
use std::{
    fmt,
    fs::File,
    io::Read,
    path::{Path, PathBuf},
};

const MAX_CONFIG_BYTES: usize = 16 * 1024 * 1024;
const MAX_JOBS: usize = 4096;

/// Standard real photo/video 3DGS training quality presets shared between
/// Studio UI and the photo pipeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrainingQualityPreset {
    /// Fast preview / rapid iteration (`1,000` steps).
    Fast,
    /// Balanced quality and runtime (`3,000` steps).
    Balanced,
    /// High-detail quality reconstruction (`7,000` steps).
    Quality,
}

impl TrainingQualityPreset {
    pub const ALL: [Self; 3] = [Self::Fast, Self::Balanced, Self::Quality];

    pub const fn steps(self) -> u32 {
        match self {
            Self::Fast => 1_000,
            Self::Balanced => 3_000,
            Self::Quality => 7_000,
        }
    }

    pub const fn from_steps(steps: u32) -> Option<Self> {
        match steps {
            1_000 => Some(Self::Fast),
            3_000 => Some(Self::Balanced),
            7_000 => Some(Self::Quality),
            _ => None,
        }
    }

    pub const fn i18n_key(self) -> &'static str {
        match self {
            Self::Fast => "photos.preset.fast",
            Self::Balanced => "photos.preset.balanced",
            Self::Quality => "photos.preset.quality",
        }
    }

    pub const fn tooltip_key(self) -> &'static str {
        match self {
            Self::Fast => "photos.preset.fast_hint",
            Self::Balanced => "photos.preset.balanced_hint",
            Self::Quality => "photos.preset.quality_hint",
        }
    }
}

fn check_size(bytes: &[u8]) -> Result<(), Error> {
    if bytes.len() > MAX_CONFIG_BYTES {
        return Err("configuration exceeds 16 MiB".into());
    }
    Ok(())
}

/// Cap the read itself, including files that grow between open and EOF.
pub fn read_config(path: &Path) -> Result<Vec<u8>, Error> {
    let mut bytes = Vec::new();
    File::open(path)?
        .take(MAX_CONFIG_BYTES as u64 + 1)
        .read_to_end(&mut bytes)?;
    check_size(&bytes)?;
    Ok(bytes)
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(remote = "Self", deny_unknown_fields)]
pub struct JobConfig {
    pub photos: PathBuf,
    pub output_dir: PathBuf,
    pub steps: u32,
    #[serde(default)]
    pub export_path: Option<PathBuf>,
    /// Optional SOG destination. Supplying this with no `export_path` makes a
    /// SOG-only job. Supplying both writes both formats from one snapshot.
    #[serde(default, alias = "export_sog", alias = "export_sog_path")]
    pub sog_path: Option<PathBuf>,
    /// SOG wire version. Version 3 is the default and supports SH degree 4.
    #[serde(default)]
    pub sog_version: Option<u32>,
    /// An external controller may touch this file to cancel one queue entry.
    #[serde(default)]
    pub cancel_file: Option<PathBuf>,
    /// Maximum number of uniformly sampled frames when `photos` points to a
    /// video file. Defaults to 32 and must be in 3..=64.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_frames: Option<u32>,
}

impl JobConfig {
    pub fn destination(&self) -> PathBuf {
        self.ply_destination()
            .or_else(|| self.sog_destination())
            .unwrap_or_else(|| self.output_dir.join("model.ply"))
    }

    pub fn ply_destination(&self) -> Option<PathBuf> {
        if self.sog_path.is_some() && self.export_path.is_none() {
            None
        } else {
            Some(
                self.output_dir.join(
                    self.export_path
                        .as_deref()
                        .filter(|p| !p.as_os_str().is_empty())
                        .unwrap_or(Path::new("model.ply")),
                ),
            )
        }
    }

    pub fn sog_destination(&self) -> Option<PathBuf> {
        self.sog_path
            .as_deref()
            .filter(|p| !p.as_os_str().is_empty())
            .map(|p| self.output_dir.join(p))
    }

    pub fn sog_version(&self) -> Result<pensieve_io::sog::SogVersion, Error> {
        self.sog_version
            .unwrap_or(pensieve_io::sog::CURRENT_VERSION)
            .try_into()
            .map_err(|e| format!("sog_version: {e}").into())
    }

    pub fn max_frames(&self) -> Result<u32, Error> {
        video::validate_max_frames(self.max_frames.unwrap_or(video::DEFAULT_MAX_FRAMES))
    }

    pub fn validate(&self) -> Result<TrainingConfig, Error> {
        let config = TrainingConfig {
            max_steps: self.steps,
            ..Default::default()
        };
        config.validate().map_err(|e| format!("steps: {e:?}"))?;
        self.max_frames()?;
        if self.output_dir.as_os_str().is_empty() || self.photos.as_os_str().is_empty() {
            return Err("photos and output_dir are required".into());
        }
        if let Some(path) = self.ply_destination() {
            check_format(&path)?;
        }
        if let Some(path) = self.sog_destination() {
            if !path
                .extension()
                .is_some_and(|s| s.eq_ignore_ascii_case("sog"))
            {
                return Err("sog_path must end in .sog".into());
            }
            self.sog_version()?;
        }
        if self.ply_destination().is_none() && self.sog_destination().is_none() {
            return Err("at least one export path is required".into());
        }
        Ok(config)
    }
}

// A normal derived struct accepts positional sequences as well as maps. Keep
// serde's generated field and duplicate-key checks, but only enter via a map.
// This covers direct JobConfig deserialization, including Studio file drops.
impl Serialize for JobConfig {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        Self::serialize(self, serializer)
    }
}

impl<'de> Deserialize<'de> for JobConfig {
    fn deserialize<D: Deserializer<'de>>(de: D) -> Result<Self, D::Error> {
        struct Object;
        impl<'de> Visitor<'de> for Object {
            type Value = JobConfig;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a job JSON object")
            }

            fn visit_map<M: MapAccess<'de>>(self, map: M) -> Result<JobConfig, M::Error> {
                JobConfig::deserialize(MapAccessDeserializer::new(map))
            }
        }
        de.deserialize_map(Object)
    }
}

/// The pinned serde_json RawValue scanner validates JSON syntax with an
/// iterative delimiter stack. It borrows each token range without converting
/// numbers to f64 or recursively decoding values. No jobs run until the
/// entire envelope (including the end of input) has passed this check.
#[derive(Debug, Serialize)]
pub struct BatchConfig<'a> {
    pub(super) jobs: Vec<&'a RawValue>,
}

impl<'a> BatchConfig<'a> {
    pub fn single(bytes: &'a [u8]) -> Result<Self, Error> {
        check_size(bytes)?;
        Ok(Self {
            jobs: vec![serde_json::from_slice(bytes)?],
        })
    }

    pub fn parse(bytes: &'a [u8]) -> Result<Self, Error> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Envelope<'a> {
            #[serde(borrow, deserialize_with = "job_slices")]
            jobs: Vec<&'a RawValue>,
        }
        check_size(bytes)?;
        if !bytes.trim_ascii_start().starts_with(b"{") {
            return Err("expected a batch JSON object".into());
        }
        let Envelope { jobs } = serde_json::from_slice(bytes)?;
        Ok(Self { jobs })
    }
}

fn job_slices<'de, D: Deserializer<'de>>(de: D) -> Result<Vec<&'de RawValue>, D::Error> {
    struct Jobs;
    impl<'de> Visitor<'de> for Jobs {
        type Value = Vec<&'de RawValue>;

        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("an array of jobs")
        }

        fn visit_seq<S: SeqAccess<'de>>(self, mut seq: S) -> Result<Self::Value, S::Error> {
            let mut jobs = Vec::new();
            while let Some(raw) = seq.next_element()? {
                if jobs.len() == MAX_JOBS {
                    return Err(serde::de::Error::custom("batch exceeds 4096 jobs"));
                }
                jobs.push(raw);
            }
            Ok(jobs)
        }
    }
    de.deserialize_seq(Jobs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::{Stage, Status, run_queue};

    #[test]
    fn lexical_boundaries_survive_out_of_range_numbers_and_deep_arrays() {
        let job = r#"{"photos":"q\",}]","output_dir":"o","steps":2}"#;
        let overflow = job.replace(":2", ":1e400");
        let deep = format!("{}1{}", "[".repeat(135), "]".repeat(135));
        for bad in [
            overflow,
            deep,
            job.replace(":2", ":false"),
            job.replace(":2", ":0,\"steps\":2"),
        ] {
            let input = format!(r#"{{"j\u006fbs":[{job}, {bad}, {job}]}}"#);
            let batch = BatchConfig::parse(input.as_bytes()).unwrap();
            let raw: Vec<_> = batch.jobs.iter().map(|s| s.get()).collect();
            assert_eq!(raw, [job, bad.as_str(), job]);
            assert!(serde_json::from_str::<JobConfig>(raw[0]).is_ok());
            assert!(serde_json::from_str::<JobConfig>(raw[1]).is_err());
            assert!(serde_json::from_str::<JobConfig>(raw[2]).is_ok());
        }
    }

    #[test]
    fn reject_arrays_and_scalars_before_gpu_or_path_access() {
        for value in [
            r#"["p","o",1,"model.ply",null]"#,
            "false",
            "0",
            "null",
            r#""string""#,
        ] {
            assert!(serde_json::from_str::<JobConfig>(value).is_err());
            let report = run_queue(BatchConfig::single(value.as_bytes()).unwrap()).unwrap();
            assert_eq!(report.exit_code, 1);
            let failure = &report.jobs[0].report;
            assert_eq!(failure.status, Status::Failed);
            assert_eq!(failure.stage, Stage::Config);
            assert!(failure.reason.as_ref().unwrap().contains("job JSON object"));
            assert!(failure.solver.is_none() && failure.version.is_none());
        }
    }

    #[test]
    fn invalid_envelope_and_resource_limits_reject_the_whole_batch() {
        for input in [
            r#"[[{}]]"#,
            r#"{"jobs":{}}"#,
            r#"{"jobs":[{},]}"#,
            r#"{"jobs":[{},{"steps":1e}]}"#,
            r#"{"jobs":[{},[1,]]}"#,
            r#"{"jobs":[{},{"steps":1}"#,
            r#"{"jobs":[{}]} trailing"#,
            r#"{"jobs":[{}],"other":1}"#,
            r#"{"jobs":[{}],"jobs":[{}]}"#,
        ] {
            assert!(BatchConfig::parse(input.as_bytes()).is_err(), "{input}");
        }
        let many = format!(r#"{{"jobs":[{}null]}}"#, "null,".repeat(MAX_JOBS));
        assert!(
            BatchConfig::parse(many.as_bytes())
                .unwrap_err()
                .to_string()
                .contains("4096")
        );
        let file = tempfile::NamedTempFile::new().unwrap();
        file.as_file().set_len(MAX_CONFIG_BYTES as u64 + 1).unwrap();
        assert!(
            read_config(file.path())
                .unwrap_err()
                .to_string()
                .contains("16 MiB")
        );
    }

    #[test]
    fn validation_keeps_output_path_reproducible_without_creating_directories() {
        let root = tempfile::tempdir().unwrap();
        let output = root.path().join("pending-output");
        let config = JobConfig {
            photos: root.path().join("photos"),
            output_dir: output.clone(),
            steps: 1,
            export_path: Some("model.ply".into()),
            sog_path: None,
            sog_version: None,
            cancel_file: None,
            max_frames: None,
        };
        config.validate().unwrap();
        assert!(!output.exists());
    }
}
