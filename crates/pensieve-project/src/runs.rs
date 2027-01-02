//! A run is a complete snapshot. The SQLite transaction binds both series to
//! the exact configuration bytes. No connection survives publication.
use crate::{
    Project, ProjectError, Result,
    index::{self, sqlite},
    records::*,
};
use pensieve_engine::{LearningRates, TrainingSample};
use pensieve_reconstruction::{ImageId, Scale};
use rusqlite::{Connection, params};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{collections::BTreeSet, fs::File, path::Path};

const CONFIG: &str = "config.json";
const DB: &str = "metrics.db";
const HEADER: &str = "CREATE TABLE snapshot (config_sha256 BLOB NOT NULL)";
const METRICS: &str = "CREATE TABLE metrics (
    step INTEGER PRIMARY KEY, loss REAL NOT NULL, psnr REAL NOT NULL,
    point_count INTEGER NOT NULL, learning_rate REAL NOT NULL, timestamp_ms INTEGER NOT NULL)";
const EVALS: &str = "CREATE TABLE evaluations (
    step INTEGER PRIMARY KEY, loss REAL NOT NULL, psnr REAL NOT NULL,
    ssim REAL NOT NULL, timestamp_ms INTEGER NOT NULL)";

#[derive(Serialize, Deserialize)]
#[serde(remote = "LearningRates", deny_unknown_fields)]
struct Rates {
    position: f64,
    rotation: f64,
    scale: f64,
    color_dc: f64,
    color_rest: f64,
    opacity: f64,
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "TrainingSample")]
struct Sample(u64);

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RunConfig {
    pub run_id: String,
    pub dataset_id: String,
    pub scale: Scale,
    pub resolution: [u32; 2],
    pub sample_to_image: Vec<ImageId>,
    #[serde(with = "Sample")]
    pub sample: TrainingSample,
    pub max_steps: u32,
    #[serde(with = "Rates")]
    pub rates: LearningRates,
    pub branch: String,
    pub parent_run: Option<String>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Metric {
    pub step: u32,
    pub loss: f64,
    pub psnr: f64,
    pub point_count: u64,
    pub learning_rate: f64,
    pub timestamp_ms: i64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Evaluation {
    pub step: u32,
    pub loss: f64,
    pub psnr: f64,
    pub ssim: f64,
    pub timestamp_ms: i64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Run {
    pub config: RunConfig,
    pub metrics: Vec<Metric>,
    pub evaluations: Vec<Evaluation>,
}

impl Run {
    fn validate(&self, id: &str) -> Result<()> {
        let c = &self.config;
        check_id(id)?;
        check_id(&c.dataset_id)?;
        if let Some(p) = &c.parent_run {
            check_id(p)?;
        }
        if c.run_id != id
            || c.branch.trim().is_empty()
            || c.resolution.contains(&0)
            || !(1..=100_000_000).contains(&c.max_steps)
            || c.sample.0 >= c.sample_to_image.len() as u64
            || c.rates.validate().is_err()
            || c.rates.named().iter().any(|(_, v)| *v > 1.)
        {
            return Err(ProjectError::Invalid("invalid run config"));
        }
        let valid = |step: u32, loss: f64, psnr: f64, time: i64| {
            step <= c.max_steps && loss.is_finite() && loss >= 0. && psnr.is_finite() && time >= 0
        };
        if self.metrics.iter().any(|m| {
            !valid(m.step, m.loss, m.psnr, m.timestamp_ms)
                || m.step == 0
                || !(0. < m.learning_rate && m.learning_rate <= 1.)
        }) || self.evaluations.iter().any(|e| {
            !valid(e.step, e.loss, e.psnr, e.timestamp_ms) || !(-1.0..=1.0).contains(&e.ssim)
        }) {
            return Err(ProjectError::Invalid("invalid run observation"));
        }
        Ok(())
    }

    fn write(&self, dir: &Path) -> Result<()> {
        let bytes = write_json(&dir.join(CONFIG), &self.config)?;
        let path = dir.join(DB);
        let mut conn = Connection::open(&path).map_err(sqlite)?;
        let tx = conn.transaction().map_err(sqlite)?;
        for ddl in [HEADER, METRICS, EVALS] {
            tx.execute(ddl, []).map_err(sqlite)?;
        }
        tx.execute(
            "INSERT INTO snapshot VALUES (?)",
            [&Sha256::digest(bytes)[..]],
        )
        .map_err(sqlite)?;
        {
            let mut insert = tx
                .prepare("INSERT INTO metrics VALUES (?,?,?,?,?,?)")
                .map_err(sqlite)?;
            for m in &self.metrics {
                insert
                    .execute(params![
                        m.step,
                        m.loss,
                        m.psnr,
                        m.point_count,
                        m.learning_rate,
                        m.timestamp_ms
                    ])
                    .map_err(sqlite)?;
            }
            let mut eval = tx
                .prepare("INSERT INTO evaluations VALUES (?,?,?,?,?)")
                .map_err(sqlite)?;
            for e in &self.evaluations {
                eval.execute(params![e.step, e.loss, e.psnr, e.ssim, e.timestamp_ms])
                    .map_err(sqlite)?;
            }
        }
        tx.commit().map_err(sqlite)?;
        conn.close().map_err(|(_, e)| sqlite(e))?;
        File::open(path)?.sync_all()?;
        Ok(())
    }
}

fn read(dir: &Path, id: &str) -> Result<Run> {
    let bytes = file_bytes(&dir.join(CONFIG))?;
    let config: RunConfig = decode(&bytes)?;
    let conn = index::standalone(dir, DB)?;
    let schema = conn
        .prepare("SELECT sql FROM sqlite_master ORDER BY name")
        .map_err(sqlite)?
        .query_map([], |row| row.get::<_, String>(0))
        .map_err(sqlite)?
        .collect::<rusqlite::Result<Vec<_>>>()
        .map_err(sqlite)?;
    if schema != [EVALS, METRICS, HEADER] {
        return Err(ProjectError::Invalid("wrong metrics schema"));
    }
    let hash: Vec<u8> = conn
        .query_row(
            "SELECT config_sha256 FROM snapshot WHERE (SELECT count(*) FROM snapshot)=1",
            [],
            |r| r.get(0),
        )
        .map_err(sqlite)?;
    if hash != Sha256::digest(bytes)[..] {
        return Err(ProjectError::Invalid("config and metrics disagree"));
    }
    let metrics = conn
        .prepare("SELECT * FROM metrics ORDER BY step")
        .map_err(sqlite)?
        .query_map([], |r| {
            Ok(Metric {
                step: r.get(0)?,
                loss: r.get(1)?,
                psnr: r.get(2)?,
                point_count: r.get(3)?,
                learning_rate: r.get(4)?,
                timestamp_ms: r.get(5)?,
            })
        })
        .map_err(sqlite)?
        .collect::<rusqlite::Result<Vec<_>>>()
        .map_err(sqlite)?;
    let evaluations = conn
        .prepare("SELECT * FROM evaluations ORDER BY step")
        .map_err(sqlite)?
        .query_map([], |r| {
            Ok(Evaluation {
                step: r.get(0)?,
                loss: r.get(1)?,
                psnr: r.get(2)?,
                ssim: r.get(3)?,
                timestamp_ms: r.get(4)?,
            })
        })
        .map_err(sqlite)?
        .collect::<rusqlite::Result<Vec<_>>>()
        .map_err(sqlite)?;
    conn.close().map_err(|(_, e)| sqlite(e))?;
    let run = Run {
        config,
        metrics,
        evaluations,
    };
    run.validate(id)?;
    Ok(run)
}

impl Project {
    pub fn run_ids(&self) -> Result<Vec<String>> {
        self.record_ids(RUNS)
    }

    pub(super) fn dataset_in_use(&self, id: &str) -> Result<bool> {
        for run in self.run_ids()? {
            if read(&self.record(RUNS, &run)?, &run)?.config.dataset_id == id {
                return Ok(true);
            }
        }
        Ok(false)
    }

    fn check_lineage(&self, c: &RunConfig) -> Result<()> {
        let mut seen = BTreeSet::from([c.run_id.clone()]);
        let mut parent = c.parent_run.clone();
        while let Some(id) = parent {
            if !seen.insert(id.clone()) {
                return Err(ProjectError::Invalid("cyclic run lineage"));
            }
            parent = read(&self.record(RUNS, &id)?, &id)?.config.parent_run;
        }
        let d = self.dataset(&c.dataset_id)?;
        if c.scale != d.index().scale || c.sample_to_image != d.index().sampling.sample_to_image {
            return Err(ProjectError::Invalid("run and dataset disagree"));
        }
        Ok(())
    }

    pub fn run(&self, id: &str) -> Result<Run> {
        self.revalidate()?;
        let run = read(&self.record(RUNS, id)?, id)?;
        self.check_lineage(&run.config)?;
        Ok(run)
    }

    /// Replace a complete snapshot. Supply both series in ascending step
    /// order. Each series has its own unique step key and may be sparse.
    pub fn save_run(&mut self, run: &Run) -> Result<()> {
        let id = &run.config.run_id;
        run.validate(id)?;
        self.revalidate()?;
        self.check_lineage(&run.config)?;
        self.save_record(RUNS, id, &[CONFIG, DB], |project, old, dir| {
            if let Some(old) = old {
                let previous_run = read(old, id)?;
                if previous_run
                    .metrics
                    .last()
                    .is_some_and(|metric| metric.step >= previous_run.config.max_steps)
                    && previous_run != *run
                {
                    return Err(ProjectError::Invalid(
                        "archived run requires a derived branch",
                    ));
                }
                let previous = previous_run.config;
                if run.config.max_steps < previous.max_steps {
                    project.validate_run_update(run)?;
                }
                if previous.dataset_id != run.config.dataset_id
                    || previous.parent_run != run.config.parent_run
                {
                    return Err(ProjectError::Invalid("cannot change run origin"));
                }
            }
            run.write(dir)?;
            if &read(dir, id)? != run {
                return Err(ProjectError::Invalid("run readback differs"));
            }
            Ok(())
        })
    }
}
