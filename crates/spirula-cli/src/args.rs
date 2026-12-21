//! Argv parsing only. No session orchestration.

use crate::usage_error;
use spirula_core::{DomainError, ErrorCode};
use std::path::PathBuf;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CliAction {
    Help,
    Capabilities,
    /// Fake load then optional run in one process session.
    Probe {
        label: String,
        steps: Option<u64>,
        log_dir: Option<PathBuf>,
        step_delay_ms: Option<u64>,
        save_on_stop: bool,
    },
    /// Explicit control: load only.
    ProbeLoad {
        label: String,
        log_dir: Option<PathBuf>,
    },
    /// Explicit control: run (requires prior load in the same invocation via
    /// `--load-label`, or assumes Ready is unreachable without load).
    ProbeRun {
        steps: u64,
        load_label: Option<String>,
        log_dir: Option<PathBuf>,
        step_delay_ms: Option<u64>,
        save_on_stop: bool,
    },
    /// Real COLMAP dataset load through the application owner (P3-F03).
    LoadDataset {
        path: PathBuf,
        recon_dir: Option<String>,
        eval_mode: String,
        split: String,
        log_dir: Option<PathBuf>,
    },
    /// Real headless GPU preview (P4-F06).
    Preview {
        request: PathBuf,
        output: PathBuf,
        log_dir: Option<PathBuf>,
    },
    /// Historical checkpoint/PNG train (`--out`) or configured native route
    /// (no `--out`/`--checkpoint`/`--resume`).
    Train {
        dataset: PathBuf,
        mode: TrainMode,
    },
    /// Opt-in native owner diagnostic (cap32/SH1 short runs; not default medium).
    TrainNativeOwner {
        dataset: PathBuf,
        steps: u64,
        seed: u64,
        eval_index: Option<usize>,
        eval_mode: Option<String>,
        eval_interval: Option<i32>,
    },
}

/// `spirula train` dispatch: historical PNG path vs configured native owner.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TrainMode {
    Legacy {
        steps: u64,
        batch_size: usize,
        output: PathBuf,
        checkpoint: Option<PathBuf>,
        resume: bool,
    },
    ConfiguredNative {
        /// Explicit `--steps` override; absent uses effective config bound.
        steps: Option<u64>,
        seed: Option<u64>,
        config: Option<PathBuf>,
        eval_mode: Option<String>,
        eval_interval: Option<i32>,
        diagnostic_eval_index: Option<usize>,
        memory_budget_bytes: Option<u64>,
    },
}

#[derive(Debug)]
pub enum ParseError {
    Help,
    Usage(DomainError),
}

pub fn parse_args(args: &[&str]) -> Result<CliAction, ParseError> {
    if args.is_empty() {
        return Err(ParseError::Help);
    }
    let mut iter = args.iter().copied().peekable();
    let cmd = iter.next().unwrap_or("");
    match cmd {
        "help" | "--help" | "-h" => {
            reject_trailing_flags(&mut iter, "help")?;
            Ok(CliAction::Help)
        }
        "capabilities" | "--capabilities" => {
            reject_trailing_flags(&mut iter, "capabilities")?;
            Ok(CliAction::Capabilities)
        }
        "probe-load" => parse_probe_load(&mut iter),
        "probe-run" => parse_probe_run(&mut iter),
        "probe" => parse_probe(&mut iter),
        "load-dataset" => parse_load_dataset(&mut iter),
        "preview" => parse_preview(&mut iter),
        "train" => parse_train(&mut iter),
        "train-native-owner" => parse_train_native_owner(&mut iter),
        other if other.starts_with('-') => Err(ParseError::Usage(usage_error(
            ErrorCode::UnknownCommand,
            &format!("unknown flag '{other}'"),
        ))),
        other => Err(ParseError::Usage(usage_error(
            ErrorCode::UnknownCommand,
            &format!("unknown command '{other}'"),
        ))),
    }
}

fn parse_train<'a, I>(iter: &mut std::iter::Peekable<I>) -> Result<CliAction, ParseError>
where
    I: Iterator<Item = &'a str>,
{
    let mut dataset = None;
    let mut steps: Option<u64> = None;
    let mut batch_size: Option<usize> = None;
    let mut output = None;
    let mut checkpoint = None;
    let mut resume = false;
    let mut seed: Option<u64> = None;
    let mut config = None;
    let mut eval_mode = None;
    let mut eval_interval = None;
    let mut diagnostic_eval_index = None;
    let mut memory_budget_bytes = None;
    while let Some(arg) = iter.next() {
        match arg {
            "--dataset" => dataset = Some(PathBuf::from(require_value(iter, "--dataset")?)),
            "--steps" => {
                if steps.is_some() {
                    return Err(ParseError::Usage(usage_error(
                        ErrorCode::InvalidArgument,
                        "duplicate --steps",
                    )));
                }
                steps = Some(parse_u64(require_value(iter, "--steps")?, "steps")?);
            }
            "--batch-size" => {
                if batch_size.is_some() {
                    return Err(ParseError::Usage(usage_error(
                        ErrorCode::InvalidArgument,
                        "duplicate --batch-size",
                    )));
                }
                batch_size = Some(require_value(iter, "--batch-size")?.parse().map_err(|_| {
                    ParseError::Usage(usage_error(
                        ErrorCode::ValueOutOfRange,
                        "batch-size must be a positive integer",
                    ))
                })?);
            }
            "--out" => {
                if output.is_some() {
                    return Err(ParseError::Usage(usage_error(
                        ErrorCode::InvalidArgument,
                        "duplicate --out",
                    )));
                }
                output = Some(PathBuf::from(require_value(iter, "--out")?));
            }
            "--checkpoint" => {
                if checkpoint.is_some() {
                    return Err(ParseError::Usage(usage_error(
                        ErrorCode::InvalidArgument,
                        "duplicate --checkpoint",
                    )));
                }
                checkpoint = Some(PathBuf::from(require_value(iter, "--checkpoint")?));
            }
            "--resume" => {
                if resume {
                    return Err(ParseError::Usage(usage_error(
                        ErrorCode::InvalidArgument,
                        "duplicate --resume",
                    )));
                }
                resume = true;
            }
            "--seed" => {
                if seed.is_some() {
                    return Err(ParseError::Usage(usage_error(
                        ErrorCode::InvalidArgument,
                        "duplicate --seed",
                    )));
                }
                seed = Some(parse_u64(require_value(iter, "--seed")?, "seed")?);
            }
            "--config" => {
                if config.is_some() {
                    return Err(ParseError::Usage(usage_error(
                        ErrorCode::InvalidArgument,
                        "duplicate --config",
                    )));
                }
                config = Some(PathBuf::from(require_value(iter, "--config")?));
            }
            "--eval-mode" => {
                if eval_mode.is_some() {
                    return Err(ParseError::Usage(usage_error(
                        ErrorCode::InvalidArgument,
                        "duplicate --eval-mode",
                    )));
                }
                let value = require_value(iter, "--eval-mode")?.to_string();
                match value.as_str() {
                    "all" | "fraction" | "interval" | "filename" => {}
                    other => {
                        return Err(ParseError::Usage(usage_error(
                            ErrorCode::InvalidArgument,
                            &format!("unknown eval_mode '{other}'"),
                        )));
                    }
                }
                eval_mode = Some(value);
            }
            "--eval-interval" => {
                if eval_interval.is_some() {
                    return Err(ParseError::Usage(usage_error(
                        ErrorCode::InvalidArgument,
                        "duplicate --eval-interval",
                    )));
                }
                let value = require_value(iter, "--eval-interval")?;
                let parsed = value.parse::<i32>().map_err(|_| {
                    ParseError::Usage(usage_error(
                        ErrorCode::ValueOutOfRange,
                        "eval-interval must be a positive integer",
                    ))
                })?;
                if parsed <= 0 {
                    return Err(ParseError::Usage(usage_error(
                        ErrorCode::ValueOutOfRange,
                        "eval-interval must be positive",
                    )));
                }
                eval_interval = Some(parsed);
            }
            "--diagnostic-eval-index" => {
                if diagnostic_eval_index.is_some() {
                    return Err(ParseError::Usage(usage_error(
                        ErrorCode::InvalidArgument,
                        "duplicate --diagnostic-eval-index",
                    )));
                }
                let value = parse_u64(
                    require_value(iter, "--diagnostic-eval-index")?,
                    "diagnostic-eval-index",
                )?;
                diagnostic_eval_index = Some(usize::try_from(value).map_err(|_| {
                    ParseError::Usage(usage_error(
                        ErrorCode::ValueOutOfRange,
                        "diagnostic-eval-index exceeds platform range",
                    ))
                })?);
            }
            "--memory-budget-mib" => {
                if memory_budget_bytes.is_some() {
                    return Err(ParseError::Usage(usage_error(
                        ErrorCode::InvalidArgument,
                        "duplicate --memory-budget-mib",
                    )));
                }
                let mib = parse_u64(
                    require_value(iter, "--memory-budget-mib")?,
                    "memory-budget-mib",
                )?;
                memory_budget_bytes = Some(
                    mib.checked_mul(1 << 20)
                        .filter(|bytes| *bytes > 0)
                        .ok_or_else(|| {
                            ParseError::Usage(usage_error(
                                ErrorCode::ValueOutOfRange,
                                "memory-budget-mib must fit in bytes and be positive",
                            ))
                        })?,
                );
            }
            "--help" | "-h" => return Err(ParseError::Help),
            other => {
                return Err(ParseError::Usage(usage_error(
                    ErrorCode::UnknownCommand,
                    &format!("unknown train flag '{other}'"),
                )));
            }
        }
    }

    let dataset = dataset.ok_or_else(|| {
        ParseError::Usage(usage_error(
            ErrorCode::InvalidArgument,
            "train requires --dataset",
        ))
    })?;

    let legacy_selected = output.is_some() || checkpoint.is_some() || resume;
    let native_selected = config.is_some()
        || seed.is_some()
        || eval_mode.is_some()
        || eval_interval.is_some()
        || diagnostic_eval_index.is_some()
        || memory_budget_bytes.is_some();
    let batch_selected = batch_size.is_some();

    if legacy_selected {
        if native_selected {
            return Err(ParseError::Usage(usage_error(
                ErrorCode::InvalidArgument,
                "cannot mix historical --out/--checkpoint/--resume with configured native train options",
            )));
        }
        let output = output.ok_or_else(|| {
            ParseError::Usage(usage_error(
                ErrorCode::InvalidArgument,
                "historical train requires --out when --checkpoint/--resume is set",
            ))
        })?;
        let steps = steps.unwrap_or(1);
        let batch_size = batch_size.unwrap_or(1);
        if steps == 0 || batch_size == 0 {
            return Err(ParseError::Usage(usage_error(
                ErrorCode::ValueOutOfRange,
                "steps and batch-size must be positive",
            )));
        }
        return Ok(CliAction::Train {
            dataset,
            mode: TrainMode::Legacy {
                steps,
                batch_size,
                output,
                checkpoint,
                resume,
            },
        });
    }

    if batch_selected {
        return Err(ParseError::Usage(usage_error(
            ErrorCode::InvalidArgument,
            "configured native train rejects --batch-size; use historical --out path or omit batch-size",
        )));
    }
    if eval_interval.is_some()
        && let Some(mode) = eval_mode.as_deref()
        && mode != "interval"
    {
        return Err(ParseError::Usage(usage_error(
            ErrorCode::InvalidArgument,
            "--eval-interval requires --eval-mode interval (or a config with eval_mode=interval)",
        )));
    }
    if let Some(steps) = steps
        && steps == 0
    {
        return Err(ParseError::Usage(usage_error(
            ErrorCode::ValueOutOfRange,
            "steps must be positive",
        )));
    }
    if let Some(0) = seed {
        return Err(ParseError::Usage(usage_error(
            ErrorCode::ValueOutOfRange,
            "seed must be positive",
        )));
    }

    Ok(CliAction::Train {
        dataset,
        mode: TrainMode::ConfiguredNative {
            steps,
            seed,
            config,
            eval_mode,
            eval_interval,
            diagnostic_eval_index,
            memory_budget_bytes,
        },
    })
}

fn parse_train_native_owner<'a, I>(
    iter: &mut std::iter::Peekable<I>,
) -> Result<CliAction, ParseError>
where
    I: Iterator<Item = &'a str>,
{
    let mut dataset = None;
    let mut steps: Option<u64> = None;
    let mut seed = 42_u64;
    let mut eval_index = None;
    let mut eval_mode = None;
    let mut eval_interval = None;
    while let Some(arg) = iter.next() {
        match arg {
            "--dataset" => dataset = Some(PathBuf::from(require_value(iter, "--dataset")?)),
            "--steps" => steps = Some(parse_u64(require_value(iter, "--steps")?, "steps")?),
            "--seed" => seed = parse_u64(require_value(iter, "--seed")?, "seed")?,
            "--eval-index" => {
                if eval_index.is_some() {
                    return Err(ParseError::Usage(usage_error(
                        ErrorCode::InvalidArgument,
                        "duplicate --eval-index",
                    )));
                }
                let value = parse_u64(require_value(iter, "--eval-index")?, "eval-index")?;
                eval_index = Some(usize::try_from(value).map_err(|_| {
                    ParseError::Usage(usage_error(
                        ErrorCode::ValueOutOfRange,
                        "eval-index exceeds platform range",
                    ))
                })?);
            }
            "--eval-mode" => {
                if eval_mode.is_some() {
                    return Err(ParseError::Usage(usage_error(
                        ErrorCode::InvalidArgument,
                        "duplicate --eval-mode",
                    )));
                }
                let value = require_value(iter, "--eval-mode")?.to_string();
                match value.as_str() {
                    "all" | "fraction" | "interval" | "filename" => {}
                    other => {
                        return Err(ParseError::Usage(usage_error(
                            ErrorCode::InvalidArgument,
                            &format!("unknown eval_mode '{other}'"),
                        )));
                    }
                }
                eval_mode = Some(value);
            }
            "--eval-interval" => {
                if eval_interval.is_some() {
                    return Err(ParseError::Usage(usage_error(
                        ErrorCode::InvalidArgument,
                        "duplicate --eval-interval",
                    )));
                }
                let raw = require_value(iter, "--eval-interval")?;
                let value = raw.parse::<i32>().map_err(|_| {
                    ParseError::Usage(usage_error(
                        ErrorCode::InvalidArgument,
                        "eval-interval must be a positive integer",
                    ))
                })?;
                if value <= 0 {
                    return Err(ParseError::Usage(usage_error(
                        ErrorCode::ValueOutOfRange,
                        "eval-interval must be positive",
                    )));
                }
                eval_interval = Some(value);
            }
            "--help" | "-h" => return Err(ParseError::Help),
            other => {
                return Err(ParseError::Usage(usage_error(
                    ErrorCode::UnknownCommand,
                    &format!("unknown train-native-owner flag '{other}'"),
                )));
            }
        }
    }
    if eval_index.is_some() && (eval_mode.is_some() || eval_interval.is_some()) {
        return Err(ParseError::Usage(usage_error(
            ErrorCode::InvalidArgument,
            "cannot combine --eval-index with --eval-mode/--eval-interval",
        )));
    }
    if eval_interval.is_some() && eval_mode.as_deref() != Some("interval") {
        return Err(ParseError::Usage(usage_error(
            ErrorCode::InvalidArgument,
            "--eval-interval requires --eval-mode interval",
        )));
    }
    let steps = steps.ok_or_else(|| {
        ParseError::Usage(usage_error(
            ErrorCode::InvalidArgument,
            "train-native-owner requires --steps",
        ))
    })?;
    require_positive_steps(steps, "train-native-owner")?;
    Ok(CliAction::TrainNativeOwner {
        dataset: dataset.ok_or_else(|| {
            ParseError::Usage(usage_error(
                ErrorCode::InvalidArgument,
                "train-native-owner requires --dataset",
            ))
        })?,
        steps,
        seed,
        eval_index,
        eval_mode,
        eval_interval,
    })
}

/// `help` / `capabilities` take no options; unknown trailing flags are usage.
fn reject_trailing_flags<'a, I>(
    iter: &mut std::iter::Peekable<I>,
    command: &str,
) -> Result<(), ParseError>
where
    I: Iterator<Item = &'a str>,
{
    if let Some(extra) = iter.next() {
        return Err(ParseError::Usage(usage_error(
            ErrorCode::UnknownCommand,
            &format!("{command} does not accept '{extra}'"),
        )));
    }
    Ok(())
}

fn require_nonempty_label(label: &str, flag: &str) -> Result<(), ParseError> {
    if label.trim().is_empty() {
        return Err(ParseError::Usage(usage_error(
            ErrorCode::InvalidArgument,
            &format!("{flag} must be non-empty"),
        )));
    }
    Ok(())
}

fn require_positive_steps(steps: u64, command: &str) -> Result<(), ParseError> {
    if steps == 0 {
        return Err(ParseError::Usage(usage_error(
            ErrorCode::ValueOutOfRange,
            &format!("{command} --steps must be > 0"),
        )));
    }
    Ok(())
}

fn parse_probe_load<'a, I>(iter: &mut std::iter::Peekable<I>) -> Result<CliAction, ParseError>
where
    I: Iterator<Item = &'a str>,
{
    let mut label: Option<String> = None;
    let mut log_dir: Option<PathBuf> = None;
    while let Some(arg) = iter.next() {
        match arg {
            "--label" => {
                label = Some(require_value(iter, "--label")?.to_string());
            }
            "--log-dir" => {
                log_dir = Some(PathBuf::from(require_value(iter, "--log-dir")?));
            }
            "--help" | "-h" => return Err(ParseError::Help),
            other => {
                return Err(ParseError::Usage(usage_error(
                    ErrorCode::UnknownCommand,
                    &format!("unknown probe-load flag '{other}'"),
                )));
            }
        }
    }
    let label = label.ok_or_else(|| {
        ParseError::Usage(usage_error(
            ErrorCode::InvalidArgument,
            "probe-load requires --label",
        ))
    })?;
    require_nonempty_label(&label, "probe-load --label")?;
    Ok(CliAction::ProbeLoad { label, log_dir })
}

fn parse_probe_run<'a, I>(iter: &mut std::iter::Peekable<I>) -> Result<CliAction, ParseError>
where
    I: Iterator<Item = &'a str>,
{
    let mut steps: Option<u64> = None;
    let mut load_label: Option<String> = None;
    let mut log_dir: Option<PathBuf> = None;
    let mut step_delay_ms: Option<u64> = None;
    let mut save_on_stop = true;
    while let Some(arg) = iter.next() {
        match arg {
            "--steps" => {
                steps = Some(parse_u64(require_value(iter, "--steps")?, "steps")?);
            }
            "--load-label" => {
                let v = require_value(iter, "--load-label")?.to_string();
                require_nonempty_label(&v, "probe-run --load-label")?;
                load_label = Some(v);
            }
            "--log-dir" => {
                log_dir = Some(PathBuf::from(require_value(iter, "--log-dir")?));
            }
            "--step-delay-ms" => {
                step_delay_ms = Some(parse_u64(
                    require_value(iter, "--step-delay-ms")?,
                    "step-delay-ms",
                )?);
            }
            "--save" => save_on_stop = true,
            "--no-save" => save_on_stop = false,
            "--help" | "-h" => return Err(ParseError::Help),
            other => {
                return Err(ParseError::Usage(usage_error(
                    ErrorCode::UnknownCommand,
                    &format!("unknown probe-run flag '{other}'"),
                )));
            }
        }
    }
    let steps = steps.ok_or_else(|| {
        ParseError::Usage(usage_error(
            ErrorCode::InvalidArgument,
            "probe-run requires --steps",
        ))
    })?;
    require_positive_steps(steps, "probe-run")?;
    Ok(CliAction::ProbeRun {
        steps,
        load_label,
        log_dir,
        step_delay_ms,
        save_on_stop,
    })
}

fn parse_load_dataset<'a, I>(iter: &mut std::iter::Peekable<I>) -> Result<CliAction, ParseError>
where
    I: Iterator<Item = &'a str>,
{
    let mut path: Option<PathBuf> = None;
    let mut recon_dir: Option<String> = None;
    let mut eval_mode = "all".to_string();
    let mut split = "train".to_string();
    let mut log_dir: Option<PathBuf> = None;
    while let Some(arg) = iter.next() {
        match arg {
            "--path" => {
                path = Some(PathBuf::from(require_value(iter, "--path")?));
            }
            "--recon-dir" => {
                recon_dir = Some(require_value(iter, "--recon-dir")?.to_string());
            }
            "--eval-mode" => {
                eval_mode = require_value(iter, "--eval-mode")?.to_string();
            }
            "--split" => {
                split = require_value(iter, "--split")?.to_string();
            }
            "--log-dir" => {
                log_dir = Some(PathBuf::from(require_value(iter, "--log-dir")?));
            }
            "--help" | "-h" => return Err(ParseError::Help),
            other => {
                return Err(ParseError::Usage(usage_error(
                    ErrorCode::UnknownCommand,
                    &format!("unknown load-dataset flag '{other}'"),
                )));
            }
        }
    }
    let path = path.ok_or_else(|| {
        ParseError::Usage(usage_error(
            ErrorCode::InvalidArgument,
            "load-dataset requires --path",
        ))
    })?;
    match eval_mode.as_str() {
        "all" | "fraction" | "interval" | "filename" => {}
        other => {
            return Err(ParseError::Usage(usage_error(
                ErrorCode::InvalidArgument,
                &format!("unknown eval_mode '{other}'"),
            )));
        }
    }
    match split.as_str() {
        "train" | "eval" | "all" => {}
        other => {
            return Err(ParseError::Usage(usage_error(
                ErrorCode::InvalidArgument,
                &format!("unknown split '{other}'"),
            )));
        }
    }
    Ok(CliAction::LoadDataset {
        path,
        recon_dir,
        eval_mode,
        split,
        log_dir,
    })
}

fn parse_preview<'a, I>(iter: &mut std::iter::Peekable<I>) -> Result<CliAction, ParseError>
where
    I: Iterator<Item = &'a str>,
{
    let mut request: Option<PathBuf> = None;
    let mut output: Option<PathBuf> = None;
    let mut log_dir: Option<PathBuf> = None;
    while let Some(arg) = iter.next() {
        match arg {
            "--request" => {
                request = Some(PathBuf::from(require_value(iter, "--request")?));
            }
            "--out" => {
                output = Some(PathBuf::from(require_value(iter, "--out")?));
            }
            "--log-dir" => {
                log_dir = Some(PathBuf::from(require_value(iter, "--log-dir")?));
            }
            "--help" | "-h" => return Err(ParseError::Help),
            other => {
                return Err(ParseError::Usage(usage_error(
                    ErrorCode::UnknownCommand,
                    &format!("unknown preview flag '{other}'"),
                )));
            }
        }
    }
    let request = request.ok_or_else(|| {
        ParseError::Usage(usage_error(
            ErrorCode::InvalidArgument,
            "preview requires --request",
        ))
    })?;
    let output = output.ok_or_else(|| {
        ParseError::Usage(usage_error(
            ErrorCode::InvalidArgument,
            "preview requires --out",
        ))
    })?;
    Ok(CliAction::Preview {
        request,
        output,
        log_dir,
    })
}

fn parse_probe<'a, I>(iter: &mut std::iter::Peekable<I>) -> Result<CliAction, ParseError>
where
    I: Iterator<Item = &'a str>,
{
    let mut label: Option<String> = None;
    let mut steps: Option<u64> = None;
    let mut log_dir: Option<PathBuf> = None;
    let mut step_delay_ms: Option<u64> = None;
    let mut save_on_stop = true;
    while let Some(arg) = iter.next() {
        match arg {
            "--label" => label = Some(require_value(iter, "--label")?.to_string()),
            "--steps" => steps = Some(parse_u64(require_value(iter, "--steps")?, "steps")?),
            "--log-dir" => log_dir = Some(PathBuf::from(require_value(iter, "--log-dir")?)),
            "--step-delay-ms" => {
                step_delay_ms = Some(parse_u64(
                    require_value(iter, "--step-delay-ms")?,
                    "step-delay-ms",
                )?);
            }
            "--save" => save_on_stop = true,
            "--no-save" => save_on_stop = false,
            "--help" | "-h" => return Err(ParseError::Help),
            other => {
                return Err(ParseError::Usage(usage_error(
                    ErrorCode::UnknownCommand,
                    &format!("unknown probe flag '{other}'"),
                )));
            }
        }
    }
    let label = label.ok_or_else(|| {
        ParseError::Usage(usage_error(
            ErrorCode::InvalidArgument,
            "probe requires --label",
        ))
    })?;
    require_nonempty_label(&label, "probe --label")?;
    if let Some(s) = steps {
        require_positive_steps(s, "probe")?;
    }
    Ok(CliAction::Probe {
        label,
        steps,
        log_dir,
        step_delay_ms,
        save_on_stop,
    })
}

fn require_value<'a, I>(iter: &mut I, flag: &str) -> Result<&'a str, ParseError>
where
    I: Iterator<Item = &'a str>,
{
    iter.next().ok_or_else(|| {
        ParseError::Usage(usage_error(
            ErrorCode::InvalidArgument,
            &format!("{flag} requires a value"),
        ))
    })
}

fn parse_u64(raw: &str, field: &str) -> Result<u64, ParseError> {
    raw.parse::<u64>().map_err(|_| {
        ParseError::Usage(
            usage_error(ErrorCode::ValueOutOfRange, &format!("invalid {field}"))
                .with_context(spirula_core::ContextKey::Field, field)
                .expect("field")
                .with_context(spirula_core::ContextKey::Actual, raw)
                .expect("actual"),
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn help_and_capabilities() {
        assert!(matches!(parse_args(&["help"]), Ok(CliAction::Help)));
        assert!(matches!(
            parse_args(&["capabilities"]),
            Ok(CliAction::Capabilities)
        ));
    }

    #[test]
    fn train_requires_dataset_and_dispatches_legacy_or_configured() {
        assert!(matches!(parse_args(&["train"]), Err(ParseError::Usage(_))));
        assert!(matches!(
            parse_args(&["train", "--dataset", "x", "--out", "y"]),
            Ok(CliAction::Train {
                mode: TrainMode::Legacy { .. },
                ..
            })
        ));
        assert!(matches!(
            parse_args(&["train", "--dataset", "x", "--steps", "2"]),
            Ok(CliAction::Train {
                mode: TrainMode::ConfiguredNative { steps: Some(2), .. },
                ..
            })
        ));
        match parse_args(&[
            "train",
            "--dataset",
            "x",
            "--out",
            "y",
            "--config",
            "c.json",
        ])
        .unwrap_err()
        {
            ParseError::Usage(e) => assert_eq!(e.code(), ErrorCode::InvalidArgument),
            ParseError::Help => panic!("expected usage"),
        }
        match parse_args(&["train", "--dataset", "x", "--batch-size", "2"]).unwrap_err() {
            ParseError::Usage(e) => assert_eq!(e.code(), ErrorCode::InvalidArgument),
            ParseError::Help => panic!("expected usage"),
        }
    }

    #[test]
    fn configured_sampler_seed_preserves_omission_and_positive_overrides() {
        let parse = |args: &[&str]| {
            let mut argv = vec!["train", "--dataset", "fixture"];
            argv.extend_from_slice(args);
            parse_args(&argv)
        };
        for expected in [None, Some(1_u64), Some(42), Some(u64::MAX)] {
            let action = match expected {
                Some(value) => parse(&["--seed", &value.to_string()]),
                None => parse(&[]),
            };
            assert!(matches!(action, Ok(CliAction::Train {
                mode: TrainMode::ConfiguredNative { seed, .. }, ..
            }) if seed == expected));
        }
        for invalid in [
            &["--seed"][..],
            &["--seed", "0"],
            &["--seed", "-1"],
            &["--seed", "18446744073709551616"],
            &["--seed", "1", "--seed", "2"],
            &["--seed", "1", "--out", "legacy"],
            &["--seed", "1", "--resume"],
        ] {
            assert!(
                matches!(parse(invalid), Err(ParseError::Usage(_))),
                "{invalid:?}"
            );
        }
    }

    #[test]
    fn configured_train_accepts_only_a_positive_representable_memory_budget() {
        let parse =
            |mib| parse_args(&["train", "--dataset", "fixture", "--memory-budget-mib", mib]);
        assert!(matches!(
            parse("4096").unwrap(),
            CliAction::Train {
                mode: TrainMode::ConfiguredNative {
                    memory_budget_bytes: Some(4_294_967_296),
                    ..
                },
                ..
            }
        ));
        for invalid in ["0", "-1", "18446744073709551615"] {
            assert!(matches!(parse(invalid), Err(ParseError::Usage(_))));
        }
        assert!(matches!(
            parse_args(&[
                "train",
                "--dataset",
                "fixture",
                "--out",
                "legacy.png",
                "--memory-budget-mib",
                "4096",
            ]),
            Err(ParseError::Usage(_))
        ));
    }

    #[test]
    fn train_native_owner_requires_dataset_and_positive_steps() {
        assert!(matches!(
            parse_args(&["train-native-owner"]),
            Err(ParseError::Usage(_))
        ));
        match parse_args(&["train-native-owner", "--dataset", "x", "--steps", "0"]).unwrap_err() {
            ParseError::Usage(e) => assert_eq!(e.code(), ErrorCode::ValueOutOfRange),
            ParseError::Help => panic!("expected usage"),
        }
        let action = parse_args(&["train-native-owner", "--dataset", "x", "--steps", "2"]).unwrap();
        assert!(matches!(
            action,
            CliAction::TrainNativeOwner {
                steps: 2,
                seed: 42,
                eval_mode: None,
                eval_interval: None,
                ..
            }
        ));
    }

    #[test]
    fn train_native_owner_accepts_interval_and_rejects_incompatible_eval_flags() {
        let action = parse_args(&[
            "train-native-owner",
            "--dataset",
            "x",
            "--steps",
            "2",
            "--eval-mode",
            "interval",
            "--eval-interval",
            "8",
        ])
        .unwrap();
        assert!(matches!(
            action,
            CliAction::TrainNativeOwner {
                eval_mode: Some(ref mode),
                eval_interval: Some(8),
                eval_index: None,
                ..
            } if mode == "interval"
        ));
        for bad in [
            vec![
                "train-native-owner",
                "--dataset",
                "x",
                "--steps",
                "2",
                "--eval-index",
                "1",
                "--eval-mode",
                "interval",
            ],
            vec![
                "train-native-owner",
                "--dataset",
                "x",
                "--steps",
                "2",
                "--eval-interval",
                "8",
            ],
            vec![
                "train-native-owner",
                "--dataset",
                "x",
                "--steps",
                "2",
                "--eval-mode",
                "all",
                "--eval-interval",
                "8",
            ],
            vec![
                "train-native-owner",
                "--dataset",
                "x",
                "--steps",
                "2",
                "--eval-mode",
                "nope",
            ],
        ] {
            assert!(
                matches!(parse_args(&bad), Err(ParseError::Usage(_))),
                "{bad:?}"
            );
        }
    }

    #[test]
    fn probe_run_requires_steps() {
        assert!(matches!(
            parse_args(&["probe-run"]),
            Err(ParseError::Usage(_))
        ));
        let a = parse_args(&["probe-run", "--steps", "3", "--load-label", "ds"]).unwrap();
        assert!(matches!(a, CliAction::ProbeRun { steps: 3, .. }));
    }

    #[test]
    fn help_and_capabilities_reject_unknown_flags() {
        match parse_args(&["help", "--nonsense"]).unwrap_err() {
            ParseError::Usage(e) => assert_eq!(e.code(), ErrorCode::UnknownCommand),
            ParseError::Help => panic!("expected usage"),
        }
        match parse_args(&["capabilities", "--nonsense"]).unwrap_err() {
            ParseError::Usage(e) => assert_eq!(e.code(), ErrorCode::UnknownCommand),
            ParseError::Help => panic!("expected usage"),
        }
    }

    #[test]
    fn probe_aliases_reject_empty_label_and_zero_steps_before_session() {
        match parse_args(&["probe", "--label", "", "--steps", "0"]).unwrap_err() {
            ParseError::Usage(e) => assert_eq!(e.code(), ErrorCode::InvalidArgument),
            ParseError::Help => panic!("expected usage"),
        }
        match parse_args(&["probe", "--label", "ds", "--steps", "0"]).unwrap_err() {
            ParseError::Usage(e) => assert_eq!(e.code(), ErrorCode::ValueOutOfRange),
            ParseError::Help => panic!("expected usage"),
        }
        match parse_args(&["probe-load", "--label", ""]).unwrap_err() {
            ParseError::Usage(e) => assert_eq!(e.code(), ErrorCode::InvalidArgument),
            ParseError::Help => panic!("expected usage"),
        }
        match parse_args(&["probe-run", "--steps", "1", "--load-label", ""]).unwrap_err() {
            ParseError::Usage(e) => assert_eq!(e.code(), ErrorCode::InvalidArgument),
            ParseError::Help => panic!("expected usage"),
        }
    }
}
