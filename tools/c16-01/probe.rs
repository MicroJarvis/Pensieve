//! Read the CLI's configured request and inspect its report without committing a step.
//! Link only the rlibs from the clean Release build under inspection.
use spirula_application::{
    ConfiguredNativeTrainRequest, NativeOwnerBridgeEvent, NativeOwnerBridgeTerminal,
    run_configured_native_train,
};
use spirula_cli::{CliAction, ParseError, TrainMode, parse_args};
use spirula_core::{CancelReason, CancelToken, DomainError};
use spirula_io::{ColmapLoadConfig, PreparedDataset, load_dataset_budgeted};
use std::error::Error;
use std::io::{self, Write};
use std::process::ExitCode;

fn main() -> ExitCode {
    if let Err(error) = inspect() {
        let mut diagnostics = io::stderr().lock();
        if let Some(domain) = error.downcast_ref::<DomainError>() {
            let _ = writeln!(diagnostics, "{}", domain.to_event_json());
        } else {
            let _ = writeln!(diagnostics, "FT8 probe failed: {error}");
        }
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}

fn inspect() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args_os()
        .skip(1)
        .map(|arg| arg.into_string().map_err(|_| "non-UTF-8 argument"))
        .collect::<Result<_, _>>()?;
    let argv: Vec<_> = args.iter().map(String::as_str).collect();
    let action = match parse_args(&argv) {
        Ok(action) => action,
        Err(ParseError::Usage(error)) => return Err(error.into()),
        Err(ParseError::Help) => return Err("expected FT8 training arguments".into()),
    };
    let CliAction::Train {
        dataset,
        mode:
            TrainMode::ConfiguredNative {
                steps,
                seed,
                config,
                eval_mode,
                eval_interval,
                diagnostic_eval_index,
                memory_budget_bytes: Some(bytes),
            },
    } = action
    else {
        return Err("expected the FT8 configured native CLI".into());
    };
    if steps != Some(30_000)
        || seed != Some(42)
        || eval_mode.as_deref() != Some("interval")
        || eval_interval != Some(8)
        || diagnostic_eval_index.is_some()
        || bytes != 4096 << 20
    {
        return Err("FT8 command parameters differ from the pinned request".into());
    }
    let mut request = ConfiguredNativeTrainRequest {
        dataset: dataset.clone(),
        config_path: config,
        steps,
        seed,
        eval_mode,
        eval_interval,
        diagnostic_eval_index,
        budgets: Default::default(),
    };
    request.budgets.max_host_bytes = bytes;
    request.budgets.max_gpu_bytes = bytes;
    let cancel = CancelToken::new();
    let mut started = None;
    let mut events = io::stderr();
    let mut written = Ok(());
    let report = run_configured_native_train(request, &cancel, |event| {
        if written.is_ok() {
            written = events.write_all(event.json_line().as_bytes());
        }
        if let NativeOwnerBridgeEvent::Started {
            prepared_digest, ..
        } = event
        {
            started = Some(prepared_digest.clone());
            let _ = cancel.request(CancelReason::User);
        }
    })?;
    written?;
    match report.bridge.terminal {
        NativeOwnerBridgeTerminal::Cancelled { steps_committed: 0 } => {}
        NativeOwnerBridgeTerminal::Failed { error, .. } => return Err(error.into()),
        other => return Err(format!("expected cancellation at zero steps, got {other:?}").into()),
    }
    // COLMAP can skip an absent JPEG. Two successful loads can agree on
    // the same incomplete dataset, so also bind Started to the FT1 baseline.
    let started = started.ok_or("missing Started event")?;
    if started != "4e1b1be680a11caa62acf901e473c6a60074084ea4f82338f1d53af14d85b3a7" {
        return Err(format!("unexpected FT0 prepared digest {started}").into());
    }
    let effective = report.effective_config;

    // Reopen through the same loader and bind the frame list to Started.
    let cancel = CancelToken::new();
    let load = ColmapLoadConfig::try_from_train_config(&effective)?;
    let loaded = load_dataset_budgeted(&dataset, &load, Some(&cancel), bytes)?;
    let prepared = PreparedDataset::prepare_budgeted(loaded, &cancel, bytes)?;
    if started != prepared.identity().digest {
        return Err("reopened dataset differs from Started".into());
    }
    let input = prepared.dataset();
    if !input.split.validation.is_empty() {
        return Err("unexpected validation split".into());
    }
    let mut output = io::stdout().lock();
    writeln!(output, "{}", effective.to_current_json()?)?;
    for (group, indices) in [("train", &input.split.train), ("eval", &input.split.eval)] {
        for &index in indices {
            let frame = input.frames.get(index).ok_or("unknown split frame")?;
            if frame.path != dataset.join("images").join(&frame.name) {
                return Err(format!("unexpected path for frame {index}").into());
            }
            writeln!(
                output,
                "{group}\t{index}\t{}\t{}\t{}\t{}\t{}",
                frame.image_id, frame.camera_id, frame.name, frame.width, frame.height
            )?;
        }
    }
    Ok(())
}
