//! Read the CLI's configured request and inspect its report without committing a step.
//! Link only the rlibs from the clean Release build under inspection.
use spirula_application::{
    ConfiguredNativeTrainRequest, NativeOwnerBridgeEvent, NativeOwnerBridgeTerminal,
    run_configured_native_train,
};
use spirula_cli::{CliAction, TrainMode, parse_args};
use spirula_core::{CancelReason, CancelToken};
use spirula_io::{ColmapLoadConfig, PreparedDataset, load_dataset_budgeted};

fn main() {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let argv: Vec<_> = args.iter().map(String::as_str).collect();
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
    } = parse_args(&argv).unwrap()
    else {
        panic!("expected the FT8 configured native CLI");
    };
    assert_eq!(steps, Some(30_000));
    assert_eq!(seed, Some(42));
    assert_eq!(eval_mode.as_deref(), Some("interval"));
    assert_eq!(eval_interval, Some(8));
    assert_eq!(diagnostic_eval_index, None);
    assert_eq!(bytes, 4096 << 20);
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
    let report = run_configured_native_train(request, &cancel, |event| {
        eprint!("{}", event.json_line());
        if let NativeOwnerBridgeEvent::Started {
            prepared_digest, ..
        } = event
        {
            started = Some(prepared_digest.clone());
            let _ = cancel.request(CancelReason::User);
        }
    })
    .unwrap();
    assert!(matches!(
        report.bridge.terminal,
        NativeOwnerBridgeTerminal::Cancelled { steps_committed: 0 }
    ));
    let effective = report.effective_config;
    println!("{}", effective.to_current_json().unwrap());

    // Reopen through the same loader and bind the frame list to Started.
    let cancel = CancelToken::new();
    let load = ColmapLoadConfig::try_from_train_config(&effective).unwrap();
    let loaded = load_dataset_budgeted(&dataset, &load, Some(&cancel), bytes).unwrap();
    let prepared = PreparedDataset::prepare_budgeted(loaded, &cancel, bytes).unwrap();
    assert_eq!(
        started.as_deref(),
        Some(prepared.identity().digest.as_str())
    );
    let input = prepared.dataset();
    assert!(input.split.validation.is_empty());
    for (group, indices) in [("train", &input.split.train), ("eval", &input.split.eval)] {
        for &index in indices {
            let frame = &input.frames[index];
            assert_eq!(frame.path, dataset.join("images").join(&frame.name));
            println!(
                "{group}\t{index}\t{}\t{}\t{}\t{}\t{}",
                frame.image_id, frame.camera_id, frame.name, frame.width, frame.height
            );
        }
    }
}
