use pensieve_application::run_job;
use pensieve_core::{Cancellation, Config, Error, ErrorCode};
use std::{error::Error as _, io, path::PathBuf, thread};

#[test]
fn job_receives_the_callers_project_root() {
    let config = Config {
        project_root: PathBuf::from("sample"),
    };
    let result = run_job(&config, &Cancellation::default(), |config, token| {
        token.check()?;
        Ok(config.project_root.join("project.json"))
    });
    assert_eq!(result.unwrap(), config.project_root.join("project.json"));
}

#[test]
fn pre_cancelled_job_never_starts() {
    let token = Cancellation::default();
    token.cancel();
    let error =
        run_job::<()>(&Config::default(), &token, |_, _| panic!("job started")).unwrap_err();
    assert_eq!(error.code(), ErrorCode::Cancelled);
}

#[test]
fn cancellation_during_work_preserves_every_layer_and_the_original_cause() {
    let caller = Cancellation::default();
    let controller = caller.clone();
    let result = run_job::<()>(&Config::default(), &caller, |_, worker| {
        worker.check()?;
        thread::spawn(move || {
            controller.cancel_with(io::Error::new(io::ErrorKind::Interrupted, "input closed"));
            controller.cancel();
        })
        .join()
        .unwrap();

        worker.check().map_err(|e| e.context("reading dataset"))?;
        panic!("work continued after cancellation");
    });

    let error: Error = result.unwrap_err();
    assert_eq!(error.code(), ErrorCode::Cancelled);
    assert_eq!(error.to_string(), "running application job");
    let job = error.source().unwrap();
    assert_eq!(job.to_string(), "reading dataset");
    let request = job.source().unwrap();
    assert_eq!(request.to_string(), "operation cancelled");
    let cause = request
        .source()
        .unwrap()
        .downcast_ref::<io::Error>()
        .unwrap();
    assert_eq!(cause.kind(), io::ErrorKind::Interrupted);
    assert_eq!(cause.to_string(), "input closed");
    assert!(cause.source().is_none());
}

#[test]
fn late_cancellation_does_not_hide_an_io_failure() {
    let error = run_job::<()>(&Config::default(), &Cancellation::default(), |_, token| {
        let cause = io::Error::from(io::ErrorKind::NotFound);
        token.cancel();
        Err(Error::with_source(ErrorCode::Io, "opening project", cause))
    })
    .unwrap_err();

    assert_eq!(error.code(), ErrorCode::Io);
    let cause = error.source().unwrap().source().unwrap();
    assert_eq!(
        cause.downcast_ref::<io::Error>().unwrap().kind(),
        io::ErrorKind::NotFound
    );
}
