//! Local #122 test driver. Link the exact libraries reported by Cargo.
#![forbid(unsafe_code)]
use std::io::Write;
use std::path::Path;
use std::process::ExitCode;

use pensieve_io::colmap::{Masks, read};
use pensieve_reconstruction::{Scale, ScalePolicy};

fn main() -> ExitCode {
    let args: Vec<_> = std::env::args().collect();
    let root = Path::new(&args[1]);
    let (masks, scale, policy) = match args[2].as_str() {
        "masked" => (Masks::Required, Scale::Unknown, ScalePolicy::AllowUnknown),
        "metric" => (
            Masks::None,
            Scale::MetersPerUnit(0.125),
            ScalePolicy::RequireMetric,
        ),
        "require" => (Masks::Required, Scale::Unknown, ScalePolicy::RequireMetric),
        _ => panic!("unexpected case"),
    };
    match read(&root.join("sparse/0"), root, masks, &args[3], scale, policy) {
        Ok(model) => {
            std::io::stdout()
                .write_all(&model.to_json().unwrap())
                .unwrap();
            ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("{error}");
            ExitCode::from(2)
        }
    }
}
