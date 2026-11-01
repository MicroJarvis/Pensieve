//! Small Slint host-frame viewer for the first real training slice.

use slint::ComponentHandle;
use spirula_application::{
    produce_training_frame_from_checkpoint, produce_training_frame_with_checkpoint,
};
use spirula_core::CancelToken;
use spirula_ui::{image_from_presented_frame, mark_property_assigned};

slint::slint! {
    export component TrainingPreview inherits Window {
        title: "Spirula training preview";
        preferred-width: 800px;
        preferred-height: 600px;
        in-out property <image> frame-image;
        in-out property <string> status-text: "starting…";
        VerticalLayout { spacing: 8px; padding: 8px;
            Text { text: root.status-text; }
            Image { source: root.frame-image; image-fit: contain; }
        }
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args()
        .nth(1)
        .ok_or("usage: spirula-training-preview <colmap-dataset>")?;
    let steps = std::env::args()
        .nth(2)
        .map(|v| v.parse::<u64>())
        .transpose()?
        .unwrap_or(1);
    let batch_size = std::env::args()
        .nth(3)
        .map(|v| v.parse::<usize>())
        .transpose()?
        .unwrap_or(1);
    let checkpoint = std::env::args().nth(4).map(std::path::PathBuf::from);
    let resume = std::env::args().nth(5).as_deref() == Some("resume");
    if steps == 0 || batch_size == 0 {
        return Err("steps and batch size must be positive".into());
    }
    let ui = TrainingPreview::new()?;
    let weak = ui.as_weak();
    ui.set_status_text(
        format!(
            "{} on GPU · steps={steps} batch={batch_size}…",
            if resume { "resuming" } else { "training" }
        )
        .into(),
    );
    std::thread::spawn(move || {
        let result = match (resume, checkpoint.as_deref()) {
            (true, Some(path)) => produce_training_frame_from_checkpoint(
                std::path::Path::new(&path),
                steps,
                batch_size,
                path,
                &CancelToken::new(),
            ),
            _ => produce_training_frame_with_checkpoint(
                std::path::Path::new(&path),
                steps,
                batch_size,
                checkpoint.as_deref(),
                &CancelToken::new(),
            ),
        };
        let _ = slint::invoke_from_event_loop(move || {
            let Some(ui) = weak.upgrade() else {
                return;
            };
            match result {
                Ok(frame) => match image_from_presented_frame(&frame) {
                    Ok((image, mut evidence)) => {
                        ui.set_frame_image(image);
                        mark_property_assigned(&mut evidence);
                        ui.set_status_text(
                            format!(
                                "trained step {} · {}×{} · {}",
                                frame.frame_id, frame.width, frame.height, evidence.status
                            )
                            .into(),
                        );
                    }
                    Err(error) => ui.set_status_text(format!("frame error: {error}").into()),
                },
                Err(error) => ui.set_status_text(format!("training error: {error}").into()),
            }
        });
    });
    ui.run()?;
    Ok(())
}
