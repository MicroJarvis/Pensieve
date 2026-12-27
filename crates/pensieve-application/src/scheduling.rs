//! Application-facing GPU scheduling entry points.
//!
//! The queue lives with the registered GPU owner so Studio, headless jobs and
//! future editor operations cannot silently invent separate priority rules.
pub use pensieve_gpu::scheduling::{Priority, QueueState, Scheduler, Work};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mixed_arrival_and_batch_resume_are_deterministic() {
        let mut scheduler = Scheduler::default();
        scheduler.request_training();
        scheduler.request_save(10);
        scheduler.request_background(20);
        assert_eq!(scheduler.dispatch_boundary(), Some(Work::Train));
        scheduler.request_edit(30);
        scheduler.request_camera(1, "camera");
        let train = Work::Train;
        assert!(scheduler.complete(&train, true));
        assert_eq!(
            scheduler.dispatch_boundary(),
            Some(Work::Render {
                sequence: 1,
                pose: "camera"
            })
        );
        let camera = Work::Render {
            sequence: 1,
            pose: "camera",
        };
        assert!(scheduler.complete(&camera, true));
        assert_eq!(
            scheduler.dispatch_boundary(),
            Some(Work::Edit { sequence: 30 })
        );
        let edit = Work::Edit { sequence: 30 };
        assert!(scheduler.complete(&edit, true));
        assert_eq!(
            scheduler.dispatch_boundary(),
            Some(Work::Save { batch: 10 })
        );
    }
}
