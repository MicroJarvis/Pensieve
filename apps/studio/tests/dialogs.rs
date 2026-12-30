//! No system dialog or live window. A selection may produce an intent once.
//! Only a later application command can authorize a write.
use pensieve_studio::dialogs::{Dialogs, Native, Operation, Outcome, Request, Scripted};
use std::path::PathBuf;

#[derive(Default, Debug, PartialEq)]
struct Document {
    tasks: Vec<(Operation, PathBuf)>,
}

impl Document {
    fn frame(&mut self, dialogs: &mut Dialogs) -> Option<(Request, Outcome)> {
        let event = dialogs.take()?;
        if let Outcome::Selected(path) = &event.1 {
            self.tasks.push((event.0.operation(), path.clone()));
        }
        Some(event)
    }
}

#[test]
fn all_operations_only_select_once_without_opening_or_writing() {
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("absent.ply");
    let mut port = Scripted::default();
    let mut dialogs = Dialogs::default();
    let mut document = Document::default();
    for operation in [
        Operation::PickFile,
        Operation::PickFolder,
        Operation::SaveFile,
    ] {
        let id = match operation {
            Operation::PickFile => dialogs.pick_file(&mut port),
            Operation::PickFolder => dialogs.pick_folder(&mut port),
            Operation::SaveFile => dialogs.save_file(&mut port),
        }
        .unwrap();
        let (kind, callback) = port.calls.pop_front().unwrap();
        assert_eq!(operation, kind);
        assert_eq!(id.operation(), operation);
        assert_eq!(document.frame(&mut dialogs), None);
        let selection = Outcome::Selected(path.clone());
        assert!(callback.deliver(selection.clone()));
        assert!(!callback.deliver(Outcome::Cancelled));
        assert_eq!(document.frame(&mut dialogs), Some((id, selection.clone())));
        assert!(!callback.deliver(selection));
        assert_eq!(document.frame(&mut dialogs), None);
        assert!(port.calls.is_empty());
    }
    assert_eq!(document.tasks.len(), 3);
    assert_eq!(std::fs::read_dir(root.path()).unwrap().count(), 0);
}

#[test]
fn cancellation_permission_and_backend_failures_never_authorize_work() {
    let mut port = Scripted::default();
    let mut dialogs = Dialogs::default();
    let mut document = Document::default();
    for outcome in [
        Outcome::Cancelled,
        Outcome::PermissionDenied,
        Outcome::BackendUnavailable,
        Outcome::CancelledOrUnavailable,
    ] {
        let id = dialogs.save_file(&mut port).unwrap();
        let (_, callback) = port.calls.pop_front().unwrap();
        assert!(callback.deliver(outcome.clone()));
        assert!(!callback.deliver(Outcome::Selected("late".into())));
        assert_eq!(document.frame(&mut dialogs), Some((id, outcome)));
        assert_eq!(document.frame(&mut dialogs), None);
    }
    let id = dialogs.pick_folder(&mut port).unwrap();
    port.calls.clear();
    assert_eq!(
        document.frame(&mut dialogs),
        Some((id, Outcome::BackendUnavailable))
    );
    assert_eq!(document, Document::default());
}

#[test]
fn stale_callbacks_and_cancels_cannot_consume_the_new_request() {
    let mut port = Scripted::default();
    let mut dialogs = Dialogs::default();
    let mut document = Document::default();
    let root = tempfile::tempdir().unwrap();
    let old = root.path().join("keep.sog");
    std::fs::write(&old, b"keep").unwrap();
    let stale = Outcome::Selected(old.clone());
    let first = dialogs.save_file(&mut port).unwrap();
    let second = dialogs.save_file(&mut port).unwrap();
    let (_, a) = port.calls.pop_front().unwrap();
    let (_, b) = port.calls.pop_front().unwrap();
    assert_ne!(first, second);
    assert!(!dialogs.cancel(&first));
    assert!(!a.deliver(stale.clone()));
    assert_eq!(document.frame(&mut dialogs), None);
    assert!(b.deliver(stale.clone()));
    let third = dialogs.pick_file(&mut port).unwrap();
    let (_, c) = port.calls.pop_front().unwrap();
    assert_eq!(document.frame(&mut dialogs), None);
    assert!(!dialogs.cancel(&second));
    assert!(dialogs.cancel(&third));
    assert!(!dialogs.cancel(&third));
    let active = dialogs.pick_folder(&mut port).unwrap();
    let (_, d) = port.calls.pop_front().unwrap();
    assert!(!c.deliver(stale.clone()));
    assert!(!b.deliver(Outcome::PermissionDenied));
    assert_eq!(document.frame(&mut dialogs), None);
    assert_eq!(document, Document::default());
    let selected = Outcome::Selected(root.path().to_owned());
    assert!(d.deliver(selected.clone()));
    assert!(!a.deliver(stale));
    assert_eq!(document.frame(&mut dialogs), Some((active, selected)));
    assert_eq!(document.frame(&mut dialogs), None);
    assert_eq!(
        document.tasks,
        [(Operation::PickFolder, root.path().to_owned())]
    );
    assert_eq!(std::fs::read(old).unwrap(), b"keep");
    assert_eq!(std::fs::read_dir(root.path()).unwrap().count(), 1);
}

#[test]
fn close_drop_and_reopen_isolate_even_queued_callbacks() {
    let mut port = Scripted::default();
    let mut dialogs = Dialogs::default();
    let old = dialogs.pick_file(&mut port).unwrap();
    let (_, callback) = port.calls.pop_front().unwrap();
    let stale = Outcome::Selected("stale".into());
    assert!(callback.deliver(stale.clone()));
    dialogs.close();
    assert_eq!(dialogs.take(), None);
    assert!(!callback.deliver(stale.clone()));
    assert_eq!(dialogs.pick_file(&mut port), None);
    assert!(port.calls.is_empty());
    let mut next = Dialogs::default();
    let new = next.pick_file(&mut port).unwrap();
    assert_ne!(old, new);
    assert!(!next.cancel(&old));
    assert_eq!(next.take(), None);
    let (_, callback) = port.calls.pop_front().unwrap();
    drop(next);
    assert!(!callback.deliver(stale));
}

#[test]
fn escape_before_delivery_revokes_a_queued_save_in_the_same_frame() {
    use eframe::egui::{Context, Event, Key, RawInput};
    let context = Context::default();
    let mut dialogs = Dialogs::default();
    let mut port = Scripted::default();
    let mut document = Document::default();
    let request = dialogs.save_file(&mut port).unwrap();
    let (_, callback) = port.calls.pop_front().unwrap();
    assert!(callback.deliver(Outcome::Selected("discard.sog".into())));
    let escape = Event::Key {
        key: Key::Escape,
        physical_key: None,
        pressed: true,
        repeat: false,
        modifiers: Default::default(),
    };
    let mut cancelled = 0;
    for events in [vec![escape], vec![]] {
        let mut output = context.run_ui(
            RawInput {
                events,
                ..Default::default()
            },
            |ui| {
                if ui.input(|i| i.key_pressed(Key::Escape)) && dialogs.cancel(&request) {
                    cancelled += 1;
                }
                assert_eq!(document.frame(&mut dialogs), None);
            },
        );
        output.textures_delta.clear(); // No renderer in this input-only test.
    }
    assert_eq!(cancelled, 1);
    assert_eq!(document, Document::default());
    assert!(port.calls.is_empty());
}

#[test]
fn native_rejects_headless_frame_before_rfd_construction() {
    let mut dialogs = Dialogs::default();
    let mut port = Native {
        frame: &eframe::Frame::_new_kittest(),
        context: &eframe::egui::Context::default(),
        filter: Some(("Model", &["ply", "sog"])),
    };
    let id = dialogs.pick_file(&mut port).unwrap();
    assert_eq!(dialogs.take(), Some((id, Outcome::BackendUnavailable)));
    assert_eq!(dialogs.take(), None);
}

#[cfg(any(unix, windows))]
#[test]
fn non_utf8_round_trip_from_another_thread() {
    #[cfg(unix)]
    let path = {
        use std::os::unix::ffi::OsStringExt;
        PathBuf::from(std::ffi::OsString::from_vec(b"model-\xff.ply".to_vec()))
    };
    #[cfg(windows)]
    let path = {
        use std::os::windows::ffi::OsStringExt;
        PathBuf::from(std::ffi::OsString::from_wide(&[0xd800]))
    };
    assert!(path.to_str().is_none());
    let mut dialogs = Dialogs::default();
    let mut port = Scripted::default();
    let id = dialogs.pick_file(&mut port).unwrap();
    let (_, callback) = port.calls.pop_front().unwrap();
    let result = Outcome::Selected(path.clone());
    assert!(
        std::thread::spawn(move || callback.deliver(result))
            .join()
            .unwrap()
    );
    assert_eq!(dialogs.take(), Some((id, Outcome::Selected(path))));
    assert_eq!(dialogs.take(), None);
}
