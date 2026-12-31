//! Window-scoped path selection. The caller must revalidate the destination,
//! permissions and current document before starting any work or overwriting.
use std::{
    collections::VecDeque,
    path::PathBuf,
    sync::{Arc, mpsc},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Operation {
    PickFile,
    PickFolder,
    SaveFile,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Outcome {
    Selected(PathBuf),
    Cancelled,
    PermissionDenied,
    BackendUnavailable,
    /// rfd on Windows/Linux collapses cancellation and backend errors to None.
    /// Leave the document alone and offer retry, paste or drop.
    CancelledOrUnavailable,
}

/// Opaque identity, unique even across windows and window recreation.
#[derive(Clone, Debug)]
pub struct Request(Arc<Operation>);

impl Request {
    pub fn operation(&self) -> Operation {
        *self.0
    }
}

impl PartialEq for Request {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl Eq for Request {}

/// The sole way for a backend to submit a result. Never blocks the UI.
#[derive(Clone)]
pub struct Completion(mpsc::SyncSender<Outcome>);

impl Completion {
    pub fn deliver(&self, outcome: Outcome) -> bool {
        self.0.try_send(outcome).is_ok()
    }
}

pub trait DialogPort {
    fn start(&mut self, operation: Operation, completion: Completion);
}

/// Keep one per window. Each request gets its own one-slot mailbox. Replacing
/// the receiver also discards any queued result, even before the next frame.
#[derive(Default)]
pub struct Dialogs {
    pending: Option<(Request, mpsc::Receiver<Outcome>)>,
    closed: bool,
}

impl Dialogs {
    pub fn pick_file(&mut self, port: &mut dyn DialogPort) -> Option<Request> {
        self.begin(port, Operation::PickFile)
    }

    pub fn pick_folder(&mut self, port: &mut dyn DialogPort) -> Option<Request> {
        self.begin(port, Operation::PickFolder)
    }

    pub fn save_file(&mut self, port: &mut dyn DialogPort) -> Option<Request> {
        self.begin(port, Operation::SaveFile)
    }

    fn begin(&mut self, port: &mut dyn DialogPort, operation: Operation) -> Option<Request> {
        if self.closed {
            return None;
        }
        let request = Request(Arc::new(operation));
        let (tx, rx) = mpsc::sync_channel(1);
        self.pending = Some((request.clone(), rx));
        port.start(operation, Completion(tx));
        Some(request)
    }

    /// Revoke delivery. rfd provides no way to dismiss an existing OS sheet.
    pub fn cancel(&mut self, request: &Request) -> bool {
        self.pending.take_if(|(id, _)| id == request).is_some()
    }

    pub fn close(&mut self) {
        self.closed = true;
        self.pending = None;
    }

    pub fn take(&mut self) -> Option<(Request, Outcome)> {
        let (request, rx) = self.pending.as_ref()?;
        let outcome = match rx.try_recv() {
            Ok(outcome) => outcome,
            Err(mpsc::TryRecvError::Empty) => return None,
            Err(mpsc::TryRecvError::Disconnected) => Outcome::BackendUnavailable,
        };
        let request = request.clone();
        self.pending = None;
        Some((request, outcome))
    }
}

/// Pull callbacks from the queue and invoke them in any order, even after close.
#[derive(Default)]
pub struct Scripted {
    pub calls: VecDeque<(Operation, Completion)>,
}

impl DialogPort for Scripted {
    fn start(&mut self, operation: Operation, completion: Completion) {
        self.calls.push_back((operation, completion));
    }
}

pub const IMPORT_EXTENSIONS: &[&str] = &[
    "ply", "sog", "pensieve", "jpg", "jpeg", "png", "webp", "tif", "tiff", "heic", "mp4", "mov",
    "m4v", "mkv", "webm", "avi",
];

/// Borrow the current UI frame only while launching from eframe's App::ui.
/// A headless frame cannot launch a picker. Filters are hints, never authority.
pub struct Native<'a> {
    pub frame: &'a eframe::Frame,
    pub context: &'a eframe::egui::Context,
    pub filter: Option<(&'a str, &'a [&'a str])>,
}

impl DialogPort for Native<'_> {
    fn start(&mut self, operation: Operation, completion: Completion) {
        if let Err(reason) = self.launch(operation, completion.clone(), None) {
            completion.deliver(reason);
            self.context.request_repaint();
        }
    }
}

/// Save-only wrapper keeps existing open/folder callers unchanged.
pub struct SaveAs<'a> {
    pub native: Native<'a>,
    pub file_name: &'a str,
}

impl DialogPort for SaveAs<'_> {
    fn start(&mut self, operation: Operation, completion: Completion) {
        if let Err(reason) = self
            .native
            .launch(operation, completion.clone(), Some(self.file_name))
        {
            completion.deliver(reason);
            self.native.context.request_repaint();
        }
    }
}

impl Native<'_> {
    #[cfg(any(target_os = "macos", target_os = "windows", target_os = "linux"))]
    fn launch(
        &self,
        operation: Operation,
        completion: Completion,
        file_name: Option<&str>,
    ) -> Result<(), Outcome> {
        let window = self
            .frame
            .winit_window()
            .ok_or(Outcome::BackendUnavailable)?;
        // Ask the live winit window, not eframe's cached raw handle. On macOS
        // winit checks MainThreadMarker here before rfd touches AppKit.
        #[cfg(target_os = "macos")]
        {
            use winit::raw_window_handle::HasWindowHandle;
            window
                .window_handle()
                .map_err(|_| Outcome::BackendUnavailable)?;
        }
        let mut dialog = rfd::AsyncFileDialog::new()
            .set_parent(window)
            .set_can_create_directories(false);
        if operation == Operation::SaveFile
            && let Some(name) = file_name
        {
            if name.contains('\0') {
                return Err(Outcome::BackendUnavailable);
            }
            dialog = dialog.set_file_name(name);
        }
        if operation != Operation::PickFolder
            && let Some((name, extensions)) = self.filter
        {
            if name.contains('\0') || extensions.iter().any(|ext| ext.contains('\0')) {
                return Err(Outcome::BackendUnavailable);
            }
            dialog = dialog.add_filter(name, extensions);
        }

        // The method call itself constructs ModalFuture and begins the sheet
        // on macOS. Only the wait and result delivery belong on a worker.
        let future: std::pin::Pin<Box<dyn Future<Output = Option<rfd::FileHandle>> + Send>> =
            match operation {
                Operation::PickFile => Box::pin(dialog.pick_file()),
                Operation::PickFolder => Box::pin(dialog.pick_folder()),
                Operation::SaveFile => Box::pin(dialog.save_file()),
            };
        let context = self.context.clone();
        // Some backends defer use of the raw parent until the first poll.
        let parent = window.clone();
        std::thread::Builder::new()
            .name("studio-dialog".into())
            .spawn(move || {
                let outcome = match pollster::block_on(future) {
                    Some(file) => Outcome::Selected(file.path().to_owned()),
                    None if cfg!(target_os = "macos") => Outcome::Cancelled,
                    None => Outcome::CancelledOrUnavailable,
                };
                drop(parent);
                if completion.deliver(outcome) {
                    context.request_repaint();
                }
            })
            .map_err(|error| match error.kind() {
                std::io::ErrorKind::PermissionDenied => Outcome::PermissionDenied,
                _ => Outcome::BackendUnavailable,
            })?;
        Ok(())
    }

    #[cfg(not(any(target_os = "macos", target_os = "windows", target_os = "linux")))]
    fn launch(&self, _: Operation, _: Completion, _: Option<&str>) -> Result<(), Outcome> {
        Err(Outcome::BackendUnavailable)
    }
}
