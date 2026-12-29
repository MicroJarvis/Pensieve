//! Bind the application ports to the existing writer and startup evidence.
use super::*;
use crate::{Metadata, Workflow, save_generation::Progress};
use pensieve_application::save_generation::{
    Candidate, Coordinator, ProjectEditor, RecoveryBackend, Report, SaveBackend,
};
use pensieve_editor::document::{Document, Scene};
use std::path::PathBuf;

impl SaveBackend for SaveSession {
    type Progress = Progress;
    type Step = PublishStep;
    type Error = ProjectError;

    fn revision(&self) -> u64 {
        self.revision()
    }
    fn reconcile(&mut self) -> Result<Option<(u64, Source)>> {
        if !self.uncertain {
            return Ok(None);
        }
        // Keep the exclusive anchor lease and the editor (including edits
        // after freeze). Reopen both targets before retrying the *sync* only.
        self.published.verify_entry()?;
        let entry = self.published.entry.as_ref().ok_or(ProjectError::Changed)?;
        let reopened = Project::open_read_only(&*entry.anchor)?;
        if reopened.previous_error().is_some()
            || reopened.entry.as_ref().map(|e| &e.pointer) != Some(&entry.pointer)
        {
            return Err(ProjectError::Changed);
        }
        let stamp = entry
            .pointer
            .recovery
            .as_ref()
            .and_then(|r| r.current_save)
            .ok_or(ProjectError::Changed)?;
        let receipt = self.pending.as_ref().ok_or(ProjectError::Changed)?;
        if receipt.progress.generation != entry.pointer.current.generation
            || receipt.database_sha256 != entry.pointer.current.database_sha256
        {
            return Err(ProjectError::Changed);
        }
        let revision = receipt.revision;
        let witness = entry.anchor.join(recovery::CONFIRMED);
        entry
            .lock
            .sync_all()
            .map_err(ProjectError::PublishedSyncFailed)?;
        if recovery::regular(&witness)?.is_none() {
            recovery::confirm(&entry.anchor, &entry.lock, &entry.pointer)?;
        } else if records::file_bytes(&witness)? != recovery::evidence(&entry.pointer)? {
            return Err(ProjectError::Changed);
        }
        self.pending = None;
        self.saved = Some(revision);
        self.uncertain = false;
        Ok(Some((revision, stamp.source)))
    }
    fn start(
        &mut self,
        batch: usize,
        report: impl FnMut(Progress) -> bool + Send + 'static,
    ) -> Result<i64> {
        self.start(batch, report)
    }
    fn is_finished(&self) -> bool {
        self.is_finished()
    }
    fn cancel(&self) {
        self.cancel()
    }
    fn finish_and_publish(
        &mut self,
        stamp: Stamp,
        cancelled: bool,
        observe: impl FnMut(PublishStep, &Path) -> io::Result<()>,
    ) -> Result<()> {
        let receipt = self.finish()?;
        // #171 acknowledges a freeze. This adapter acknowledges publication.
        self.saved = None;
        // Cancellation can race with the last progress callback.
        if cancelled {
            return Err(Invalid("save cancelled"));
        }
        let result = self.publish_stamped(&receipt, Some(stamp), observe);
        if result.is_ok() {
            self.saved = Some(receipt.revision);
        } else if self.uncertain {
            // check_destination prohibits republishing this receipt. Keep it
            // solely to match the visible target on explicit reconciliation.
            self.pending = Some(receipt);
        }
        result
    }
}

impl ProjectEditor for SaveSession {
    fn name(&self) -> &str {
        &self.metadata.name
    }
    fn rename(&mut self, name: &str) -> Result<()> {
        self.rename(name)
    }
    fn scene_summary(&self) -> String {
        let history = self.document().history();
        format!(
            "{:?} · {} nodes · branch {} · history {}/{}",
            self.workflow().stage,
            self.document().live().scene().nodes.len(),
            history.branch,
            history.cursor,
            history.entries.len()
        )
    }
    fn history_step(&mut self, redo: bool) -> std::result::Result<(), String> {
        let mut next = self.document().clone();
        let changed = if redo { next.redo() } else { next.undo() }.map_err(|e| e.to_string())?;
        if changed {
            *self.edit().0 = next;
        }
        Ok(())
    }
}

pub struct Observation {
    root: PathBuf,
    identity: (u64, u64),
    pointer: Option<Pointer>,
    current: Option<Metadata>,
    rollback: Option<Box<Fallback>>,
}

fn candidate(
    current: bool,
    generation: i64,
    metadata: Option<&Metadata>,
    stamp: Option<Stamp>,
    diagnostic: Option<String>,
) -> Candidate {
    Candidate {
        current,
        generation,
        name: metadata.map(|m| m.name.clone()),
        source: stamp.map(|s| s.source),
        unix_ms: stamp.map(|s| s.unix_ms),
        healthy: metadata.is_some() && diagnostic.is_none(),
        diagnostic,
    }
}

fn inspect(path: &Path) -> Result<(Report, Observation)> {
    let root = storage::root(path)?;
    let identity = recovery::identity(&root.symlink_metadata()?);
    let mut pointer = None;
    let startup = Project::diagnose(path, true, &mut pointer)?;
    let mut report = Report {
        candidates: vec![],
        diagnostics: vec![],
    };
    let (current, error, rollback, previous_error) = match startup {
        Startup::Ready {
            current,
            previous,
            previous_error,
            ..
        } => {
            // A valid prior without a rollback token means conflicting proof.
            let error = previous_error
                .or_else(|| previous.map(|_| "conflicting publication evidence".into()));
            (Some(current), None, None, error)
        }
        Startup::Fallback(choice) => {
            let current = choice.healthy_current.clone();
            let error = current.is_none().then(|| choice.reason.clone());
            (current, error, Some(choice), None)
        }
        Startup::ReadOnly(d) => (None, Some(d.current), None, Some(d.previous)),
    };
    report
        .diagnostics
        .extend(error.iter().chain(&previous_error).cloned());
    let lineage = pointer.as_ref().and_then(|p| p.recovery.as_ref());
    if let Some(id) = current
        .as_ref()
        .map(|m| m.revision)
        .or_else(|| pointer.as_ref().map(|p| p.current.generation))
    {
        report.candidates.push(candidate(
            true,
            id,
            current.as_ref(),
            lineage.and_then(|r| r.current_save),
            error,
        ));
    }
    let prior = rollback.as_ref().map(|r| &r.candidate);
    let prior_id =
        prior
            .map(|m| m.revision)
            .or_else(|| match pointer.as_ref()?.previous.as_ref()? {
                Previous::Snapshot(t) => Some(t.generation),
                Previous::Legacy(_) => None,
            });
    if let Some(id) = prior_id {
        report.candidates.push(candidate(
            false,
            id,
            prior,
            lineage.and_then(|r| r.previous_save),
            previous_error,
        ));
    }
    Ok((
        report,
        Observation {
            root: root.to_owned(),
            identity,
            pointer,
            current,
            rollback,
        },
    ))
}

impl Observation {
    fn select(&self, selected: &Candidate) -> Result<Project> {
        let expected = if selected.current {
            self.current.as_ref().ok_or(ProjectError::Changed)?
        } else {
            let choice = self.rollback.as_ref().ok_or(ProjectError::Changed)?;
            if choice.candidate.revision != selected.generation {
                return Err(ProjectError::Changed);
            }
            choice.apply()?;
            &choice.candidate
        };
        let project = Project::open(&self.root)?;
        if project.metadata() != expected
            || expected.revision != selected.generation
            || recovery::identity(&project.anchor().symlink_metadata()?) != self.identity
            || (selected.current
                && project.entry.as_ref().map(|e| &e.pointer) != self.pointer.as_ref())
        {
            return Err(ProjectError::Changed);
        }
        Ok(project)
    }
}

impl RecoveryBackend for Project {
    type Evidence = Observation;
    type Session = SaveSession;

    fn inspect(path: &Path) -> std::result::Result<(Report, Observation), String> {
        inspect(path).map_err(|e| e.to_string())
    }

    fn apply(evidence: &Observation, choice: &Candidate) -> std::result::Result<Self, String> {
        evidence.select(choice).map_err(|e| e.to_string())
    }

    fn into_editor(self) -> std::result::Result<Coordinator<SaveSession>, String> {
        let source = self
            .entry
            .as_ref()
            .and_then(|e| e.pointer.recovery.as_ref())
            .and_then(|r| r.current_save)
            .map(|s| s.source);
        let (doc, workflow) = match self.load_scene().map_err(|e| e.to_string())? {
            Some(ws) => (ws.document, ws.workflow),
            None => (
                Document::new(Scene::default(), []).map_err(|e| e.to_string())?,
                Workflow::default(),
            ),
        };
        let mut session = self
            .into_save_session(doc, workflow)
            .map_err(|e| e.to_string())?;
        session.saved = Some(session.revision());
        Ok(Coordinator::new(session, false, source))
    }
}
