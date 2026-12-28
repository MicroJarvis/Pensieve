//! Bind a local GPU query to all contributing #138 leases. A result is
//! opaque until its sources have been revalidated, including empty pixels.
use crate::editing::{EditError, EditFrame, EditLease, EditScheduler};
use pensieve_brush::BrushViewer;
use pensieve_gpu::{Gpu, picking::Picks};
use pensieve_scene::{EvaluatedScene, SceneNodeId};
use pensieve_viewport::picking::{PickInstance, PickQuery, PickSelection, PickingMode, select};
use std::sync::Arc;

pub struct LockedInstance<'a> {
    input: PickInstance<'a>,
    frame: &'a EditFrame,
    evaluated: Option<Arc<EvaluatedScene>>,
    published: bool,
}

impl LockedInstance<'_> {
    /// Bind the same Arc as the viewport request. Two stacks can have equal
    /// numeric versions even when their filters or transformations differ.
    pub fn with_evaluated(mut self, scene: Arc<EvaluatedScene>) -> Result<Self, EditError> {
        if !scene.matches_source(self.input.points) {
            return Err(EditError::StaleFrame);
        }
        self.evaluated = Some(scene);
        Ok(self)
    }

    /// Recheck the GPU asset identity for a selection-only published session.
    /// A CPU lease can outlive GPU retirement or replacement, so publication
    /// must be rejected before any allocation or queue write.
    pub fn validate_publication(&self, gpu: &Gpu) -> Result<(), EditError> {
        if self.published {
            let host = gpu
                .asset_store()
                .get(self.input.version.asset)
                .ok_or(EditError::StaleFrame)?;
            if !std::ptr::eq(host.points(), self.input.points) {
                return Err(EditError::SnapshotChanged);
            }
        }
        Ok(())
    }

    pub fn evaluated(&self) -> Option<&EvaluatedScene> {
        self.evaluated.as_deref()
    }

    /// Read-only views of the same scheduler borrow used for pick acceptance.
    pub fn input(&self) -> PickInstance<'_> {
        self.input
    }

    pub fn frame(&self) -> &EditFrame {
        self.frame
    }
}

impl<T, A: Clone + Default, S: Clone + Default> EditScheduler<T, A, S> {
    /// The borrow prevents even a preview change during submission.
    pub fn pick_instance<'a>(
        &'a self,
        lease: EditLease,
        frame: &'a EditFrame,
        node: SceneNodeId,
    ) -> Result<LockedInstance<'a>, EditError> {
        self.validate_result(lease, frame)?;
        let published = self.is_published()?;
        Ok(LockedInstance {
            input: PickInstance {
                node,
                version: frame.snapshot.point_version,
                points: self.points()?,
            },
            frame,
            evaluated: None,
            published,
        })
    }
}

struct Observation {
    node: SceneNodeId,
    frame: EditFrame,
    evaluated: Option<Arc<EvaluatedScene>>,
}

pub struct EditPicks {
    query: PickQuery,
    sources: Vec<Observation>,
    picks: Picks,
}

pub fn pick(
    viewer: &BrushViewer,
    gpu: &Gpu,
    query: PickQuery,
    sources: &[LockedInstance<'_>],
) -> Result<EditPicks, Box<dyn std::error::Error + Send + Sync>> {
    let inputs: Vec<_> = sources
        .iter()
        .map(|s| (s.input, s.evaluated.as_deref()))
        .collect();
    let picks = viewer.pick_evaluated(gpu, query, &inputs)?;
    Ok(EditPicks {
        query,
        sources: sources
            .iter()
            .map(|s| Observation {
                node: s.input.node,
                frame: s.frame.clone(),
                evaluated: s.evaluated.clone(),
            })
            .collect(),
        picks,
    })
}

impl EditPicks {
    /// Reacquire the sources in submission order if accepting later. Every
    /// contributor affects occlusion, even when its identity isn't in Top-K.
    pub fn accept(
        self,
        query: PickQuery,
        current: &[LockedInstance<'_>],
    ) -> Result<Picks, EditError> {
        if self.query != query
            || self.sources.len() != current.len()
            || self.sources.iter().zip(current).any(|(previous, source)| {
                let frame = &previous.frame;
                let changed = match (&previous.evaluated, &source.evaluated) {
                    (None, None) => false,
                    (Some(a), Some(b)) => !Arc::ptr_eq(a, b),
                    _ => true,
                };
                changed
                    || previous.node != source.input.node
                    || frame != source.frame
                    || frame.snapshot.point_version != source.input.version
                    || source.input.points.version() != source.input.version
            })
        {
            return Err(EditError::StaleFrame);
        }
        Ok(self.picks)
    }

    pub fn accept_mode(
        self,
        query: PickQuery,
        current: &[LockedInstance<'_>],
        mode: PickingMode,
    ) -> Result<PickSelection, EditError> {
        Ok(select(&self.accept(query, current)?, mode))
    }
}
