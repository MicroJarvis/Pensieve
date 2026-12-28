//! Bind a local GPU query to all contributing #138 leases. A result is
//! opaque until its sources have been revalidated, including empty pixels.
use crate::editing::{EditError, EditFrame, EditLease, EditScheduler};
use pensieve_brush::BrushViewer;
use pensieve_gpu::{Gpu, picking::Picks};
use pensieve_scene::SceneNodeId;
use pensieve_viewport::picking::{PickInstance, PickQuery, PickSelection, PickingMode, select};

pub struct LockedInstance<'a> {
    input: PickInstance<'a>,
    frame: &'a EditFrame,
}

impl LockedInstance<'_> {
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
        Ok(LockedInstance {
            input: PickInstance {
                node,
                version: frame.snapshot.point_version,
                points: self.points()?,
                visibility: None,
            },
            frame,
        })
    }
}

pub struct EditPicks {
    query: PickQuery,
    sources: Vec<(SceneNodeId, EditFrame)>,
    picks: Picks,
}

pub fn pick(
    viewer: &BrushViewer,
    gpu: &Gpu,
    query: PickQuery,
    sources: &[LockedInstance<'_>],
) -> Result<EditPicks, Box<dyn std::error::Error + Send + Sync>> {
    let inputs: Vec<_> = sources.iter().map(|s| s.input).collect();
    let picks = viewer.pick(gpu, query, &inputs)?;
    Ok(EditPicks {
        query,
        sources: sources
            .iter()
            .map(|s| (s.input.node, s.frame.clone()))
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
            || self
                .sources
                .iter()
                .zip(current)
                .any(|((node, frame), source)| {
                    *node != source.input.node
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
