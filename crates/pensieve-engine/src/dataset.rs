//! Host-only loading port. The caller chooses the view, camera and media
//! diagnostic types without introducing scene or codec dependencies here.

/// A complete sample in row-major RGBA8. Mask weights replace alpha without
/// changing RGB. Transparent, unmasked RGB is premultiplied.
pub trait HostBatch<C>: Send {
    fn camera(&self) -> C;
    fn rgba(&self) -> &[u8];
    fn masked(&self) -> bool;
    fn has_alpha(&self) -> bool;
}

#[derive(Debug, PartialEq, Eq)]
pub enum BatchError<E> {
    Camera(String),
    Media(E),
}

/// A single producer owns the loader. Load synchronously and retain no
/// additional prefetched samples outside the caller's capacity budget.
pub trait BatchLoader<V, C, E>: Send {
    fn load(&mut self, view: &V) -> Result<Box<dyn HostBatch<C>>, BatchError<E>>;
}
