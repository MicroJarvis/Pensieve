//! Bake to New Asset or export the concrete instance currently being edited.
pub use pensieve_application::delivery::{
    BakeMode, Cancellation, Error, Format, Provenance, deliver, reopen,
};
use pensieve_application::picking::LockedInstance;
use pensieve_gpu::Gpu;
use pensieve_scene::modifiers::ModifierEvaluator;
use std::path::Path;

pub fn deliver_locked(
    gpu: &Gpu,
    instance: &LockedInstance<'_>,
    stack: &ModifierEvaluator,
    format: Format,
    destination: &Path,
    cancel: &Cancellation,
) -> Result<Provenance, Error> {
    instance.validate_publication(gpu)?;
    if let Format::Bake { asset, .. } = format
        && gpu
            .asset_store()
            .get(pensieve_scene::AssetId(asset))
            .is_some()
    {
        return Err("baked asset ID already published".into());
    }
    let evaluated = instance.evaluated().ok_or("missing evaluated scene")?;
    deliver(
        instance.input().points,
        stack,
        evaluated,
        format,
        destination,
        cancel,
    )
}
