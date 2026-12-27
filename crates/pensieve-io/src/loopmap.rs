//! Import geometry from the bounded NPZ reader after job and photo binding.
//! No tool discovery or authority to train, redistribute or load arbitrary NPZs.
use crate::{
    colmap::import_linked,
    dataset::{self, View, ViewError},
};
use pensieve_reconstruction::{
    Reconstruction, ScalePolicy,
    loopmap::{self, Profile, Quality},
};
use pensieve_scene::camera::ClipPlanes;
use std::path::Path;

/// Keep the model, pre-filter statistics and immutable job root together.
/// A source string on an arbitrary v1 manifest cannot create an import.
pub struct Imported<'a> {
    model: Reconstruction,
    quality: Quality,
    root: &'a Path,
}

impl Imported<'_> {
    pub fn model(&self) -> &Reconstruction {
        &self.model
    }
    pub fn quality(&self) -> &Quality {
        &self.quality
    }

    /// Metadata and on-demand decoding for local inspection. This shares
    /// the dataset reader without admitting this source to training.
    pub fn views(&self, clip: ClipPlanes) -> Result<Vec<View>, ViewError> {
        dataset::views(&self.model, self.root, clip)
    }
}

/// The caller owns the verified job and must keep its root immutable.
pub fn import<'a>(
    samples: &[u8],
    root: &'a Path,
    policy: ScalePolicy,
    profile: Profile<'_>,
) -> Result<Imported<'a>, String> {
    let prepared = loopmap::prepare(samples, profile)?;
    let model = import_linked(prepared.manifest, prepared.links, root, policy)
        .map_err(|e| e.to_string())?;
    Ok(Imported {
        model,
        quality: prepared.quality,
        root,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use pensieve_reconstruction::{PointId, Source};
    use pensieve_viewport::Frustum;
    use serde_json::{Value, json};

    // Integer disparities, unit baselines, positive depths. First track
    // loses all four destinations; second loses one. All input links exist.
    fn fixture(root: &Path) -> Value {
        let views: Vec<_> = (0..5)
            .map(|i| {
                let name = format!("{i:03}.png");
                image::RgbImage::new(384, 256)
                    .save(root.join("images").join(&name))
                    .unwrap();
                json!({"name":name,"size":[384,256],
                "camera_to_world":[[1,0,0,i],[0,1,0,0],[0,0,1,0],[0,0,0,1]],
                "intrinsics":[[160,0,192],[0,160,128],[0,0,1]]})
            })
            .collect();
        let mut tracks = Vec::new();
        for i in 0..116 {
            let mut track = Vec::new();
            for j in 0..5 {
                let x = 128 + i - 10 * j;
                let z = if (i == 0 && j > 0) || (i == 1 && j == 1) {
                    32.
                } else {
                    16.
                };
                let world_x = f64::from(j) + f64::from(x - 192) * z / 160.;
                track.push(json!({
                    "view": j, "pixel": [x, 128], "xyz": [world_x, 0, z], "rgb": [0, 0, 0]
                }));
            }
            tracks.push(track);
        }
        json!({"grid":[384,256],"views":views,"tracks":tracks})
    }

    #[test]
    fn filtered_graph_roundtrips_and_decodes_without_training_grant() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        std::fs::create_dir(root.join("images")).unwrap();
        let mut data = fixture(root);
        let read = |v: &Value| {
            import(
                &serde_json::to_vec(v).unwrap(),
                root,
                ScalePolicy::AllowUnknown,
                Profile::SyntheticFiveView,
            )
        };
        let imported = read(&data).unwrap();
        let q = imported.quality();
        assert_eq!(
            (q.held_out, q.inliers, q.outliers, q.spatial_outliers),
            (464, 459, 5, 5)
        );
        let bytes = imported.model().to_json().unwrap();
        let read_back = Reconstruction::from_json(&bytes, root, ScalePolicy::AllowUnknown).unwrap();
        assert_eq!(&read_back, imported.model());
        let m = read_back.manifest();
        assert_eq!(m.source, Source::LoopMap);
        assert_eq!(m.points.len(), 115);
        assert_eq!(m.points[0].id, PointId(2));
        assert_eq!(m.points[0].observations.len(), 4);
        let clip = ClipPlanes::new(1., 100.).unwrap();
        assert!(matches!(
            dataset::synthetic_views(&read_back, root, clip),
            Err(ViewError::UnsupportedSource)
        ));
        let views = imported.views(clip).unwrap();
        assert_eq!(views.len(), 5);
        for (v, img) in views.iter().zip(&m.images) {
            assert_eq!(img.id, v.id());
            assert_eq!(v.decode().unwrap().width(), 384);
            let frustum = Frustum(v.camera());
            let mut keys = 0;
            for pt in &m.points {
                for obs in pt.observations.iter().filter(|o| o.image_id == img.id) {
                    assert_eq!(obs.keypoint_index as usize, keys);
                    let pixel = frustum.project(pt.xyz.into()).unwrap().pixel;
                    assert_eq!(pixel.to_array(), img.keypoints[keys]);
                    keys += 1;
                }
            }
            assert_eq!(keys, img.keypoints.len());
        }
        // A corrupt sample on the discarded track is still a hard error.
        data["tracks"][0][1]["xyz"][2] = json!(-1.);
        assert_eq!(read(&data).err().unwrap(), "behind camera");
        data["tracks"][0][1]["xyz"][2] = json!(32.);
        data["tracks"][1][1]["view"] = json!(0);
        assert_eq!(read(&data).err().unwrap(), "invalid correspondence");
        data["tracks"][0][1]["view"] = json!(0);
        assert_eq!(
            read(&data).err().unwrap(),
            "invalid physical anchor or slot order"
        );
        assert_eq!(
            import(
                b"invalid",
                root,
                ScalePolicy::AllowUnknown,
                Profile::Personal(&[0; 32])
            )
            .err()
            .unwrap(),
            "format"
        );
    }
}
