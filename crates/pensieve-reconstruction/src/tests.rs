use super::*;
use ScalePolicy::{AllowUnknown, RequireMetric};
use pensieve_scene::camera::{CameraError, Distortion};
use tempfile::TempDir;

const FIXTURE: &[u8] = include_bytes!("fixture.json");

fn fixture_root() -> TempDir {
    let root = tempfile::tempdir().unwrap();
    for (name, w, h) in [
        ("a.png", 80, 60),
        ("b.png", 128, 96),
        ("c.png", 80, 60),
        ("mask.png", 80, 60),
    ] {
        image::GrayImage::new(w, h)
            .save(root.path().join(name))
            .unwrap();
    }
    root
}

fn fixture() -> (TempDir, Reconstruction) {
    let root = fixture_root();
    let state = Reconstruction::from_json(FIXTURE, root.path(), RequireMetric).unwrap();
    (root, state)
}

#[test]
fn point_links_must_cover_each_keypoint_and_agree_in_both_directions() {
    let (root, model) = fixture();
    let a = Some(PointId(1234));
    let b = Some(PointId(9007199254740993));
    let import = |links| {
        Reconstruction::new_with_point_links(
            model.manifest().clone(),
            links,
            root.path(),
            RequireMetric,
        )
    };
    let valid = vec![vec![a, b], vec![a], vec![a, b]];
    assert_eq!(import(valid.clone()).unwrap(), model);
    for links in [
        vec![],
        vec![vec![a], vec![a], vec![a, b]],
        vec![vec![a, b], vec![a, None], vec![a, b]],
        vec![vec![a, b], vec![None], vec![a, b]],
        vec![vec![a, b], vec![b], vec![a, b]],
    ] {
        assert_eq!(import(links).unwrap_err().code, Code::PointLinkMismatch);
    }
    let mut sparse = model.manifest().clone();
    sparse.points.pop();
    let attempt = Reconstruction::new_with_point_links(sparse, valid, root.path(), RequireMetric);
    assert_eq!(attempt.unwrap_err().code, Code::PointLinkMismatch);
}

#[test]
fn admission_denies_before_discovery_launch_download_or_packaging() {
    use admission::{Action, Component, Denial, Reason, authorize};
    let root = tempfile::tempdir().unwrap();
    let manual = root.path().join("manual tool");
    std::fs::write(&manual, b"synthetic, never run").unwrap();
    let mut effects = 0;
    for component in [
        Component::Colmap,
        Component::Glomap,
        Component::LoopMap,
        Component::Ffmpeg,
    ] {
        for (action, reason) in [
            (Action::Invoke(None), Reason::NoInvocationGrant),
            (
                Action::Invoke(Some(manual.clone())),
                Reason::NoInvocationGrant,
            ),
            (Action::Format, Reason::NoFormatGrant),
            (Action::Download, Reason::NoRedistributionGrant),
            (Action::Bundle, Reason::NoRedistributionGrant),
        ] {
            let result = authorize(component, action.clone()).map(|_| effects += 1);
            assert_eq!(
                result,
                Err(Denial {
                    component,
                    action,
                    reason
                })
            );
        }
    }
    assert_eq!(effects, 0);
    assert_eq!(std::fs::read(&manual).unwrap(), b"synthetic, never run");
}

#[test]
fn admission_imports_reviewed_multicamera_result_with_all_solvers_disabled() {
    use admission::{Action, Component, Denial, Reason, authorize, import_reviewed};
    for solver in [Component::Colmap, Component::Glomap, Component::LoopMap] {
        assert_eq!(
            authorize(solver, Action::Invoke(None)).unwrap_err().reason,
            Reason::NoInvocationGrant
        );
    }
    let root = fixture_root();
    let state = import_reviewed(FIXTURE, root.path(), RequireMetric).unwrap();
    let data = state.manifest();
    assert_eq!(data.cameras.len(), 2);
    assert_eq!(data.frames.len(), 3);
    assert_eq!(data.points.len(), 2);
    assert_eq!(data.source, Source::Colmap);
    assert_eq!(data, &serde_json::from_slice::<Manifest>(FIXTURE).unwrap());
    // Even a valid manifest with identical provenance cannot grant itself rights.
    let mut other = data.clone();
    other.points.clear();
    let bytes = serde_json::to_vec(&other).unwrap();
    assert_eq!(
        import_reviewed(&bytes, root.path(), RequireMetric)
            .unwrap_err()
            .code,
        Code::Admission(Denial {
            component: Component::Pensieve,
            action: Action::Format,
            reason: Reason::UnreviewedResult
        })
    );
    image::GrayImage::from_pixel(80, 60, image::Luma([1]))
        .save(root.path().join("mask.png"))
        .unwrap();
    assert!(matches!(
        import_reviewed(FIXTURE, root.path(), RequireMetric)
            .unwrap_err()
            .code,
        Code::Admission(Denial {
            reason: Reason::UnreviewedResult,
            ..
        })
    ));
    std::fs::remove_file(root.path().join("mask.png")).unwrap();
    assert_eq!(
        import_reviewed(FIXTURE, root.path(), RequireMetric)
            .unwrap_err()
            .code,
        Code::MissingFile
    );
}

#[test]
fn every_field_and_reencoded_byte_survives() {
    let (root, mut state) = fixture();
    let parsed = state.manifest();
    assert_eq!(
        parsed.world_frame,
        WorldFrame::RightHandedXRightYDownZForward
    );
    assert_eq!(parsed.scale.meters_per_unit(), Ok(0.125));
    assert_eq!(parsed.points[1].id, PointId(9007199254740993));
    assert_eq!(parsed.points[1].error_px, 0.12345678901234568);
    assert_eq!(
        parsed.cameras[1]
            .calibration
            .intrinsics()
            .unwrap()
            .distortion(),
        Distortion::None
    );
    assert_eq!(
        parsed.cameras[0]
            .calibration
            .intrinsics()
            .unwrap()
            .distortion(),
        Distortion::OpenCv {
            k1: -0.125,
            k2: 0.01765432101234568,
            p1: 0.001,
            p2: -0.002
        }
    );
    let pose = parsed.frames[2].world_to_camera.pose().unwrap();
    let point = pose
        .world_to_camera()
        .transform_point3([1.0, 0.0, 5.0].into());
    assert!(point.abs_diff_eq([0.0, 1.0, 5.25].into(), 1e-14));
    let encoded = state.to_json().unwrap();
    assert_eq!(
        serde_json::from_slice::<serde_json::Value>(FIXTURE).unwrap(),
        serde_json::from_slice::<serde_json::Value>(&encoded).unwrap()
    );
    for source in [
        Source::Colmap,
        Source::Glomap,
        Source::LoopMap,
        Source::External("fixture".into()),
    ] {
        let mut input = state.manifest().clone();
        input.source = source;
        let expected = Reconstruction::new(input, root.path(), RequireMetric).unwrap();
        let first = expected.to_json().unwrap();
        state
            .replace_from_json(&first, root.path(), RequireMetric)
            .unwrap();
        assert_eq!(state, expected);
        assert_eq!(first, state.to_json().unwrap());
        assert!(state.manifest().frames[2].world_to_camera.translation[1].is_sign_negative());
    }
}

#[test]
fn unscaled_scene_round_trips_only_with_explicit_permission() {
    let (root, state) = fixture();
    let mut input = state.manifest().clone();
    input.scale = Scale::Unknown;
    assert_eq!(input.scale.meters_per_unit(), Err(ScaleError::Unknown));
    let unscaled = Reconstruction::new(input, root.path(), AllowUnknown).unwrap();
    let bytes = unscaled.to_json().unwrap();
    let decoded = Reconstruction::from_json(&bytes, root.path(), AllowUnknown).unwrap();
    assert_eq!(decoded, unscaled);
    assert_eq!(decoded.to_json().unwrap(), bytes);
}

// Each case starts with an independent, valid dataset. Verify the exact
// diagnostic and both structural and byte equality after rejected publication.
fn reject(edit: impl FnOnce(&mut Manifest, &Path), field: &str, code: Code) {
    let (root, mut active) = fixture();
    let previous = active.clone();
    let bytes = active.to_json().unwrap();
    let mut input = active.manifest().clone();
    edit(&mut input, root.path());
    let expected = Diagnostic {
        field: field.into(),
        code,
    };
    assert_eq!(
        input.validate(root.path(), RequireMetric),
        Err(expected.clone())
    );
    let candidate = serde_json::to_vec(&input).unwrap();
    let error = active
        .replace_from_json(&candidate, root.path(), RequireMetric)
        .unwrap_err();
    assert_eq!(error, expected);
    assert_eq!(active, previous);
    assert_eq!(active.to_json().unwrap(), bytes);
    println!("{error} (previous state preserved)");
}

#[test]
fn missing_original() {
    reject(
        |_, root| std::fs::remove_file(root.join("b.png")).unwrap(),
        "images[1].original.path",
        Code::MissingFile,
    );
}

#[test]
fn original_header_disallows_implicit_downsampling() {
    reject(
        |_, root| {
            image::GrayImage::new(40, 30)
                .save(root.join("a.png"))
                .unwrap()
        },
        "images[0].original.width",
        Code::FileSizeMismatch,
    );
}

#[test]
fn real_mask_header_is_checked() {
    reject(
        |_, root| {
            image::GrayImage::new(80, 59)
                .save(root.join("mask.png"))
                .unwrap()
        },
        "images[0].mask.height",
        Code::FileSizeMismatch,
    );
}

macro_rules! invalid {
    ($name:ident, $input:ident, $edit:expr, $field:literal, $code:expr) => {
        #[test]
        fn $name() {
            reject(
                |$input, _| {
                    $edit;
                },
                $field,
                $code,
            );
        }
    };
}

invalid!(
    dangling_image,
    m,
    m.frames[1].image_id = ImageId(111),
    "frames[1].image_id",
    Code::MissingImage(ImageId(111))
);
invalid!(
    dangling_camera,
    m,
    m.frames[0].camera_id = CameraId(222),
    "frames[0].camera_id",
    Code::MissingCamera(CameraId(222))
);
invalid!(
    duplicate_image,
    m,
    m.images[2].id = ImageId(42),
    "images[2].id",
    Code::DuplicateId
);
invalid!(
    duplicate_camera,
    m,
    m.cameras[1].id = CameraId(20),
    "cameras[1].id",
    Code::DuplicateId
);
invalid!(
    duplicate_point,
    m,
    m.points[1].id = PointId(1234),
    "points[1].id",
    Code::DuplicateId
);
invalid!(
    orphan_image,
    m,
    m.frames.remove(0),
    "images[2].id",
    Code::UnmappedImage
);
invalid!(
    orphan_camera,
    m,
    {
        let mut unused = m.cameras[0].clone();
        unused.id = CameraId(234);
        m.cameras.push(unused);
    },
    "cameras[2].id",
    Code::UnusedCamera
);
invalid!(
    ambiguous_mapping,
    m,
    m.frames.push(m.frames[1].clone()),
    "frames[3].image_id",
    Code::DuplicateFrame
);
invalid!(
    mask_width,
    m,
    m.images[0].mask.as_mut().unwrap().width = 79,
    "images[0].mask.width",
    Code::MaskSizeMismatch
);
invalid!(
    mask_height,
    m,
    m.images[0].mask.as_mut().unwrap().height = 61,
    "images[0].mask.height",
    Code::MaskSizeMismatch
);
invalid!(
    missing_mask,
    m,
    m.images[0].mask.as_mut().unwrap().path = "absent.png".into(),
    "images[0].mask.path",
    Code::MissingFile
);
invalid!(
    invalid_path,
    m,
    m.images[1].original.path = "../outside.png".into(),
    "images[1].original.path",
    Code::InvalidPath
);
invalid!(
    camera_size,
    m,
    m.cameras[0].calibration.height = 48,
    "images[1].original.height",
    Code::CameraSizeMismatch
);
invalid!(
    unknown_scale,
    m,
    m.scale = Scale::Unknown,
    "scale",
    Code::Scale(ScaleError::Unknown)
);
invalid!(
    zero_scale,
    m,
    m.scale = Scale::MetersPerUnit(0.0),
    "scale",
    Code::Scale(ScaleError::Invalid)
);
invalid!(
    negative_scale,
    m,
    m.scale = Scale::MetersPerUnit(-1.0),
    "scale",
    Code::Scale(ScaleError::Invalid)
);
invalid!(
    unknown_version,
    m,
    m.version = 2,
    "version",
    Code::UnsupportedVersion(2)
);
invalid!(
    empty_source_version,
    m,
    m.source_version.clear(),
    "source_version",
    Code::EmptySource
);
invalid!(
    invalid_focal,
    m,
    m.cameras[1].calibration.parameters[0] = 0.0,
    "cameras[1].calibration",
    Code::Camera(CameraError::FocalLength)
);
invalid!(
    missing_distortion,
    m,
    m.cameras[0].calibration.parameters.pop(),
    "cameras[0].calibration",
    Code::Camera(CameraError::ParameterCount {
        expected: 8,
        actual: 7
    })
);
invalid!(
    unsupported_model,
    m,
    m.cameras[0].calibration.model = "FISHEYE".into(),
    "cameras[0].calibration",
    Code::Camera(CameraError::UnsupportedCamera("FISHEYE".into()))
);
invalid!(
    invalid_rotation,
    m,
    m.frames[0].world_to_camera.rotation_wxyz = [0.0; 4],
    "frames[0].world_to_camera",
    Code::Camera(CameraError::Rotation)
);
invalid!(
    negative_error,
    m,
    m.points[0].error_px = -0.001,
    "points[0].error_px",
    Code::InvalidError
);
invalid!(
    dangling_observation,
    m,
    m.points[1].observations[0].image_id = ImageId(12),
    "points[1].observations[0].image_id",
    Code::MissingImage(ImageId(12))
);
invalid!(
    index_at_image_length,
    m,
    m.points[0].observations[1].keypoint_index = 1,
    "points[0].observations[1].keypoint_index",
    Code::KeypointOutOfBounds
);
invalid!(
    duplicate_observation,
    m,
    m.points[1].observations[0].keypoint_index = 0,
    "points[1].observations[0]",
    Code::DuplicateObservation
);
invalid!(
    off_image_keypoint,
    m,
    m.images[1].keypoints[0][0] = 128.0,
    "images[1].keypoints[0]",
    Code::InvalidKeypoint
);

#[test]
fn nonfinite_fields_fail_before_json_can_turn_them_into_null() {
    let (root, state) = fixture();
    let check = |edit: fn(&mut Manifest), field: &str, code: Code| {
        let mut input = state.manifest().clone();
        edit(&mut input);
        assert_eq!(
            Reconstruction::new(input, root.path(), AllowUnknown).unwrap_err(),
            Diagnostic {
                field: field.into(),
                code
            }
        );
    };
    check(
        |m| m.scale = Scale::MetersPerUnit(f64::NAN),
        "scale",
        Code::Scale(ScaleError::Invalid),
    );
    check(
        |m| m.cameras[0].calibration.parameters[4] = f64::NAN,
        "cameras[0].calibration",
        Code::Camera(CameraError::DistortionCoefficients),
    );
    check(
        |m| m.frames[1].world_to_camera.translation[0] = f64::INFINITY,
        "frames[1].world_to_camera",
        Code::Camera(CameraError::Translation),
    );
    check(
        |m| m.points[0].xyz[1] = f64::NEG_INFINITY,
        "points[0].xyz",
        Code::InvalidPosition,
    );
}

#[test]
fn future_schema_is_diagnosed_before_v1_fields() {
    let (root, mut state) = fixture();
    let before = state.to_json().unwrap();
    let error = state
        .replace_from_json(
            br#"{"new_layout":[],"version":3}"#,
            root.path(),
            RequireMetric,
        )
        .unwrap_err();
    assert_eq!(
        error,
        Diagnostic::new("version", Code::UnsupportedVersion(3))
    );
    assert_eq!(state.to_json().unwrap(), before);
}

#[test]
fn unsupported_axes_and_malformed_data_do_not_replace_the_snapshot() {
    let (root, mut state) = fixture();
    let before = state.to_json().unwrap();
    let mut raw: serde_json::Value = serde_json::from_slice(FIXTURE).unwrap();
    raw["world_frame"] = "LeftHanded".into();
    let error = state
        .replace_from_json(
            &serde_json::to_vec(&raw).unwrap(),
            root.path(),
            AllowUnknown,
        )
        .unwrap_err();
    assert_eq!(
        error,
        Diagnostic::new("world_frame", Code::UnsupportedWorldFrame)
    );
    assert_eq!(state.to_json().unwrap(), before);
    raw["world_frame"] = "RightHandedXRightYDownZForward".into();
    raw["images"][0]["extra"] = true.into();
    for input in [
        serde_json::to_vec(&raw).unwrap(),
        before[..before.len() - 1].to_vec(),
    ] {
        let error = state
            .replace_from_json(&input, root.path(), AllowUnknown)
            .unwrap_err();
        assert!(matches!(
            error.code,
            Code::Json {
                line: 1..,
                column: 1..,
                ..
            }
        ));
        assert_eq!(state.to_json().unwrap(), before);
    }
}
