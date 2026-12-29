use pensieve_editor::{document::*, *};
use pensieve_engine::{LearningRates, PackedGaussians, TrainingSample};
use pensieve_project::*;
use pensieve_reconstruction as rec;
use pensieve_scene::{AssetId, AssetPoints, EditMasks, PointVersion, StablePointId as Id};
use sha2::{Digest, Sha256};
use std::{collections::BTreeSet, path::Path, sync::Arc};

pub const SOURCE: PointVersion = PointVersion {
    asset: AssetId(7),
    data: 2,
    topology: 0,
};
pub const ANCESTOR: PointVersion = PointVersion { data: 1, ..SOURCE };
pub const MERGED: PointVersion = PointVersion {
    asset: AssetId(30),
    data: 0,
    topology: 0,
};
pub const MAIN: &str = "scenes/main.json";
pub const HISTORY: &str = "history/commands.json";

fn records(p: &mut Project, base: &Path) -> Vec<Run> {
    let image = rec::ImageId(1);
    let camera = rec::CameraId(9);
    image::RgbImage::new(8, 8)
        .save(base.join("one.png"))
        .unwrap();
    let manifest = rec::Manifest {
        version: 1,
        source: rec::Source::Colmap,
        source_version: "3.11".into(),
        world_frame: rec::WorldFrame::RightHandedXRightYDownZForward,
        scale: rec::Scale::Unknown,
        images: vec![rec::Image {
            id: image,
            original: rec::Raster {
                path: "one.png".into(),
                width: 8,
                height: 8,
            },
            mask: None,
            keypoints: vec![],
        }],
        cameras: vec![rec::Camera {
            id: camera,
            calibration: rec::Calibration {
                width: 8,
                height: 8,
                model: "PINHOLE".into(),
                parameters: vec![8., 8., 4., 4.],
            },
        }],
        frames: vec![rec::Frame {
            image_id: image,
            camera_id: camera,
            world_to_camera: rec::WorldToCamera {
                rotation_wxyz: [1., 0., 0., 0.],
                translation: [0.; 3],
            },
        }],
        points: vec![],
    };
    let model = rec::Reconstruction::new(manifest, base, rec::ScalePolicy::AllowUnknown).unwrap();
    p.save_dataset(
        "photos",
        &model,
        base,
        Sampling {
            image_scale: 1.,
            train: vec![image],
            validation: vec![],
            sample_to_image: vec![image],
        },
    )
    .unwrap();
    let mut runs = vec![];
    for (run_id, parent_run) in [("10", None), ("20", Some("10"))] {
        let r = Run {
            config: RunConfig {
                run_id: run_id.into(),
                dataset_id: "photos".into(),
                scale: rec::Scale::Unknown,
                resolution: [8, 8],
                sample_to_image: vec![image],
                sample: TrainingSample(0),
                max_steps: 8,
                rates: LearningRates {
                    position: 0.001,
                    rotation: 0.002,
                    scale: 0.003,
                    color_dc: 0.004,
                    color_rest: 0.005,
                    opacity: 0.006,
                },
                branch: format!("branch-{run_id}"),
                parent_run: parent_run.map(str::to_owned),
            },
            metrics: vec![Metric {
                step: 2,
                loss: 0.42,
                psnr: 34.,
                point_count: 8,
                learning_rate: 0.01,
                timestamp_ms: 22,
            }],
            evaluations: vec![Evaluation {
                step: 2,
                loss: 0.1,
                psnr: 34.,
                ssim: 0.94,
                timestamp_ms: 23,
            }],
        };
        p.save_run(&r).unwrap();
        runs.insert(0, r);
    }
    runs
}

fn workflow(p: &mut Project, base: &Path, points: &AssetPoints) -> (Workflow, Vec<Run>) {
    let runs = records(p, base);
    let model = points.parameters();
    let mut bytes = vec![];
    for n in [model.len(), model.sh_count()] {
        bytes.extend((n as u64).to_le_bytes());
    }
    for field in [model.transforms(), model.sh(), model.opacity_logits()] {
        bytes.extend(field.iter().flat_map(|v| v.to_le_bytes()));
    }
    let ids = points.history()[0].ids();
    let ids_sha256 = Sha256::digest(
        ids.iter()
            .flat_map(|v| v.0.to_le_bytes())
            .collect::<Vec<_>>(),
    )
    .into();
    let baseline = Baseline {
        source_run: 10,
        source_record_sha256: sha(b"source"),
        checkpoint_sha256: sha(b"checkpoint"),
        version: SOURCE,
        parameter_sha256: sha(bytes),
        ids_sha256,
        step: 2,
    };
    let rows: Vec<_> = (0..ids.len()).collect();
    let lineage = Lineage {
        baseline_sha256: sha(serde_json::to_vec(&baseline).unwrap()),
        history_version: 1,
        history_cursor: 1,
        history_sha256: sha(b"commands"),
        stack_sha256: sha(b"stack"),
        bake_sha256: sha(b"bake"),
        mapping_sha256: sha(serde_json::to_vec(&(&rows, ids)).unwrap()),
        source_rows: rows,
    };
    (
        Workflow {
            stage: Stage::Edit,
            dataset: Some("photos".into()),
            active_run: Some("20".into()),
            retrain: Some(Retrain {
                run: 20,
                baseline,
                lineage,
            }),
        },
        runs,
    )
}

pub fn sha(bytes: impl AsRef<[u8]>) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

pub fn model(n: usize) -> PackedGaussians {
    PackedGaussians::from_parts(
        n,
        1,
        [0.1, 0.2, 2., 1., 0., 0., 0., -2., -2., -2.].repeat(n),
        [0.1, 0.3, 0.5].repeat(n),
        vec![0.5; n],
    )
    .unwrap()
}

fn scene() -> Scene {
    let mut group = Node::new(90, None, "Models", Kind::Group);
    group.local.translation = [2., 0., 0.];
    let mut inner = Node::new(70, Some(90), "Assembly", Kind::Group);
    inner.local.translation = [0., 3., 0.];
    let mut inst = Instance::new(SOURCE);
    inst.selections
        .insert("Roof".into(), BTreeSet::from([Id(1), Id(5)]));
    inst.tint = [200, 210, 220];
    inst.opacity = 191;
    let mut edited = Node::new(8, Some(70), "Edited", Kind::Instance(inst));
    edited.local.translation = [0., 0., 4.];
    let mut blocked = Node::new(6, Some(90), "Hidden", Kind::Group);
    blocked.visible = false;
    blocked.locked = true;
    let instance = |id, parent| {
        Node::new(
            id,
            Some(parent),
            "Linked",
            Kind::Instance(Instance::new(SOURCE)),
        )
    };
    let camera = Calibration {
        size: [256, 128],
        model: "OPENCV".into(),
        parameters: vec![200., 201., 128., 64., 0.01234567891234567, 0., 0., -0.002],
        rotation_wxyz: [1., 0., 0.125, 0.],
        translation: [0., -0.25, 2.],
        clip: [0.1, 100.],
    };
    Scene {
        id: 170,
        nodes: vec![
            group,
            inner,
            edited,
            instance(4, 90),
            instance(3, 90),
            blocked,
            instance(5, 6),
            Node::new(10, None, "A", Kind::Camera(Some(camera))),
            Node::new(11, None, "B", Kind::Camera(None)),
            Node::new(9, None, "crop", Kind::CropVolume),
        ],
        animations: [(1, vec![10, 11, 10])].into(),
        selected: Some(8),
        preview: Some(8),
        camera: Some(10),
    }
}

pub fn fixture(path: &Path) -> (Project, Document, Workflow, Vec<Run>) {
    let (mut p, d, w, runs) = unsaved_fixture(path);
    p.save_scene(&d, &w).unwrap();
    (p, d, w, runs)
}

pub fn unsaved_fixture(path: &Path) -> (Project, Document, Workflow, Vec<Run>) {
    let mut p = Project::create(path, "case", "Case").unwrap();
    assert!(p.load_scene().unwrap().is_none());
    let points = Arc::new(AssetPoints::trained(SOURCE.asset, model(8), 2).unwrap());
    let (w, runs) = workflow(&mut p, path.parent().unwrap(), &points);
    let previous = AssetPoints::trained(SOURCE.asset, model(8), 1).unwrap();
    p.save_gaussian_asset(&previous, Default::default(), 3)
        .unwrap();
    let index = p
        .save_gaussian_asset(
            &points,
            AssetLineage {
                parent_version: Some(ANCESTOR),
                sources: vec![],
            },
            3,
        )
        .unwrap();
    assert!(index.chunks.iter().all(|chunk| chunk.owner == ANCESTOR));
    let unused = Arc::new(AssetPoints::fresh(AssetId(200), model(4)).unwrap());
    let mut d = Document::new(scene(), [points, unused.clone()]).unwrap();
    assert_eq!(d.collect(), 1);
    assert_eq!(Arc::strong_count(&unused), 1);
    let target = d.target(8).unwrap();
    assert!(d.target(5).is_err());
    d.select(8, [Id(1), Id(5)].into()).unwrap();
    let mut transform = Transform::default();
    transform.translation[0] = 0.3;
    let modifiers = [
        Modifier::translate([0.1, 0., 0.]).unwrap(),
        Modifier::scale([1.02; 3]).unwrap(),
        Modifier::Transform(transform),
        Modifier::Crop(
            CropVolume::boxed(Default::default(), [5.; 3], CropKeep::KeepInside).unwrap(),
        ),
        Modifier::Hide,
        Modifier::LogicalDelete,
        Modifier::noise_removal(0.5, 1.).unwrap(),
        Modifier::ColorCorrection(ColorCorrection::new([1.2; 3], 0.1, 0.9, 1.).unwrap()),
        Modifier::OpacityAdjustment(OpacityAdjustment::new(0.75, 0.01).unwrap()),
    ];
    for (k, v) in modifiers.into_iter().enumerate() {
        let mut node = ModifierNode::new(ModifierId(k as u64), v);
        node.scope = match k {
            4 | 5 => ModifierScope::ids([Id(k as u64)]),
            6 => ModifierScope::Mask(ModifierMask::Visibility),
            1 => ModifierScope::Mask(ModifierMask::Selection),
            _ => ModifierScope::All,
        };
        d.modify(ModifierAdjustment::Add {
            target,
            node,
            merge_key: None,
        })
        .unwrap();
    }
    use ModifierAdjustment::*;
    for change in [
        SetScope {
            target,
            modifier: ModifierId(4),
            scope: ModifierScope::ids([Id(2), Id(4)]),
            merge_key: None,
        },
        SetEnabled {
            target,
            modifier: ModifierId(5),
            enabled: false,
            merge_key: None,
        },
        Reorder {
            target,
            modifier: ModifierId(8),
            index: 0,
            merge_key: None,
        },
        SortDefault {
            target,
            merge_key: None,
        },
        Reorder {
            target,
            modifier: ModifierId(7),
            index: 0,
            merge_key: None,
        },
        SetStackEnabled {
            target,
            enabled: false,
            merge_key: None,
        },
        SetStackEnabled {
            target,
            enabled: true,
            merge_key: None,
        },
    ] {
        d.modify(change).unwrap();
    }
    let merged = Arc::new(
        AssetPoints::new(
            MERGED.asset,
            model(16),
            EditMasks::new(16).unwrap(),
            u32::MAX.into(),
        )
        .unwrap(),
    );
    let inherited = merged.history()[0]
        .ids()
        .iter()
        .enumerate()
        .map(|(row, &target)| (target, Id(row as u64 % 8 + 1)))
        .collect();
    p.save_gaussian_asset(
        &merged,
        AssetLineage {
            parent_version: None,
            sources: vec![AssetSource {
                version: SOURCE,
                inherited,
            }],
        },
        4,
    )
    .unwrap();
    d.merge(
        Merge {
            inputs: vec![(3, SOURCE), (4, SOURCE)],
            output: MERGED,
            node: 20,
            parent: Some(90),
            name: "Merged 30".into(),
        },
        merged,
    )
    .unwrap();
    d.select(20, [Id(u64::from(u32::MAX) + 1)].into()).unwrap();
    assert!(d.undo().unwrap() && d.undo().unwrap());
    d.select(8, [Id(2)].into()).unwrap();
    d.modify(Remove {
        target,
        modifier: ModifierId(8),
        merge_key: None,
    })
    .unwrap();
    assert!(d.undo().unwrap());
    assert_eq!(d.history().tips, [19, 21]);
    assert_eq!((d.history().branch, d.history().cursor), (1, 20));
    assert_eq!(
        d.references()[&MERGED],
        References {
            instances: 0,
            history: 2
        }
    );
    assert_eq!(d.collect(), 0);
    (p, d, w, runs)
}

// During the paired Metal run read the previous process's actual publications,
// pass through #169 and the atomic project writer, and hand the cold result
// back to a fresh GPU process for comparison against its live reference.
pub fn gpu_handoff(dir: &Path) {
    type Planes = (PointVersion, u64, Vec<f32>, Vec<f32>, Vec<f32>);
    let read = |name: &str| std::fs::read(dir.join(name)).unwrap();
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("gpu.pensieve");
    let expected;
    {
        let mut project = Project::create(&path, "metal", "Metal").unwrap();
        let runs = records(&mut project, tmp.path());
        let [source, merged]: [Planes; 2] = serde_json::from_slice(&read("models.json")).unwrap();
        let checkpoint: Planes = serde_json::from_slice(&read("checkpoint.json")).unwrap();
        let (baseline, lineage) = serde_json::from_slice(&read("lineage.json")).unwrap();
        let workflow = Workflow {
            stage: Stage::Edit,
            dataset: Some("photos".into()),
            active_run: Some("20".into()),
            retrain: Some(Retrain {
                run: 20,
                baseline,
                lineage,
            }),
        };
        let convert = |(v, last, t, sh, o): Planes| {
            let n = o.len();
            let model = PackedGaussians::from_parts(n, sh.len() / n / 3, t, sh, o).unwrap();
            let mut snapshot =
                AssetPoints::new(v.asset, model, EditMasks::new(n).unwrap(), last - n as u64)
                    .unwrap()
                    .snapshot_at(PointVersion {
                        asset: v.asset,
                        topology: 0,
                        data: 0,
                    })
                    .unwrap();
            snapshot.version = v;
            Arc::new(AssetPoints::restore(snapshot).unwrap())
        };
        let [source, merged, checkpoint] = [source, merged, checkpoint].map(convert);
        let (root, history) = serde_json::from_slice(&read("commands.json")).unwrap();
        let doc = Document::restore(root, history, [source.clone(), merged.clone()]).unwrap();
        for points in [&source, &checkpoint] {
            project
                .save_gaussian_asset(points, Default::default(), 2)
                .unwrap();
        }
        let map = doc.live().merge_map(merged.version()).unwrap();
        let inherited = merged.history()[0]
            .ids()
            .iter()
            .map(|&id| (id, map.source(id).unwrap().stable))
            .collect();
        project
            .save_gaussian_asset(
                &merged,
                AssetLineage {
                    parent_version: None,
                    sources: vec![AssetSource {
                        version: source.version(),
                        inherited,
                    }],
                },
                3,
            )
            .unwrap();
        project.save_scene(&doc, &workflow).unwrap();
        expected = (workflow, runs, doc.live().scene().clone(), doc.references());
    }
    let Workspace {
        document,
        workflow,
        runs,
        protected,
        ..
    } = Project::open_workspace(&path).unwrap().1.unwrap();
    assert_eq!(protected.len(), 3);
    let bytes = serde_json::to_vec(&(document.root(), document.history())).unwrap();
    assert_eq!(bytes, read("commands.json"));
    assert_eq!(
        (
            workflow,
            runs,
            document.live().scene().clone(),
            document.references()
        ),
        expected
    );
    std::fs::write(dir.join("restored.json"), &bytes).unwrap();
    println!(
        "METAL_TO_DISK restored_bytes={} protected={} differences=0",
        bytes.len(),
        protected.len()
    );
}
