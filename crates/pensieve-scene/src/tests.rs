use super::{
    AnimationId, AssetId, DatasetId, GraphError, NodeKind, ObjectId, Project, SceneId, SceneNode,
    SceneNodeId, TrainingRunId,
};
use GraphError::{
    Cycle, Duplicate, EmptyCameraPath, ExpectedCamera, ExpectedGroup, Missing, NoOp, Referenced,
    SelfParent,
};
use NodeKind::{Camera, CropVolume, Group, Instance};
use ObjectId::{Animation, Asset, Dataset, Node, TrainingRun};

const ENV: SceneNodeId = SceneNodeId(10);
const FOREST: SceneNodeId = SceneNodeId(20);
const GROVE: SceneNodeId = SceneNodeId(30);
const TREE: SceneNodeId = SceneNodeId(1);
const OTHER_TREE: SceneNodeId = SceneNodeId(2);
const NEAR: SceneNodeId = SceneNodeId(50);
const FAR: SceneNodeId = SceneNodeId(40);
const CROP: SceneNodeId = SceneNodeId(60);
const NEW: SceneNodeId = SceneNodeId(99);

fn node(name: &str, kind: NodeKind, parent: Option<SceneNodeId>) -> SceneNode {
    SceneNode {
        name: name.into(),
        kind,
        parent,
    }
}

fn project() -> Project {
    let mut project = Project::new(SceneId(1));
    project.add_dataset(DatasetId(1), "Street").unwrap();
    project.add_dataset(DatasetId(2), "Park").unwrap();
    project.add_asset(AssetId(1), "Truck").unwrap();
    project.add_asset(AssetId(2), "Building").unwrap();
    project.add_asset(AssetId(3), "Tree").unwrap();
    for (id, data) in [
        (ENV, node("Environment", Group, None)),
        (FOREST, node("Forest", Group, Some(ENV))),
        (GROVE, node("Grove", Group, Some(FOREST))),
        (TREE, node("Oak", Instance(AssetId(3)), Some(GROVE))),
        (OTHER_TREE, node("Oak 2", Instance(AssetId(3)), Some(GROVE))),
        (NEAR, node("Near", Camera, None)),
        (FAR, node("Far", Camera, Some(ENV))),
        (CROP, node("Bounds", CropVolume, Some(ENV))),
    ] {
        project.add_node(id, data).unwrap();
    }
    for id in [1, 2] {
        project
            .add_training_run(TrainingRunId(id), DatasetId(id), AssetId(id))
            .unwrap();
    }
    project
        .add_animation(AnimationId(1), vec![NEAR, FAR, NEAR])
        .unwrap();
    project
}

#[track_caller]
fn rejected<T: std::fmt::Debug>(
    project: &mut Project,
    expected: GraphError,
    edit: impl FnOnce(&mut Project) -> Result<T, GraphError>,
) {
    let before = project.clone();
    let result = edit(project);
    assert_eq!(*project, before);
    assert_eq!(result.unwrap_err(), expected);
}

#[test]
fn resolves_runs_instances_and_ordered_camera_visits() {
    let p = project();
    assert_eq!(p.scene_id(), SceneId(1));
    assert_eq!(
        (
            p.datasets().len(),
            p.assets().len(),
            p.training_runs().len()
        ),
        (2, 3, 2)
    );
    for (id, dataset, asset) in [(1, "Street", "Truck"), (2, "Park", "Building")] {
        let run = &p.training_runs()[&TrainingRunId(id)];
        assert_eq!(p.datasets()[&run.dataset].name, dataset);
        assert_eq!(p.assets()[&run.asset].name, asset);
    }
    for id in [TREE, OTHER_TREE] {
        let Instance(asset) = p.nodes()[&id].kind else {
            panic!("expected instance")
        };
        assert_eq!(p.assets()[&asset].name, "Tree");
    }
    assert_eq!(p.nodes()[&CROP].kind, CropVolume);
    let path = &p.animations()[&AnimationId(1)].camera_path;
    assert_eq!(path, &[NEAR, FAR, NEAR]);
    assert!(path.iter().all(|id| p.nodes()[id].kind == Camera));
}

fn order(p: &Project) -> Vec<SceneNodeId> {
    p.preorder().map(|(id, _)| id).collect()
}

#[test]
fn preorder_tracks_moves_of_entire_subtrees_and_detach_to_root() {
    let mut p = project();
    assert_eq!(
        order(&p),
        [ENV, FOREST, GROVE, TREE, OTHER_TREE, FAR, CROP, NEAR]
    );
    p.reparent(GROVE, None).unwrap();
    assert_eq!(
        order(&p),
        [ENV, FOREST, FAR, CROP, GROVE, TREE, OTHER_TREE, NEAR]
    );
    p.reparent(ENV, Some(GROVE)).unwrap();
    assert_eq!(p.nodes()[&ENV].parent, Some(GROVE));
    assert_eq!(
        order(&p),
        [GROVE, TREE, OTHER_TREE, ENV, FOREST, FAR, CROP, NEAR]
    );
}

#[test]
fn explicit_sibling_order_reorders_and_cross_group_moves_atomically() {
    let mut p = project();
    assert_eq!(
        order(&p),
        [ENV, FOREST, GROVE, TREE, OTHER_TREE, FAR, CROP, NEAR]
    );
    p.reorder(OTHER_TREE, 0).unwrap();
    assert_eq!(
        order(&p),
        [ENV, FOREST, GROVE, OTHER_TREE, TREE, FAR, CROP, NEAR]
    );
    p.reparent_with_index(NEAR, Some(ENV), 0).unwrap();
    assert_eq!(
        order(&p),
        [ENV, NEAR, FOREST, GROVE, OTHER_TREE, TREE, FAR, CROP]
    );
    rejected(&mut p, NoOp, |p| p.reorder(NEAR, 0));
    rejected(
        &mut p,
        Cycle {
            node: ENV,
            parent: GROVE,
        },
        |p| p.reparent_with_index(ENV, Some(GROVE), 0),
    );
}

#[test]
fn reparent_to_the_same_parent_is_a_no_op_and_preserves_order() {
    let mut p = project();
    let before = order(&p);
    rejected(&mut p, NoOp, |p| p.reparent(OTHER_TREE, Some(GROVE)));
    assert_eq!(order(&p), before);
}

#[test]
fn removing_the_last_child_removes_empty_sibling_order_entry() {
    let mut p = Project::new(SceneId(1));
    p.add_node(SceneNodeId(2), node("Group", Group, None))
        .unwrap();
    p.add_node(SceneNodeId(3), node("Child", Group, Some(SceneNodeId(2))))
        .unwrap();
    p.remove_node(SceneNodeId(3)).unwrap();
    assert!(!p.order.contains_key(&Some(SceneNodeId(2))));
    p.remove_node(SceneNodeId(2)).unwrap();
    assert!(!p.order.contains_key(&None));
}

#[test]
fn reparenting_the_last_child_removes_empty_source_order_entry() {
    let mut p = Project::new(SceneId(1));
    p.add_node(SceneNodeId(2), node("Source", Group, None))
        .unwrap();
    p.add_node(SceneNodeId(3), node("Target", Group, None))
        .unwrap();
    p.add_node(SceneNodeId(4), node("Child", Group, Some(SceneNodeId(2))))
        .unwrap();

    let mut expected = Project::new(SceneId(1));
    expected
        .add_node(SceneNodeId(2), node("Source", Group, None))
        .unwrap();
    expected
        .add_node(SceneNodeId(3), node("Target", Group, None))
        .unwrap();
    expected
        .add_node(SceneNodeId(4), node("Child", Group, Some(SceneNodeId(3))))
        .unwrap();

    p.reparent_with_index(SceneNodeId(4), Some(SceneNodeId(3)), 0)
        .unwrap();

    assert!(!p.order.contains_key(&Some(SceneNodeId(2))));
    assert_eq!(p, expected);
}

#[test]
fn duplicate_ids_cannot_replace_any_record() {
    let mut p = project();
    rejected(&mut p, Duplicate(Dataset(DatasetId(1))), |p| {
        p.add_dataset(DatasetId(1), "Other")
    });
    rejected(&mut p, Duplicate(Asset(AssetId(1))), |p| {
        p.add_asset(AssetId(1), "Other")
    });
    rejected(&mut p, Duplicate(Node(NEAR)), |p| {
        p.add_node(NEAR, node("Other", CropVolume, None))
    });
    rejected(&mut p, Duplicate(TrainingRun(TrainingRunId(1))), |p| {
        p.add_training_run(TrainingRunId(1), DatasetId(2), AssetId(2))
    });
    rejected(&mut p, Duplicate(Animation(AnimationId(1))), |p| {
        p.add_animation(AnimationId(1), vec![FAR])
    });
}

#[test]
fn run_requires_dataset() {
    rejected(&mut project(), Missing(Dataset(DatasetId(3))), |p| {
        p.add_training_run(TrainingRunId(3), DatasetId(3), AssetId(3))
    });
}

#[test]
fn run_requires_asset() {
    rejected(&mut project(), Missing(Asset(AssetId(4))), |p| {
        p.add_training_run(TrainingRunId(3), DatasetId(1), AssetId(4))
    });
}

#[test]
fn instance_requires_asset() {
    rejected(&mut project(), Missing(Asset(AssetId(4))), |p| {
        p.add_node(NEW, node("Instance", Instance(AssetId(4)), Some(ENV)))
    });
}

#[test]
fn parent_and_reparent_subject_must_exist() {
    let mut p = project();
    let absent = SceneNodeId(100);
    rejected(&mut p, Missing(Node(absent)), |p| {
        p.add_node(NEW, node("Group", Group, Some(absent)))
    });
    rejected(&mut p, Missing(Node(absent)), |p| {
        p.reparent(FOREST, Some(absent))
    });
    rejected(&mut p, Missing(Node(absent)), |p| p.reparent(absent, None));
}

#[test]
fn only_groups_accept_children() {
    for leaf in [TREE, NEAR, CROP] {
        let mut p = project();
        rejected(&mut p, ExpectedGroup(leaf), |p| {
            p.add_node(NEW, node("Child", Group, Some(leaf)))
        });
        rejected(&mut p, ExpectedGroup(leaf), |p| p.reparent(FAR, Some(leaf)));
    }
}

#[test]
fn insertion_detects_self_parent_before_lookup() {
    rejected(&mut project(), SelfParent(NEW), |p| {
        p.add_node(NEW, node("Loop", Group, Some(NEW)))
    });
}

#[test]
fn reparent_rejects_self_and_descendants_at_multiple_depths() {
    let mut p = project();
    rejected(&mut p, SelfParent(ENV), |p| p.reparent(ENV, Some(ENV)));
    for parent in [FOREST, GROVE] {
        rejected(&mut p, Cycle { node: ENV, parent }, |p| {
            p.reparent(ENV, Some(parent))
        });
    }
}

#[test]
fn deep_chain_traverses_and_rejects_back_edge_without_recursion() {
    let mut p = Project::new(SceneId(1));
    let mut parent = None;
    for id in 1..=4096 {
        p.add_node(SceneNodeId(id), node("Group", Group, parent))
            .unwrap();
        parent = Some(SceneNodeId(id));
    }
    assert!(
        p.preorder()
            .map(|(id, _)| id)
            .eq((1..=4096).map(SceneNodeId))
    );
    let root = SceneNodeId(1);
    let leaf = SceneNodeId(4096);
    rejected(
        &mut p,
        Cycle {
            node: root,
            parent: leaf,
        },
        |p| p.reparent(root, Some(leaf)),
    );
}

#[test]
fn path_requires_existing_nodes_even_after_valid_prefix() {
    rejected(&mut project(), Missing(Node(NEW)), |p| {
        p.add_animation(AnimationId(2), vec![FAR, NEW])
    });
}

#[test]
fn path_requires_cameras_only() {
    for invalid in [ENV, TREE, CROP] {
        rejected(&mut project(), ExpectedCamera(invalid), |p| {
            p.add_animation(AnimationId(2), vec![NEAR, invalid, FAR])
        });
    }
    rejected(&mut project(), EmptyCameraPath(AnimationId(2)), |p| {
        p.add_animation(AnimationId(2), vec![])
    });
}

#[test]
fn training_run_protects_dataset_and_asset_until_removed() {
    let mut p = project();
    let by = TrainingRun(TrainingRunId(1));
    rejected(
        &mut p,
        Referenced {
            target: Dataset(DatasetId(1)),
            by,
        },
        |p| p.remove_dataset(DatasetId(1)),
    );
    rejected(
        &mut p,
        Referenced {
            target: Asset(AssetId(1)),
            by,
        },
        |p| p.remove_asset(AssetId(1)),
    );
    p.remove_training_run(TrainingRunId(1)).unwrap();
    p.remove_dataset(DatasetId(1)).unwrap();
    p.remove_asset(AssetId(1)).unwrap();
    assert!(!p.training_runs().contains_key(&TrainingRunId(1)));
    assert!(!p.datasets().contains_key(&DatasetId(1)));
    assert!(!p.assets().contains_key(&AssetId(1)));
}

#[test]
fn every_instance_protects_its_asset_and_parent() {
    let mut p = project();
    for id in [TREE, OTHER_TREE] {
        let by = Node(id);
        rejected(
            &mut p,
            Referenced {
                target: Asset(AssetId(3)),
                by,
            },
            |p| p.remove_asset(AssetId(3)),
        );
        rejected(
            &mut p,
            Referenced {
                target: Node(GROVE),
                by,
            },
            |p| p.remove_node(GROVE),
        );
        p.remove_node(id).unwrap();
    }
    p.remove_asset(AssetId(3)).unwrap();
    p.remove_node(GROVE).unwrap();
    assert_eq!(order(&p), [ENV, FOREST, FAR, CROP, NEAR]);
}

#[test]
fn animation_protects_each_camera() {
    let mut p = project();
    for id in [NEAR, FAR] {
        rejected(
            &mut p,
            Referenced {
                target: Node(id),
                by: Animation(AnimationId(1)),
            },
            |p| p.remove_node(id),
        );
    }
    p.remove_animation(AnimationId(1)).unwrap();
    p.remove_node(FAR).unwrap();
    assert!(!p.animations().contains_key(&AnimationId(1)));
    assert!(!p.nodes().contains_key(&FAR));
}

#[test]
fn removing_unknown_ids_is_atomic() {
    let mut p = project();
    rejected(&mut p, Missing(Dataset(DatasetId(99))), |p| {
        p.remove_dataset(DatasetId(99))
    });
    rejected(&mut p, Missing(Asset(AssetId(99))), |p| {
        p.remove_asset(AssetId(99))
    });
    rejected(&mut p, Missing(Node(NEW)), |p| p.remove_node(NEW));
    rejected(&mut p, Missing(TrainingRun(TrainingRunId(99))), |p| {
        p.remove_training_run(TrainingRunId(99))
    });
    rejected(&mut p, Missing(Animation(AnimationId(99))), |p| {
        p.remove_animation(AnimationId(99))
    });
}

#[test]
fn local_transform_applies_scale_then_rotation_then_position() {
    use super::LocalTransform;
    use glam::{Mat4, Vec3};

    assert_eq!(LocalTransform::default().matrix(), Mat4::IDENTITY);
    let local = LocalTransform::from_trs([10., 20., 30.], [0., 0., 1., 1.], [2., 3., 4.])
        .unwrap()
        .matrix();
    for (input, expected) in [
        (Vec3::ZERO, [10., 20., 30.]),
        (Vec3::X, [10., 22., 30.]),
        (Vec3::Y, [7., 20., 30.]),
        (Vec3::Z, [10., 20., 34.]),
    ] {
        assert!(
            local
                .transform_point3(input)
                .abs_diff_eq(expected.into(), 1e-5)
        );
    }
    for invalid in [0., f32::NAN, f32::INFINITY, f32::MAX] {
        assert!(LocalTransform::from_trs([0.; 3], [invalid; 4], [1.; 3]).is_none());
    }
    let identity = [0., 0., 0., 1.];
    assert!(LocalTransform::from_trs([f32::NAN; 3], identity, [1.; 3]).is_none());
    assert!(LocalTransform::from_trs([0.; 3], identity, [f32::INFINITY; 3]).is_none());
}

#[test]
fn only_instances_have_overrides_and_reused_ids_start_fresh() {
    use super::InstanceState;
    let mut p = project();
    let hidden = InstanceState {
        visible: false,
        opacity: 25,
        tint: [3, 4, 5],
        ..Default::default()
    };
    p.set_instance(TREE, hidden).unwrap();
    for id in [ENV, NEAR, CROP] {
        rejected(&mut p, GraphError::ExpectedInstance(id), |p| {
            p.set_instance(id, hidden)
        });
    }
    rejected(&mut p, Missing(Node(NEW)), |p| p.set_instance(NEW, hidden));
    rejected(&mut p, Duplicate(Node(TREE)), |p| {
        p.add_node(TREE, node("replace", Camera, None))
    });
    p.reparent(TREE, None).unwrap();
    assert_eq!(p.instance(TREE), Ok(&hidden));
    assert_eq!(p.instance(OTHER_TREE), Ok(&InstanceState::default()));
    let old = p.remove_node(TREE).unwrap();
    assert_eq!(p.instance(TREE), Err(Missing(Node(TREE))));
    p.add_node(TREE, old).unwrap();
    assert_eq!(p.instance(TREE), Ok(&InstanceState::default()));
}
