//! One registered device per process. The fixture is one synthetic SH0 point.
use super::*;
use crate::{AllocationFault, AllocationKind, Budget, Source, label};
use pensieve_scene::{LocalTransform, ObjectId};
use std::{sync::mpsc, time::Duration};

const TREE: AssetId = AssetId(1);
const OTHER: AssetId = AssetId(2);
const BYTES: u64 = 56;

fn project(id: SceneId) -> Project {
    let mut scene = Project::new(id);
    scene.add_asset(TREE, "Tree").unwrap();
    scene
}

fn node(asset: AssetId) -> SceneNode {
    SceneNode {
        name: "Oak".into(),
        kind: NodeKind::Instance(asset),
        parent: None,
    }
}

fn balance(gpu: &Gpu, bytes: u64) {
    let s = gpu.ledger().snapshot();
    assert_eq!((s.reserved, s.active), (0, bytes));
}

fn resident(gpu: &Gpu, identity: u64, references: usize) {
    assert_eq!(gpu.assets.parameters.lock().unwrap().len(), 1);
    let actual = label(
        gpu.assets.parameters.lock().unwrap()[&TREE]
            .buffer
            .resource(),
    );
    assert_eq!(actual, identity);
    let status = gpu.asset_status(TREE).unwrap();
    assert_eq!(
        (status.bytes, status.references, status.retiring),
        (BYTES, references, references == 0)
    );
    balance(gpu, BYTES);
    eprintln!("buffer={identity:x} {status:?} active={BYTES}");
}

// Readback staging is separately managed and exists only during this check.
fn verify_bytes(gpu: &Gpu, expected: &[u8]) {
    let size = expected.len() as u64;
    let staging = gpu
        .create_buffer(&BufferDescriptor {
            label: Some("diagnostic readback"),
            size,
            usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
        .unwrap();
    balance(gpu, 2 * size);
    let (send, receive) = mpsc::channel();
    let index = gpu.submit_parameters(
        &gpu.assets.parameters.lock().unwrap()[&TREE],
        |buffer, encoder| {
            encoder.copy_buffer_to_buffer(buffer, 0, staging.resource(), 0, size);
            encoder.map_buffer_on_submit(
                staging.resource(),
                wgpu::MapMode::Read,
                ..,
                move |result| {
                    send.send(result).unwrap();
                },
            );
        },
    );
    gpu.handles().wait(Some(index.clone())).unwrap();
    receive.try_recv().unwrap().unwrap();
    let bytes = staging.resource().get_mapped_range(..).unwrap();
    assert_eq!(&bytes[..], expected);
    eprintln!(
        "readback completed {index:?} staging={:x} bytes={:02x?}",
        label(staging.resource()),
        &bytes[..]
    );
    drop(bytes);
    staging.resource().unmap();
    drop(staging);
    balance(gpu, size);
}

// Exercise the actual storage binding without a second allocation. Atomic add
// of zero touches every word while preserving all bit patterns.
fn dispatch(gpu: &Gpu, pipeline: &wgpu::ComputePipeline) -> SubmissionIndex {
    gpu.submit_parameters(
        &gpu.assets.parameters.lock().unwrap()[&TREE],
        |buffer, encoder| {
            let group = gpu
                .handles()
                .device()
                .create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &pipeline.get_bind_group_layout(0),
                    entries: &[wgpu::BindGroupEntry {
                        binding: 0,
                        resource: buffer.as_entire_binding(),
                    }],
                });
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(8192, 1, 1);
        },
    )
}

fn forest(gpu: &mut Gpu, scenes: u64, pipeline: &wgpu::ComputePipeline) {
    let data: Vec<_> = (1..=14).flat_map(|i| (i as f32).to_le_bytes()).collect();
    let before = gpu.ledger().snapshot().create_calls;
    let upload = gpu.upload_asset(TREE, &data).unwrap();
    gpu.handles().wait(Some(upload.clone())).unwrap();
    let identity = label(
        gpu.assets.parameters.lock().unwrap()[&TREE]
            .buffer
            .resource(),
    );
    eprintln!("scenes={scenes} upload completed {upload:?} buffer={identity:x}");
    for s in 0..scenes {
        gpu.add_scene(project(SceneId(s))).unwrap();
    }
    // Intentionally reuse every node ID across the two scenes.
    let keys: Vec<_> = (0..20)
        .map(|i| (SceneId(i % scenes), SceneNodeId(i / scenes)))
        .collect();
    for (i, &(s, n)) in keys.iter().enumerate() {
        gpu.add_node(s, n, node(TREE)).unwrap();
        gpu.set_instance(
            s,
            n,
            InstanceState {
                local: LocalTransform::from_trs([i as f32, 1., 2.], [0., 0., 0., 1.], [1.; 3])
                    .unwrap(),
                tint: [i as u8, 128, 255],
                opacity: 255 - i as u8,
                visible: true,
            },
        )
        .unwrap();
    }
    assert_eq!(gpu.ledger().snapshot().create_calls - before, 1);
    resident(gpu, identity, 20);
    verify_bytes(gpu, &data);
    let baseline = gpu.assets.scenes.clone();
    let (s, n) = keys[7];
    let mut state = *baseline[&s].instance(n).unwrap();
    for edit in ["move", "hide", "appearance"] {
        match edit {
            "move" => {
                state.local =
                    LocalTransform::from_trs([23., 4., 5.], [1., 0., 0., 1.], [4., 5., 6.]).unwrap()
            }
            "hide" => state.visible = false,
            _ => {
                state.tint = [10, 9, 8];
                state.opacity = 99;
            }
        }
        let snapshot = gpu.ledger().snapshot();
        gpu.set_instance(s, n, state).unwrap();
        for &(scene, id) in &keys {
            let actual = gpu.scene(scene).unwrap();
            let original = &baseline[&scene];
            assert_eq!(actual.nodes()[&id], original.nodes()[&id]);
            let expected = if (scene, id) == (s, n) {
                &state
            } else {
                original.instance(id).unwrap()
            };
            assert_eq!(actual.instance(id).unwrap(), expected);
        }
        assert_eq!(gpu.ledger().snapshot(), snapshot);
        eprintln!("edit={edit} {s:?} {n:?} unchanged peers=19");
        resident(gpu, identity, 20);
        verify_bytes(gpu, &data);
    }
    let snapshot = gpu.ledger().snapshot();
    for (i, &(scene, id)) in keys[..19].iter().enumerate() {
        gpu.remove_node(scene, id).unwrap();
        assert_eq!(gpu.collect_assets(), 0);
        resident(gpu, identity, 19 - i);
        assert!(matches!(
            gpu.release_asset(TREE),
            Err(AssetError::Referenced(TREE))
        ));
    }

    let first = dispatch(gpu, pipeline);
    let last = dispatch(gpu, pipeline);
    let (s, n) = keys[19];
    gpu.remove_node(s, n).unwrap();
    eprintln!("Metal dispatch buffer={identity:x} first={first:?} last={last:?} removed=20");
    assert!(gpu.asset_status(TREE).unwrap().pending > 0);
    assert_eq!(gpu.collect_assets(), 0);
    resident(gpu, identity, 0);
    assert!(matches!(
        gpu.add_node(s, n, node(TREE)),
        Err(AssetError::Retiring(TREE))
    ));
    assert!(matches!(
        gpu.release_asset(TREE),
        Err(AssetError::Retiring(TREE))
    ));
    assert!(matches!(
        gpu.upload_asset(TREE, &data),
        Err(AssetError::Duplicate(TREE))
    ));
    assert_eq!(gpu.ledger().snapshot(), snapshot);

    // A fast device may already have finished. Only a timeout proves the
    // hardware fence itself was outstanding, independently of callback delivery.
    let poll = gpu.handles().device().poll(wgpu::PollType::Wait {
        submission_index: Some(last.clone()),
        timeout: Some(Duration::ZERO),
    });
    eprintln!("zero-time wait {last:?} result={poll:?}");
    if matches!(poll, Err(wgpu::PollError::Timeout)) {
        assert_eq!(gpu.collect_assets(), 0);
        resident(gpu, identity, 0);
    } else {
        poll.unwrap();
    }
    gpu.handles().wait(Some(first.clone())).unwrap();
    eprintln!(
        "completed {first:?} pending={}",
        gpu.asset_status(TREE).unwrap().pending
    );
    if gpu.asset_status(TREE).unwrap().pending != 0 {
        assert_eq!(gpu.collect_assets(), 0);
        resident(gpu, identity, 0);
    }
    gpu.handles().wait(Some(last.clone())).unwrap();
    assert_eq!(gpu.asset_status(TREE).unwrap().pending, 0);
    assert_eq!(gpu.collect_assets(), 1);
    assert_eq!(gpu.collect_assets(), 0);
    assert!(matches!(
        gpu.release_asset(TREE),
        Err(AssetError::Missing(TREE))
    ));
    assert!(gpu.assets.parameters.lock().unwrap().is_empty());
    balance(gpu, 0);
    eprintln!(
        "completed {last:?} collected=1 ledger={:?}",
        gpu.ledger().snapshot()
    );
    for s in 0..scenes {
        gpu.remove_scene(SceneId(s)).unwrap();
    }
}

#[test]
fn shared_parameters_on_metal() {
    let source = pollster::block_on(Source::request(wgpu::Backends::METAL)).unwrap();
    let handles = pollster::block_on(source.open()).unwrap();
    assert_eq!(handles.adapter().get_info().backend, wgpu::Backend::Metal);
    assert!(handles.current_allocated_size().is_some());
    let mut gpu = Gpu::register_with_budget(handles.clone(), Budget::Custom(4 * BYTES)).unwrap();
    let faults = gpu.fault_scope();
    let sorting_bytes = BYTES * 2;
    faults.inject_next_fault(AllocationKind::Sorting, AllocationFault::Allocation);
    let sorting = gpu.create_buffer_kind(
        AllocationKind::Sorting,
        &BufferDescriptor {
            label: Some("viewport depth sorting keys"),
            size: sorting_bytes,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        },
    );
    assert!(matches!(
        sorting,
        Err(AllocationError::Injected(AllocationFault::Allocation))
    ));

    let densification_bytes = crate::GaussianLayout::estimate(1, 0).unwrap().total;
    faults.inject_next_fault(AllocationKind::Densification, AllocationFault::DeviceLost);
    let densification = gpu.create_buffer_kind(
        AllocationKind::Densification,
        &BufferDescriptor {
            label: Some("densification replacement topology"),
            size: densification_bytes,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        },
    );
    assert!(matches!(
        densification,
        Err(AllocationError::Injected(AllocationFault::DeviceLost))
    ));

    faults.inject_next_fault(AllocationKind::SaveStaging, AllocationFault::Allocation);
    let staging = gpu.asset_store().begin(OTHER, 2, 1, 1);
    assert!(matches!(
        staging,
        Err(AssetError::Allocation(AllocationError::Injected(
            AllocationFault::Allocation
        )))
    ));

    faults.inject_next_fault(AllocationKind::Textures, AllocationFault::DeviceLost);
    let textures = gpu.create_target(7, 8);
    assert!(matches!(
        textures,
        Err(AllocationError::Injected(AllocationFault::DeviceLost))
    ));
    assert_eq!(
        (
            gpu.ledger().snapshot().reserved,
            gpu.ledger().snapshot().active,
            gpu.asset_store().cpu_ledger().snapshot().reserved,
            gpu.asset_store().cpu_ledger().snapshot().active,
        ),
        (0, 0, 0, 0)
    );
    drop(faults);
    let shader = handles
        .device()
        .create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("parameter lifetime probe"),
            source: wgpu::ShaderSource::Wgsl(
                "
            @group(0) @binding(0) var<storage, read_write> words: array<atomic<u32>>;
            @compute @workgroup_size(64)
            fn main(@builtin(global_invocation_id) id: vec3<u32>) {
                atomicAdd(&words[id.x % 14u], 0u);
            }"
                .into(),
            ),
        });
    let pipeline = handles
        .device()
        .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: None,
            module: &shader,
            entry_point: None,
            compilation_options: Default::default(),
            cache: None,
        });
    forest(&mut gpu, 1, &pipeline);
    forest(&mut gpu, 2, &pipeline);
    controls(&mut gpu);
    batched_upload(&mut gpu);

    // Shut down with real work outstanding and no diagnostic staging.
    let ledger = gpu.ledger().clone();
    let before = ledger.snapshot().create_calls;
    gpu.upload_asset(TREE, &[1; BYTES as usize]).unwrap();
    let mut scene = project(SceneId(0));
    for id in 0..20 {
        scene.add_node(SceneNodeId(id), node(TREE)).unwrap();
    }
    gpu.add_scene(scene).unwrap();
    assert_eq!(gpu.asset_status(TREE).unwrap().references, 20);
    let last = dispatch(&gpu, &pipeline);
    gpu.remove_scene(SceneId(0)).unwrap();
    drop(gpu);
    assert_eq!(ledger.snapshot().create_calls - before, 1);
    assert_eq!(ledger.snapshot().active, BYTES);
    eprintln!("shutdown 20 instances, creates=1, active={BYTES}, submitted {last:?}");
    handles.wait(Some(last.clone())).unwrap();
    assert_eq!(ledger.snapshot().active, 0);
    eprintln!("shutdown completed {last:?} active=0");
}

fn controls(gpu: &mut Gpu) {
    let data = [7; BYTES as usize];
    let index = gpu.upload_asset(TREE, &data).unwrap();
    gpu.handles().wait(Some(index)).unwrap();
    let (s, n, d, run) = (SceneId(0), SceneNodeId(1), DatasetId(1), TrainingRunId(1));
    let mut p = project(s);
    p.add_dataset(d, "Forest").unwrap();
    p.add_node(n, node(TREE)).unwrap();
    p.add_training_run(run, d, TREE).unwrap();
    gpu.add_scene(p).unwrap();
    let mut incomplete = project(SceneId(1));
    incomplete.add_asset(OTHER, "Other").unwrap();
    incomplete.add_node(n, node(TREE)).unwrap();
    incomplete.add_node(SceneNodeId(2), node(OTHER)).unwrap();
    let graphs = gpu.assets.scenes.clone();
    let status = gpu.asset_status(TREE).unwrap();
    assert_eq!(status.references, 2);
    let ledger = gpu.ledger().snapshot();
    macro_rules! reject {
        ($edit:expr, $error:pat) => {{
            let error = $edit.unwrap_err();
            eprintln!("rejected {} -> {error:?}", stringify!($edit));
            assert!(matches!(error, $error));
            assert_eq!(gpu.assets.scenes, graphs);
            assert_eq!(gpu.asset_status(TREE).unwrap(), status);
            assert_eq!(gpu.assets.parameters.lock().unwrap().len(), 1);
            assert_eq!(gpu.ledger().snapshot(), ledger);
        }};
    }
    reject!(gpu.upload_asset(TREE, &[0; 4]), AssetError::Duplicate(TREE));
    reject!(gpu.upload_asset(OTHER, &[0; 3]), AssetError::InvalidSize(3));
    reject!(gpu.upload_asset(OTHER, &[]), AssetError::InvalidSize(0));
    reject!(
        gpu.upload_asset(OTHER, &[0; 172]),
        AssetError::Allocation(AllocationError::Budget(_))
    );
    reject!(gpu.add_scene(project(s)), AssetError::DuplicateScene(_));
    reject!(gpu.add_scene(incomplete), AssetError::Missing(OTHER));
    reject!(
        gpu.add_node(s, n, node(TREE)),
        AssetError::Graph(GraphError::Duplicate(ObjectId::Node(_)))
    );
    reject!(
        gpu.add_node(s, SceneNodeId(2), node(OTHER)),
        AssetError::Missing(OTHER)
    );
    reject!(
        gpu.add_node(
            s,
            SceneNodeId(2),
            SceneNode {
                parent: Some(n),
                ..node(TREE)
            }
        ),
        AssetError::Graph(GraphError::ExpectedGroup(_))
    );
    reject!(
        gpu.remove_node(s, SceneNodeId(2)),
        AssetError::Graph(GraphError::Missing(_))
    );
    reject!(gpu.remove_node(SceneId(99), n), AssetError::MissingScene(_));
    reject!(
        gpu.remove_training_run(s, TrainingRunId(99)),
        AssetError::Graph(GraphError::Missing(_))
    );
    reject!(
        gpu.add_training_run(s, TrainingRunId(2), d, OTHER),
        AssetError::Missing(OTHER)
    );
    reject!(gpu.release_asset(TREE), AssetError::Referenced(TREE));
    verify_bytes(gpu, &data);
    gpu.remove_node(s, n).unwrap();
    assert_eq!(gpu.asset_status(TREE).unwrap().references, 1);
    assert!(matches!(
        gpu.release_asset(TREE),
        Err(AssetError::Referenced(TREE))
    ));
    gpu.remove_training_run(s, run).unwrap();
    balance(gpu, 0);

    // Even an upload without a node owns a queue hold. Reusing the ID must
    // wait until collection and a second release must not affect another ID.
    let upload = gpu.upload_asset(TREE, &data).unwrap();
    gpu.release_asset(TREE).unwrap();
    assert_eq!(gpu.collect_assets(), 0);
    balance(gpu, BYTES);
    gpu.handles().wait(Some(upload)).unwrap();
    assert_eq!(gpu.collect_assets(), 1);
    let first = gpu.upload_asset(TREE, &data).unwrap();
    let last = gpu.upload_asset(OTHER, &data).unwrap();
    gpu.handles().wait(Some(first)).unwrap();
    gpu.handles().wait(Some(last)).unwrap();
    gpu.add_node(s, n, node(TREE)).unwrap();
    gpu.add_training_run(s, run, d, TREE).unwrap();
    reject_missing_metadata(gpu, s);
    gpu.remove_scene(s).unwrap();
    assert!(matches!(
        gpu.release_asset(TREE),
        Err(AssetError::Missing(TREE))
    ));
    balance(gpu, BYTES);
    gpu.release_asset(OTHER).unwrap();
    balance(gpu, 0);
}

fn reject_missing_metadata(gpu: &mut Gpu, scene: SceneId) {
    let before = gpu.scene(scene).unwrap().clone();
    assert!(matches!(
        gpu.add_node(scene, SceneNodeId(2), node(OTHER)),
        Err(AssetError::Graph(GraphError::Missing(ObjectId::Asset(
            OTHER
        ))))
    ));
    assert_eq!(gpu.scene(scene).unwrap(), &before);
    assert_eq!(gpu.asset_status(OTHER).unwrap().references, 0);
}

// Two one-row batches cross all three destination regions. The independent
// staging copy checks the actual device contents, including the batch offsets.
fn batched_upload(gpu: &mut Gpu) {
    use pensieve_engine::PackedGaussians;
    let store = gpu.asset_store();
    let mut upload = store.begin(TREE, 2, 1, 1).unwrap();
    let row = |base: u32| {
        let values = |start, end| (start..end).map(|x: u32| (base + x) as f32).collect();
        PackedGaussians::from_parts(1, 1, values(0, 10), values(10, 13), values(13, 14)).unwrap()
    };
    upload.write(&row(0), || {}).unwrap();
    assert!(store.get(TREE).is_none());
    assert!(matches!(
        gpu.asset_status(TREE),
        Err(AssetError::Missing(TREE))
    ));
    upload.write(&row(14), || {}).unwrap();
    let ready = upload.finish().unwrap();
    assert!(store.get(TREE).is_none());
    ready.publish().unwrap();
    let expected: Vec<u8> = (0..10)
        .chain(14..24)
        .chain(10..13)
        .chain(24..27)
        .chain([13, 27])
        .flat_map(|i| (i as f32).to_le_bytes())
        .collect();
    verify_bytes(gpu, &expected);
    gpu.release_asset(TREE).unwrap();
    balance(gpu, 0);
    let mut partial = store.begin(TREE, 2, 1, 1).unwrap();
    partial.write(&row(0), || {}).unwrap();
    assert!(partial.finish().is_err());
    assert!(store.get(TREE).is_none());
    balance(gpu, 0);
    let cpu = store.cpu_ledger().snapshot();
    assert_eq!((cpu.active, cpu.reserved), (0, 0));
    eprintln!("PASS Metal two-batch readback 112 bytes and incomplete rejection");
}
