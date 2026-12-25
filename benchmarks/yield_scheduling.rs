//! Local synthetic-105 only. Compiled inside the private Metal training test module.
use super::*;
use brush_render::{TextureMode, render_splats};
use glam::Quat;
use pensieve_application::scheduling::{Scheduler, Work};
use pensieve_gpu::{Budget, GaussianLayout, Source};
use pollster::block_on;
use serde_json::json;
use std::{
    collections::VecDeque,
    time::{Duration, Instant},
};

const N: usize = 1_000_000;
const SEED: u64 = 105;
const SECOND: u64 = 1_000_000_000;
const DRAG: u64 = 20 * SECOND;
const RELEASE: u64 = 50 * SECOND;
const END: u64 = 70 * SECOND;

fn model(device: &CubeDevice) -> Splats {
    // Stratified square with seeded depth and nonzero directional coefficients.
    let mut state = SEED as u32;
    let mut random = || {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        (state >> 8) as f32 / 16777216.0
    };
    let mut xyz = Vec::with_capacity(N * 3);
    let mut sh = Vec::with_capacity(N * 48);
    for i in 0..N {
        let x = (i % 1000) as f32 * 0.002 - 0.999;
        let y = (i / 1000) as f32 * 0.002 - 0.999;
        xyz.extend([x, y, 1.8 + random() * 0.4]);
        sh.extend([x, y, 0.5]);
        sh.extend([0.02 * random(); 45]);
    }
    let mut m = Splats::from_raw(
        xyz,
        [1., 0., 0., 0.].repeat(N),
        vec![-6.5; 3 * N],
        sh,
        vec![-1.5; N],
        SplatRenderMode::Default,
        &device.clone().into(),
    );
    m.transforms = m.transforms.map(|v| v.autodiff().require_grad());
    m.sh_coeffs = m.sh_coeffs.map(|v| v.autodiff().require_grad());
    m.raw_opacities = m.raw_opacities.map(|v| v.autodiff().require_grad());
    m
}

fn orbit(yaw: f32) -> Camera {
    let rotation = Quat::from_rotation_y(yaw);
    let pivot = Vec3::new(0., 0., 2.);
    Camera {
        rotation,
        position: pivot - rotation * pivot,
        fov_x: 2. * ((0.5_f64).tan() * 16. / 9.).atan(),
        ..camera()
    }
}

fn render(model: &Splats, device: &CubeDevice, yaw: f32) -> u32 {
    // Drop only autodiff metadata on a shallow view of the current optimizer output.
    let mut view = model.clone();
    view.transforms = view.transforms.map(|v| v.inner());
    view.sh_coeffs = view.sh_coeffs.map(|v| v.inner());
    view.raw_opacities = view.raw_opacities.map(|v| v.inner());
    let size = uvec2(1920, 1080);
    let (image, aux) = block_on(render_splats(
        view,
        &orbit(yaw),
        size,
        Vec3::ZERO,
        None,
        TextureMode::Packed,
    ));
    let image = resolve_to_cube_float(image);
    assert_eq!(image.device, *device);
    assert_eq!(image.client.service_id(), device.client().service_id());
    assert_eq!(
        image.handle.size_in_used(),
        size.element_product() as u64 * 4
    );
    assert_eq!(aux.img_size, size);
    assert!(aux.num_visible > 0 && aux.num_intersections > 0);
    block_on(image.client.sync_buffers([&image.handle])).unwrap();
    aux.num_visible
}

fn train(trainer: &mut SplatTrainer, m: Splats, device: &CubeDevice) -> (Splats, u32, f32) {
    let (next, stats) = block_on(trainer.step(target(), m));
    assert_eq!(stats.loss.device(), device.clone().into());
    let loss: f32 = stats.loss.try_into_scalar().unwrap();
    assert!(loss.is_finite() && stats.num_visible > 0);
    // Force lazy optimizer updates, including parameters not needed for the loss.
    let params = tensors(&next);
    for t in &params {
        assert_eq!(t.device, *device);
        assert_eq!(t.client.service_id(), device.client().service_id());
    }
    block_on(
        device
            .client()
            .sync_buffers(params.iter().map(|t| &t.handle)),
    )
    .unwrap();
    (next, stats.num_visible, loss)
}

#[derive(Clone, Copy)]
struct Pose {
    input: u64,
    yaw: f32,
}

fn trajectory(browse: bool) -> impl Iterator<Item = Pose> {
    // 5 ms ticks with a gap inside each second for interleaving training.
    (if browse { -4000..10000 } else { 0..6000 })
        .filter(|i| !(80..100).contains(&(i32::rem_euclid(*i, 200))))
        .map(|i| Pose {
            input: (i + 4000) as u64 * 5_000_000,
            yaw: 0.55 * (i as f32 * std::f32::consts::TAU / 1200.).sin(),
        })
}

fn run(gpu: &Gpu, device: &CubeDevice, case: &str) {
    let training = case != "A";
    let scripted = matches!(case, "fixed" | "fifo");
    let ledger = gpu.ledger();
    assert_eq!(ledger.budget(), Budget::Standard);
    let layout = GaussianLayout::estimate(N as u64, 3).unwrap();
    let charge = ledger
        .reserve(if training {
            layout.total
        } else {
            layout.parameters
        })
        .unwrap();
    let mut splats = model(device);
    let _model_charge = charge.commit();
    let mut trainer = training.then(|| {
        SplatTrainer::new_seeded(
            &TrainConfig {
                total_train_iters: 30_000,
                lpips_loss_weight: 0.0,
                background_noise_strength: 0.,
                mean_noise_weight: 0.,
                ssim_weight: 0.,
                ..Default::default()
            },
            &splats.device(),
            BoundingBox::from_min_max(Vec3::new(-1., -1., 1.8), Vec3::new(1., 1., 2.2)),
            SEED,
        )
    });
    let info = gpu.handles().adapter().get_info();
    println!(
        "{}",
        json!({"case":case,"seed":SEED,"model":"synthetic-105","target":"synthetic-97",
        "backend":format!("{:?}",info.backend),"adapter":info.name,"driver":info.driver_info,
        "budget":ledger.budget().bytes(),"active":ledger.snapshot().active,"lpips_loss_weight":0.0,
        "size":[1920,1080],"present":false,"warm_ns":10*SECOND,"drag_ns":DRAG,
        "release_ns":RELEASE,"end_ns":END,"scripted":scripted})
    );
    // Compile before starting the clock. This frame is excluded from all windows.
    if case != "C" {
        render(&splats, device, 0.);
    }
    let mut scheduler = Scheduler::default();
    let mut backlog = VecDeque::new();
    let mut path = trajectory(!training).peekable();
    let (mut step, mut frame, mut latest, mut round) = (0, 0, 0, 0);
    let mut telemetry = 0;
    let start = Instant::now();
    let now = || start.elapsed().as_nanos() as u64;
    loop {
        let begin = now();
        if scripted {
            if step == 10 {
                break;
            }
        } else if begin >= END {
            break;
        }
        let mut skipped = 0;
        // The fixed replay injects four simultaneous requests at 16 boundaries.
        // FIFO is deliberately wrong and exists only in this test.
        let due = latest + if (3..19).contains(&round) { 4 } else { 0 };
        while case != "C"
            && (if scripted {
                latest < due
            } else {
                path.peek().is_some_and(|p| p.input <= begin)
            })
        {
            let mut pose = path.next().unwrap();
            if scripted {
                pose.input = begin;
            }
            latest += 1;
            if case == "fifo" {
                backlog.push_back(Work::Render {
                    sequence: latest,
                    pose,
                });
            } else if scheduler.request(latest, pose).is_some() {
                skipped += 1;
            }
        }
        round += 1;
        let work = backlog
            .pop_front()
            .unwrap_or_else(|| scheduler.dispatch(training));
        let (camera, input, yaw, visible, loss) = match work {
            Work::Render { sequence, pose } => {
                let visible = render(&splats, device, pose.yaw);
                frame += 1;
                (sequence, Some(pose.input), Some(pose.yaw), visible, None)
            }
            Work::Train => {
                let result = train(trainer.as_mut().unwrap(), splats, device);
                splats = result.0;
                step += 1;
                (0, None, None, result.1, Some(result.2))
            }
            Work::Idle => {
                let next = path.peek().map_or(END, |p| p.input);
                std::thread::sleep(Duration::from_nanos(next.saturating_sub(now())));
                continue;
            }
        };
        let done = now();
        let points = splats.num_splats();
        assert_eq!((points, splats.sh_degree()), (N as u32, 3));
        assert_eq!(splats.device().inner(), device.clone().into());
        let tick = training && done >= telemetry;
        if tick {
            telemetry = done + 125_000_000;
        }
        println!(
            "{}",
            json!({"begin":begin,"done":done,"frame":frame,"step":step,
            "camera":camera,"input":input,"yaw":yaw,"latest":latest,"skipped":skipped,
            "pending":backlog.len(),"points":points,"degree":splats.sh_degree(),"visible":visible,
            "loss":loss,"telemetry":tick})
        );
    }
    println!(
        "{}",
        json!({"elapsed":now(),"frames":frame,"steps":step,"inputs":latest})
    );
}

#[test]
#[ignore = "local synthetic-105 via benchmarks/yield_scheduling.py"]
fn million() {
    let case = std::env::var("PENSIEVE_CASE").unwrap();
    assert!(matches!(case.as_str(), "A" | "B" | "C" | "fixed" | "fifo"));
    let source = block_on(Source::request(wgpu::Backends::METAL)).unwrap();
    let handles = block_on(source.open()).unwrap();
    assert_eq!(handles.adapter().get_info().backend, wgpu::Backend::Metal);
    let gpu = Gpu::register(handles.clone()).unwrap();
    let (device, ()) = crate::compute::with_scalar(&gpu, |_| Ok(())).unwrap();
    handles.record("synthetic-105");
    run(&gpu, &device, &case);
    handles.wait(None).unwrap();
    assert_eq!(gpu.ledger().snapshot().active, 0);
}
