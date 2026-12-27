//! Local synthetic-105 only. Compiled inside the private Metal training test module.
use super::*;

use pensieve_application::scheduling::{Scheduler, Work};
use pensieve_gpu::{Budget, GaussianLayout, Source};
use pollster::block_on;
use serde_json::json;
use std::{
    collections::VecDeque,
    time::{Duration, Instant},
};

use super::synthetic;
mod million;
use million::*;

fn render(model: &Splats, device: &CubeDevice, yaw: f32) -> u32 {
    packed(model, device, yaw).1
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
    let mut trainer = training.then(|| trainer(&splats));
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
            Work::Edit { .. } | Work::Save { .. } | Work::Background { .. } => {
                unreachable!("camera and training only")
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
