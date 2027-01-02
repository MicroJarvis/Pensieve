//! Adversarial tests on native Metal. Only the fixture polls devices and
//! installs nested callbacks. Never arm a callback on the candidate queue:
//! doing so would flush its initial zero buffer before the test.
use super::{INDEX, SUBMITS, Studio};
use eframe::{App, egui, egui_wgpu, wgpu};
use pensieve_gpu::{Gpu, Handles, Rejection, Source};
use std::{
    panic::{AssertUnwindSafe, catch_unwind},
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst},
        mpsc,
    },
    time::{Duration, Instant},
};

#[derive(Clone)]
pub struct Case {
    name: &'static str,
    other: Handles,
    expected: Rejection,
}

impl Case {
    fn mixed<'a>(&'a self, owner: &'a Handles) -> (&'a wgpu::Device, &'a wgpu::Queue) {
        match self.expected {
            Rejection::Device => (self.other.device(), owner.queue()),
            Rejection::Queue => (owner.device(), self.other.queue()),
            _ => unreachable!(),
        }
    }

    fn check_index(&self, phase: &str) {
        // In this pinned wgpu-core, Wait(None) reports the device's
        // last_successful_submission_index, including implicit HAL submits.
        INDEX.set(usize::MAX);
        self.other.wait(None).unwrap();
        let index = INDEX.get();
        assert_eq!(index, 0, "{} {phase}", self.name);
        eprintln!("{} {phase} candidate last_successful={index}", self.name);
    }

    fn reject(&self, owner: &Handles) {
        let (device, queue) = self.mixed(owner);
        assert_eq!(owner.verify_pair(device, queue).unwrap_err(), self.expected);
        assert_eq!(owner.verify(&self.other), Err(Rejection::DifferentBinding));
        let clone = owner.clone();
        owner.verify(&clone).unwrap();
        owner.verify_pair(clone.device(), clone.queue()).unwrap();
    }
}

// Exercise the check before arming, with the second callback pending, and
// reentrantly in that callback after a cross-device poll. All three use the
// same production path. Only the fixture drives the two callback generations.
fn exercise(owner: &Handles, case: &Case, check: impl Fn() + Clone + Send + 'static) {
    let before = SUBMITS.load(SeqCst);
    check();
    case.check_index("ordinary");
    let count = Arc::new(AtomicUsize::new(0));
    let fired = count.clone();
    let other = case.other.clone();
    let q = owner.queue().clone();
    let reenter = check.clone();
    owner.queue().on_submitted_work_done(move || {
        fired.fetch_add(1, SeqCst);
        q.on_submitted_work_done(move || {
            other.wait(None).unwrap();
            reenter();
            fired.fetch_add(1, SeqCst);
        });
    });
    owner.wait(None).unwrap();
    assert_eq!(count.load(SeqCst), 1);
    check();
    assert_eq!(count.load(SeqCst), 1, "verification ran a queued callback");
    owner.wait(None).unwrap();
    assert_eq!(count.load(SeqCst), 2);
    assert_eq!(before, SUBMITS.load(SeqCst));
    case.check_index("nested");
    eprintln!("{} ordinary=ok armed=ok reentrant=ok submits=0", case.name);
}

pub fn cases(source: &Source, owner: &Handles, mode: &str) -> Vec<Case> {
    let mut cases = Vec::new();
    for (foreign, device, queue) in [
        (false, "device", "queue"),
        (true, "foreign-device", "foreign-queue"),
    ] {
        if mode != "all" && mode != device && mode != queue {
            continue;
        }
        let other = if foreign {
            let independent = pollster::block_on(Source::request(wgpu::Backends::METAL)).unwrap();
            pollster::block_on(independent.open()).unwrap()
        } else {
            pollster::block_on(source.open()).unwrap()
        };
        other.record("candidate");
        assert_eq!(other.adapter().get_info().backend, wgpu::Backend::Metal);
        assert_eq!(owner.instance() != other.instance(), foreign);
        assert_eq!(owner.device() == other.device(), foreign);
        assert_eq!(owner.queue() == other.queue(), foreign);
        for (name, expected) in [(device, Rejection::Device), (queue, Rejection::Queue)] {
            if mode == "all" || mode == name {
                cases.push(Case {
                    name,
                    other: other.clone(),
                    expected,
                });
            }
        }
    }
    for case in &cases {
        case.check_index("fresh");
        let original = owner.clone();
        let candidate = case.clone();
        exercise(owner, case, move || candidate.reject(&original));
        eprintln!(
            "{} preflight={:?} nested=ok local_device_eq={} local_queue_eq={}",
            case.name,
            case.expected,
            owner.device() == case.other.device(),
            owner.queue() == case.other.queue()
        );
    }
    cases
}

/// Exercise the actual production callback via the registered renderer.
/// Prime the uniform on the owner, keep the screen unchanged and remove
/// meshes so update_buffers cannot issue writes to the replacement.
pub fn check(studio: &mut Studio, frame: &mut eframe::Frame, cases: &[Case]) {
    let ctx = egui::Context::default();
    let mut output = ctx.run_ui(
        egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(320., 240.),
            )),
            ..Default::default()
        },
        |ui| studio.ui(ui, frame),
    );
    output.textures_delta.clear();
    let mut jobs = ctx.tessellate(output.shapes, output.pixels_per_point);
    jobs.retain(|job| matches!(&job.primitive, egui::epaint::Primitive::Callback(c) if c.callback.is::<egui_wgpu::Callback>()));
    assert_eq!(jobs.len(), 1);
    for case in cases {
        case.check_index("after-owner-register");
        let owner = studio.owner.clone();
        let candidate = case.clone();
        let renderer = frame.wgpu_render_state().unwrap().renderer.clone();
        let jobs = jobs.clone();
        exercise(&studio.owner, case, move || {
            let screen = egui_wgpu::ScreenDescriptor {
                size_in_pixels: [320, 240],
                pixels_per_point: output.pixels_per_point,
            };
            let clone = owner.clone();
            let mut renderer = renderer.write();
            let mut encoder = owner.device().create_command_encoder(&Default::default());
            let mut prepare = |device: &wgpu::Device, queue: &wgpu::Queue| {
                assert!(
                    renderer
                        .update_buffers(device, queue, &mut encoder, &jobs, &screen)
                        .is_empty()
                );
            };
            candidate.reject(&owner);
            assert_eq!(
                Gpu::register(candidate.other.clone()).err(),
                Some(Rejection::DifferentBinding)
            );
            assert_eq!(
                Gpu::register(owner.clone()).err(),
                Some(Rejection::AlreadyRegistered)
            );
            prepare(clone.device(), clone.queue());
            let (device, queue) = candidate.mixed(&owner);
            let panic = catch_unwind(AssertUnwindSafe(|| prepare(device, queue)))
                .expect_err("prepare accepted mixed handles");
            let expected = format!("egui GPU changed: {:?}", candidate.expected);
            assert_eq!(panic.downcast_ref::<String>(), Some(&expected));
            prepare(clone.device(), clone.queue());
            eprintln!(
                "{} verify={:?} other_register=DifferentBinding duplicate=AlreadyRegistered prepare={expected} owner_clone=ok",
                candidate.name, candidate.expected
            );
        });
    }
}

/// Hold a slow completion on another thread while verification and a second
/// polling thread run. Release it only after every CPU-only check has returned.
pub fn stress(owner: &Handles, cases: &[Case]) {
    let other = &cases.last().unwrap().other;
    let (started, ready) = mpsc::sync_channel(1);
    let (release, resume) = mpsc::sync_channel(1);
    let buf = owner.device().create_buffer(&wgpu::BufferDescriptor {
        label: Some("busy owner"),
        size: 4,
        usage: wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    owner.queue().write_buffer(&buf, 0, &11u32.to_ne_bytes());
    owner.queue().on_submitted_work_done(move || {
        started.send(()).unwrap();
        resume
            .recv_timeout(Duration::from_secs(5))
            .expect("verification blocked on GPU callback");
    });
    std::thread::scope(|scope| {
        let blocked = scope.spawn(|| owner.wait(None).unwrap());
        ready.recv_timeout(Duration::from_secs(5)).unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let flag = stop.clone();
        let (begun, active) = mpsc::sync_channel(1);
        let (second_poll, second_seen) = mpsc::sync_channel(1);
        let poller = scope.spawn(move || {
            let mut polls = 0;
            let deadline = Instant::now() + Duration::from_secs(5);
            while !flag.load(SeqCst) && Instant::now() < deadline {
                owner.device().poll(wgpu::PollType::Poll).unwrap();
                polls += 1;
                if polls == 1 {
                    begun.send(()).unwrap();
                } else if polls == 2 {
                    second_poll.send(()).unwrap();
                }
            }
            polls
        });
        active.recv_timeout(Duration::from_secs(5)).unwrap();
        let begin = Instant::now();
        for _ in 0..2000 {
            let clone = owner.clone();
            owner.verify(&clone).unwrap();
            owner.verify_pair(clone.device(), clone.queue()).unwrap();
            assert_eq!(owner.verify(other), Err(Rejection::DifferentBinding));
            assert_eq!(
                owner.verify_pair(other.device(), owner.queue()),
                Err(Rejection::Device)
            );
            assert_eq!(
                owner.verify_pair(owner.device(), other.queue()),
                Err(Rejection::Queue)
            );
        }
        let elapsed = begin.elapsed();
        second_seen
            .recv_timeout(Duration::from_secs(5))
            .expect("poller did not make a second poll");
        stop.store(true, SeqCst);
        release.send(()).unwrap();
        blocked.join().unwrap();
        let polls = poller.join().unwrap();
        assert!(polls > 1);
        eprintln!(
            "concurrent polls={polls} valid clones=2000/2000 mixed_accepted=0 slow_callback=held elapsed={elapsed:?}"
        );
    });
}
