//! Replacement tests use real devices. Never submit work on a candidate.
use super::{SUBMITS, Studio, handles, metal_instance};
use eframe::{App, egui, egui_wgpu, wgpu};
use pensieve_gpu::{Gpu, Handles, Rejection};
use std::{
    panic::{AssertUnwindSafe, catch_unwind},
    sync::atomic::Ordering::SeqCst,
};

pub struct Case {
    name: &'static str,
    source: Handles,
    expected: Rejection,
}

impl Case {
    // Keep both complete setups live, including the unused half of the pair.
    fn candidate(&self, owner: &Handles) -> Handles {
        let mut mixed = owner.clone();
        match self.expected {
            Rejection::Device => mixed.device = self.source.device.clone(),
            Rejection::Queue => mixed.queue = self.source.queue.clone(),
            _ => unreachable!(),
        }
        mixed
    }
}

/// Run before Studio::new to cover poisoning the very first registration.
pub fn cases(state: &egui_wgpu::RenderState, mode: &str) -> Vec<Case> {
    let owner = handles(state);
    let mut cases = Vec::new();
    for (foreign, device_mode, queue_mode) in [
        (false, "device", "queue"),
        (true, "foreign-device", "foreign-queue"),
    ] {
        if mode != "all" && mode != device_mode && mode != queue_mode {
            continue;
        }
        let instance = if foreign {
            metal_instance()
        } else {
            owner.instance.clone()
        };
        let adapter = if foreign {
            pollster::block_on(instance.request_adapter(&Default::default())).unwrap()
        } else {
            owner.adapter.clone()
        };
        assert_eq!(adapter.get_info().backend, wgpu::Backend::Metal);
        let (device, queue) =
            pollster::block_on(adapter.request_device(&Default::default())).unwrap();
        let source = Handles {
            instance,
            adapter,
            device,
            queue,
        };
        source.record("replacement source");
        // Pin the original failure: both local IDs collide in a fresh Instance.
        assert_eq!(owner.instance != source.instance, foreign);
        assert_eq!(owner.device == source.device, foreign);
        assert_eq!(owner.queue == source.queue, foreign);
        if foreign {
            let both = Handles {
                device: source.device.clone(),
                queue: source.queue.clone(),
                ..owner.clone()
            };
            let before = SUBMITS.load(SeqCst);
            assert_eq!(Gpu::register(both).err(), Some(Rejection::Instance));
            assert_eq!(before, SUBMITS.load(SeqCst));
            owner.verify(&owner.clone()).unwrap();
            eprintln!("foreign pair with original instance rejected before registration");
        }
        if mode == "all" || mode == device_mode {
            cases.push(Case {
                name: device_mode,
                source: source.clone(),
                expected: Rejection::Device,
            });
        }
        if mode == "all" || mode == queue_mode {
            cases.push(Case {
                name: queue_mode,
                source,
                expected: Rejection::Queue,
            });
        }
    }
    for case in &cases {
        let candidate = case.candidate(&owner);
        let before = SUBMITS.load(SeqCst);
        assert_eq!(
            Gpu::register(candidate.clone()).err(),
            Some(Rejection::Unpaired)
        );
        if mode == "all" {
            // A callback pending on the tested device can poll the other
            // device on the same thread. It must not deliver a false match.
            let (tested, other) = match case.expected {
                Rejection::Device => (&case.source, owner.clone()),
                Rejection::Queue => (&owner, case.source.clone()),
                _ => unreachable!(),
            };
            let (tx, rx) = std::sync::mpsc::channel();
            tested.queue.on_submitted_work_done(move || {
                other.wait(None).unwrap();
                tx.send(()).unwrap();
            });
            assert_eq!(
                Gpu::register(candidate.clone()).err(),
                Some(Rejection::Unpaired)
            );
            rx.try_recv().unwrap();
            eprintln!("{} prior cross-device poll rejected", case.name);
        }
        assert_eq!(before, SUBMITS.load(SeqCst));
        owner.verify(&owner.clone()).unwrap();
        eprintln!(
            "{} first=Unpaired local_device_eq={} local_queue_eq={} submits=0 owner_clone=ok",
            case.name,
            owner.device == candidate.device,
            owner.queue == candidate.queue
        );
    }
    cases
}

/// Isolate the actual Completion callback produced by Studio::ui. Prime
/// egui's uniforms with the original handles so no writes target a candidate.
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
    let state = frame.wgpu_render_state().unwrap();
    let screen = egui_wgpu::ScreenDescriptor {
        size_in_pixels: [320, 240],
        pixels_per_point: output.pixels_per_point,
    };
    let mut renderer = state.renderer.write();
    let mut encoder = state.device.create_command_encoder(&Default::default());
    let mut prepare = |h: &Handles| {
        assert!(
            renderer
                .update_buffers(&h.device, &h.queue, &mut encoder, &jobs, &screen)
                .is_empty()
        );
    };
    let owner = handles(state);
    prepare(&owner.clone());
    for case in cases {
        let before = SUBMITS.load(SeqCst);
        let candidate = case.candidate(&owner);
        candidate.record(case.name);
        assert_eq!(owner.verify(&candidate).unwrap_err(), case.expected);
        owner.verify(&owner.clone()).unwrap();
        assert_eq!(
            Gpu::register(candidate.clone()).err().unwrap(),
            case.expected
        );
        assert_eq!(
            Gpu::register(owner.clone()).err(),
            Some(Rejection::AlreadyRegistered)
        );
        prepare(&owner.clone());
        let panic = catch_unwind(AssertUnwindSafe(|| prepare(&candidate)))
            .expect_err("prepare accepted mixed handles");
        let expected = format!("egui GPU changed: {:?}", case.expected);
        assert_eq!(panic.downcast_ref::<String>(), Some(&expected));
        prepare(&owner.clone());
        assert_eq!(before, SUBMITS.load(SeqCst));
        eprintln!(
            "{} verify={:?} register={:?} prepare={expected} submits=0 duplicate=AlreadyRegistered owner_clone=ok",
            case.name, case.expected, case.expected
        );
    }
}
