//! Local synthetic-105 only. AppKit runs on the main thread of this test.
#[path = "../crates/pensieve-brush/src/compute/import.rs"]
mod import;
mod million;
#[path = "../crates/pensieve-brush/src/training/synthetic.rs"]
mod synthetic;
#[path = "../apps/studio/tests/verdict/window.rs"]
mod window;

use brush_cube::CubeDevice;
use brush_render::Splats;
use brush_train::train::SplatTrainer;
use cubecl::{
    MemoryScope,
    wgpu::{AutoCompiler, WgpuServer},
};
use million::*;
use objc2_foundation::NSProcessInfo;
use objc2_metal::{MTLCreateSystemDefaultDevice, MTLDevice};
use pensieve_application::scheduling::{Scheduler, Work};
use pensieve_gpu::{Allocation, Budget, GaussianLayout, Gpu, Source};
use pensieve_viewport::NativeImage;
use serde_json::json;
use std::{collections::VecDeque, env, time::Duration};
use wgpu::*;

fn host() -> u64 {
    (NSProcessInfo::processInfo().systemUptime() * SECOND as f64).round() as u64
}

struct Run {
    gpu: Gpu,
    device: CubeDevice,
    model: Option<Splats>,
    trainer: Option<SplatTrainer>,
    _charge: Allocation,
    image: NativeImage,
    pipeline: RenderPipeline,
    case: String,
    path: VecDeque<Pose>,
    scheduler: Scheduler<Pose>,
    frame: u64,
    step: u64,
    latest: u64,
    telemetry: u64,
    yaw: f32,
}

impl Run {
    fn new(gpu: Gpu, case: String) -> Self {
        let device = import::existing(gpu.handles()).unwrap();
        let layout = GaussianLayout::estimate(N as u64, 3).unwrap();
        let training = case != "A";
        assert_eq!(gpu.ledger().budget(), Budget::Standard);
        let charge = gpu
            .ledger()
            .reserve(if training {
                layout.total
            } else {
                layout.parameters
            })
            .unwrap();
        let model = model(&device);
        let trainer = training.then(|| {
            if case != "D" {
                return trainer(&model);
            }
            use brush_render::bounding_box::BoundingBox;
            use brush_train::config::TrainConfig;
            use glam::Vec3;
            SplatTrainer::new_seeded(
                &TrainConfig {
                    total_train_iters: 30_000,
                    lpips_loss_weight: 0.0,
                    background_noise_strength: 0.,
                    mean_noise_weight: 0.,
                    ssim_weight: 0.,
                    growth_grad_threshold: 0.,
                    max_splats: 1_250_000,
                    ..Default::default()
                },
                &model.device(),
                BoundingBox::from_min_max(Vec3::new(-1., -1., 1.8), Vec3::new(1., 1., 2.2)),
                SEED,
            )
        });
        let image = NativeImage::new(&gpu, 1920, 1080).unwrap();
        let d = gpu.handles().device();
        let shader = d.create_shader_module(ShaderModuleDescriptor {
            label: Some("synthetic-105 packed viewport"),
            source: ShaderSource::Wgsl(include_str!("packed.wgsl").into()),
        });
        let pipeline = d.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("synthetic-105 display"),
            layout: None,
            vertex: VertexState {
                module: &shader,
                entry_point: None,
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(FragmentState {
                module: &shader,
                entry_point: None,
                compilation_options: Default::default(),
                targets: &[Some(pensieve_gpu::VIEWPORT_FORMAT.into())],
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        let run = Self {
            gpu,
            device,
            model: Some(model),
            trainer,
            _charge: charge.commit(),
            image,
            pipeline,
            case,
            path: trajectory(!training).collect(),
            scheduler: Scheduler::default(),
            frame: 0,
            step: 0,
            latest: 0,
            telemetry: 0,
            yaw: 0.,
        };
        run.render();
        run
    }

    // Keep the CubeCL lease live until this native attachment has finished drawing.
    fn render(&self) -> (u32, u32, u64) {
        let (pixels, visible, hits) = packed(self.model.as_ref().unwrap(), &self.device, self.yaw);
        let offscreen = host();
        let lease = pixels
            .client
            .get_resource::<WgpuServer<AutoCompiler>>(pixels.handle)
            .unwrap();
        let r = lease.resource();
        assert_eq!(r.size, 1920 * 1080 * 4);
        let owner = self.gpu.handles();
        let d = owner.device();
        let bind = d.create_bind_group(&BindGroupDescriptor {
            label: Some("resident pixels"),
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &[BindGroupEntry {
                binding: 0,
                resource: BindingResource::Buffer(BufferBinding {
                    buffer: &r.buffer,
                    offset: r.offset,
                    size: BufferSize::new(r.size),
                }),
            }],
        });
        let mut encoder = d.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: self.image.view(),
                    depth_slice: None,
                    resolve_target: None,
                    ops: Operations {
                        load: LoadOp::Clear(Color::BLACK),
                        store: StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bind, &[]);
            pass.draw(0..3, 0..1);
        }
        let index = owner.queue().submit([encoder.finish()]);
        owner.wait(Some(index)).unwrap();
        (visible, hits, offscreen)
    }

    // Independent diagnostic. Never contributes a frame or step to A, B or C.
    fn pressure(mut self) {
        let start = host();
        for _ in 0..200 {
            self.work(start, host() - start);
        }
        // Reserve the whole post-refine layout while the old parameters are live.
        let extra = GaussianLayout::estimate(1_250_000, 3).unwrap().total;
        let _charge = self.gpu.ledger().reserve(extra).unwrap().commit();
        let begin = host();
        let (next, stats) = pollster::block_on(
            self.trainer
                .as_mut()
                .unwrap()
                .refine(200, self.model.take().unwrap()),
        );
        assert_eq!(next.num_splats(), stats.total_splats);
        assert!(stats.total_splats <= 1_250_000 && stats.num_pruned_non_finite == 0);
        self.model = Some(next);
        self.gpu.handles().wait(None).unwrap();
        let refined = host();
        let (visible, hits, _) = self.render();
        let rendered = host();
        let (next, _, loss) = train(
            self.trainer.as_mut().unwrap(),
            self.model.take().unwrap(),
            &self.device,
        );
        assert_eq!(
            (next.num_splats(), next.sh_degree()),
            (stats.total_splats, 3)
        );
        println!(
            "{}",
            json!({"start":start,"refine":begin,"refined":refined,"rendered":rendered,"resumed":host(),
            "active":self.gpu.ledger().snapshot().active,"points":next.num_splats(),"added":stats.num_added,
            "pruned":stats.num_pruned,"visible":visible,"hits":hits,"loss":loss})
        );
    }

    fn work(&mut self, start: u64, begin: u64) {
        let mut skipped = 0;
        while matches!(self.case.as_str(), "A" | "B")
            && self.path.front().is_some_and(|p| p.input <= begin)
        {
            self.latest += 1;
            skipped += u64::from(
                self.scheduler
                    .request(self.latest, self.path.pop_front().unwrap())
                    .is_some(),
            );
        }
        let (camera, input, visible, loss, hits, offscreen) =
            match self.scheduler.dispatch(self.trainer.is_some()) {
                Work::Edit { .. } | Work::Save { .. } | Work::Background { .. } => {
                    unreachable!("camera and training only")
                }
                Work::Idle => return,
                Work::Render { sequence, pose } => {
                    self.yaw = pose.yaw;
                    let (visible, hits, off) = self.render();
                    self.frame += 1;
                    (
                        sequence,
                        Some(pose.input),
                        visible,
                        None,
                        hits,
                        Some(off - start),
                    )
                }
                Work::Train => {
                    let (model, visible, loss) = train(
                        self.trainer.as_mut().unwrap(),
                        self.model.take().unwrap(),
                        &self.device,
                    );
                    self.model = Some(model);
                    self.step += 1;
                    (0, None, visible, Some(loss), 0, None)
                }
            };
        let done = host() - start;
        let m = self.model.as_ref().unwrap();
        assert_eq!((m.num_splats(), m.sh_degree()), (N as u32, 3));
        assert_eq!(m.device().inner(), self.device.clone().into());
        let tick = self.trainer.is_some() && done >= self.telemetry;
        if tick {
            self.telemetry = done + 125_000_000;
        }
        let pool = self
            .device
            .client()
            .memory_report(MemoryScope::Device)
            .usage();
        println!(
            "{}",
            json!({"begin":begin,"done":done,"camera":camera,"input":input,
            "frame":self.frame,"step":self.step,"latest":self.latest,"skipped":skipped,"pending":0,
            "yaw":input.map(|_|self.yaw),"points":m.num_splats(),"degree":m.sh_degree(),"visible":visible,
            "loss":loss,"telemetry":tick,"hits":hits,"offscreen":offscreen,
            "pool":[pool.bytes_in_use,pool.bytes_reserved]})
        );
    }
}

fn main() {
    let Ok(name) = env::var("PENSIEVE_RUN") else {
        return;
    };
    const { assert!(cfg!(debug_assertions)) };
    assert!(matches!(
        name.as_str(),
        "A1" | "A2" | "A3" | "B1" | "B2" | "B3" | "C1" | "C2" | "C3" | "D"
    ));
    let nonce: u32 = env::var("PENSIEVE_NONCE").unwrap().parse().unwrap();
    eprintln!("run={name} nonce={nonce} pid={}", std::process::id());
    let source = pollster::block_on(Source::request(Backends::METAL)).unwrap();
    let owner = pollster::block_on(source.open()).unwrap();
    let gpu = Gpu::register(owner.clone()).unwrap();
    let ledger = gpu.ledger().clone();
    let info = owner.adapter().get_info();
    let metal = MTLCreateSystemDefaultDevice().unwrap();
    assert_eq!(info.backend, Backend::Metal);
    assert_eq!(metal.name().to_string(), info.name);
    println!(
        "{}",
        json!({"run":name,"nonce":nonce,"pid":std::process::id(),"adapter":info.name,
        "backend":"Metal","driver":info.driver_info,"registry":metal.registryID(),"baseline":metal.currentAllocatedSize(),
        "seed":SEED,"model":"synthetic-105","target":"synthetic-97","size":[1920,1080],"lpips_loss_weight":0.0,
        "budget":ledger.budget().bytes(),"times":if name=="D"{None}else{Some([10*SECOND,DRAG,RELEASE,END])},"host":host()})
    );
    let samples = std::thread::spawn(move || {
        let device = MTLCreateSystemDefaultDevice().unwrap();
        let mut n = 0;
        loop {
            println!(
                "{}",
                json!({"sample":n,"host":host(),"metal":device.currentAllocatedSize()})
            );
            n += 1;
            std::thread::park_timeout(Duration::from_millis(10));
            if STOP.load(std::sync::atomic::Ordering::Acquire) {
                return n;
            }
        }
    });
    let run = Run::new(gpu, name[..1].into());
    if name == "D" {
        run.pressure();
    } else {
        window::launch(run, name, nonce).unwrap();
    }
    owner.wait(None).unwrap();
    assert_eq!(ledger.snapshot().active, 0);
    STOP.store(true, std::sync::atomic::Ordering::Release);
    let count = samples.join().unwrap();
    println!(
        "{}",
        json!({"samples":count,"released":ledger.snapshot().active,"exit":host()})
    );
}
static STOP: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
