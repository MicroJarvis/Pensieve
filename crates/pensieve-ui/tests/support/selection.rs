use egui::{Context, Event, FullOutput, PointerButton, Pos2, RawInput, Rect, pos2};
use pensieve_brush::BrushViewer;
use pensieve_engine::PackedGaussians;
use pensieve_gpu::{Gpu, Source};
use pensieve_scene::{
    AssetId, SceneNodeId, StablePointId,
    camera::{Camera, ClipPlanes, Intrinsics, Pose},
};
use pensieve_ui::selection::{ClickRecord, ClickViewport};
use pensieve_viewport::{ModelRequest, ReadFrame};
use std::sync::Arc;

pub const ASSET: AssetId = AssetId(142);
pub const A: SceneNodeId = SceneNodeId(0x1_0000_0001);
pub const B: SceneNodeId = SceneNodeId(0x2_0000_0001);
pub const SMALL: [u32; 2] = [256, 128];
pub const LARGE: [u32; 2] = [384, 192];

pub fn button(pos: Pos2, pressed: bool) -> Event {
    Event::PointerButton {
        pos,
        pressed,
        button: PointerButton::Primary,
        modifiers: Default::default(),
    }
}
pub fn click(pos: Pos2) -> Vec<Event> {
    vec![
        Event::PointerMoved(pos),
        button(pos, true),
        button(pos, false),
    ]
}
pub fn label(output: &FullOutput, name: &str) -> Pos2 {
    output
        .shapes
        .iter()
        .find_map(|s| match &s.shape {
            egui::Shape::Text(t) if t.galley.text() == name => {
                Some(t.visual_bounding_rect().center())
            }
            _ => None,
        })
        .unwrap_or_else(|| panic!("missing control {name}"))
}

pub struct Harness {
    rows: usize,
    pub gpu: Gpu,
    pub brush: BrushViewer,
    pub tool: ClickViewport,
    ctx: Context,
    pub scale: f32,
    pub focal: f64,
    pub size: [u32; 2],
    pub node: SceneNodeId,
    pub request: Option<ModelRequest>,
}

type Failure = Box<dyn std::error::Error + Send + Sync>;
impl Harness {
    pub fn pos(&self, x: f32, y: f32) -> Pos2 {
        pos2((313. + x) / self.scale, (191. + y) / self.scale)
    }
    pub fn draw(
        &mut self,
        events: Vec<Event>,
    ) -> Result<(FullOutput, Option<Arc<ReadFrame>>), Failure> {
        let mut input = RawInput {
            screen_rect: Some(Rect::from_min_max(Pos2::ZERO, pos2(1024., 700.))),
            events,
            ..Default::default()
        };
        input
            .viewports
            .get_mut(&input.viewport_id)
            .unwrap()
            .native_pixels_per_point = Some(self.scale);
        let rect = Rect::from_min_max(
            self.pos(0., 0.),
            self.pos(self.size[0] as f32, self.size[1] as f32),
        );
        let camera = Camera {
            pose: Pose::from_colmap([1., 0., 0., 0.], [0.; 3].into()).unwrap(),
            clip: ClipPlanes::new(0.1, 10.).unwrap(),
            intrinsics: Intrinsics::from_colmap(
                self.size.into(),
                "PINHOLE",
                &[self.focal, self.focal, 64.5, 64.5],
            )
            .unwrap(),
        };
        let mut result = None;
        let mut output = self.ctx.run_ui(input, |ui| {
            assert_eq!(ui.ctx().pixels_per_point(), self.scale);
            self.tool.controls(ui, self.node);
            result = Some(
                self.tool.show(
                    ui,
                    &self.gpu,
                    &self.brush,
                    self.node,
                    self.request
                        .clone()
                        .unwrap_or_else(|| ModelRequest::from_camera(ASSET, camera)),
                    rect,
                ),
            );
        });
        output.textures_delta.clear();
        Ok((output, result.unwrap()?.map(|(image, _)| image)))
    }
    pub fn ready(&mut self) -> (FullOutput, Arc<ReadFrame>) {
        for _ in 0..4 {
            self.gpu.handles().wait(None).unwrap();
            let (output, image) = self.draw(vec![]).unwrap();
            if let Some(image) = image {
                return (output, image);
            }
        }
        panic!("preview stalled")
    }
    pub fn control(&mut self, text: &str) {
        let pos = label(&self.ready().0, text);
        let prior = self.tool.last_record().cloned();
        self.draw(click(pos)).unwrap();
        if text != "Clear" {
            assert_eq!(self.tool.last_record(), prior.as_ref());
        }
    }
    pub fn assert_ids(&self, node: SceneNodeId, ids: &[u64]) {
        let set = self.tool.selection();
        let actual = set.published(node).unwrap().1;
        assert_eq!(actual, &ids.iter().copied().map(StablePointId).collect());
        let mut words = vec![0u32; self.rows.div_ceil(32)];
        for &id in ids {
            let row = id as usize - 1;
            words[row / 32] |= 1 << (row % 32);
        }
        assert_eq!(set.read_words(&self.gpu, node).unwrap(), words);
    }
    pub fn verify(&mut self, ids: &[u64]) {
        label(&self.ready().0, &format!("Selected {}", ids.len()));
        self.assert_ids(self.node, ids);
    }
    pub fn reject(&mut self, record: &ClickRecord, why: &str) {
        let before = self.tool.selection().read_words(&self.gpu, A).unwrap();
        let ids = self.tool.selection().published(A).unwrap().1.clone();
        let ledger = self.gpu.ledger().snapshot();
        let err = self
            .tool
            .replay(&self.gpu, &self.brush, record)
            .unwrap_err();
        assert_eq!(
            self.gpu.ledger().snapshot().create_calls,
            ledger.create_calls
        );
        assert_eq!(
            self.tool.selection().read_words(&self.gpu, A).unwrap(),
            before
        );
        assert_eq!(self.tool.selection().published(A).unwrap().1, &ids);
        println!("rejected={why} words={before:?} creates=0 error={err}");
    }
}

impl Harness {
    pub fn new(model: &PackedGaussians) -> Self {
        let source = pollster::block_on(Source::request(wgpu::Backends::METAL)).unwrap();
        let gpu = Gpu::register(pollster::block_on(source.open()).unwrap()).unwrap();
        let info = gpu.handles().adapter().get_info();
        assert_eq!(info.backend, wgpu::Backend::Metal);
        println!(
            "adapter={} backend={:?} debug={}",
            info.name,
            info.backend,
            cfg!(debug_assertions)
        );
        let (brush, preview) = BrushViewer::attach(&gpu).unwrap();
        drop(preview);
        let store = brush.assets(&gpu);
        let mut upload = store.begin(ASSET, model.len(), 1, model.len()).unwrap();
        upload.write(model, || {}).unwrap();
        upload.finish_at(7).unwrap().publish().unwrap();
        let tool = ClickViewport::new(store.get(ASSET).unwrap()).unwrap();
        Self {
            rows: model.len(),
            gpu,
            brush,
            tool,
            ctx: Context::default(),
            scale: 1.,
            focal: 128.,
            size: SMALL,
            node: A,
            request: None,
        }
    }
    pub fn finish(self) {
        drop(self.tool);
        self.gpu.handles().wait(None).unwrap();
        self.gpu.release_asset(ASSET).unwrap();
        self.gpu.handles().wait(None).unwrap();
        let host = self.gpu.asset_store().cpu_ledger().snapshot();
        assert_eq!((host.active, host.reserved), (0, 0));
        let ledger = self.gpu.ledger().snapshot();
        assert_eq!((ledger.active, ledger.reserved), (0, 0));
        println!("ledger active=0 reserved=0 creates={}", ledger.create_calls);
    }
}
