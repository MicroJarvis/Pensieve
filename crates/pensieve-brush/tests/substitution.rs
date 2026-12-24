//! Exercise both compositions through exactly the same consumer.
use pensieve_engine::{
    DeviceId, DevicePort, Engine, EngineError, FrameId, ModelRevision, Operation, RenderEngine,
    RenderRequest, TrainingEngine, TrainingSample,
};

#[derive(Default)]
struct MockBackend {
    latest: Option<ModelRevision>,
}

impl DevicePort for MockBackend {
    fn device(&self) -> Result<DeviceId, EngineError> {
        Ok(DeviceId(7))
    }
}

impl TrainingEngine for MockBackend {
    fn train_step(&mut self, sample: TrainingSample) -> Result<ModelRevision, EngineError> {
        let revision = ModelRevision(self.latest.map_or(0, |r| r.0) + sample.0);
        self.latest = Some(revision);
        Ok(revision)
    }
}

impl RenderEngine for MockBackend {
    fn render(&mut self, request: RenderRequest) -> Result<FrameId, EngineError> {
        if self.latest != Some(request.revision) {
            return Err(EngineError::UnknownRevision(request.revision));
        }
        let pixels = u64::from(request.width.get()) * u64::from(request.height.get());
        Ok(FrameId(request.revision.0 + pixels))
    }
}

#[derive(Debug, PartialEq)]
struct Probe {
    device: Result<DeviceId, EngineError>,
    trained: Result<ModelRevision, EngineError>,
    frame: Result<FrameId, EngineError>,
}

fn request(revision: ModelRevision) -> RenderRequest {
    RenderRequest {
        revision,
        width: 3.try_into().unwrap(),
        height: 5.try_into().unwrap(),
    }
}

fn probe(engine: &mut Engine) -> Probe {
    let device = engine.device();
    let trained = engine.train_step(TrainingSample(11));
    // Probe rendering even when training is unavailable.
    let frame = engine.render(request(trained.unwrap_or(ModelRevision(0))));
    Probe {
        device,
        trained,
        frame,
    }
}

#[test]
fn replace_all_ports_without_changing_the_consumer() {
    assert_eq!(
        probe(&mut pensieve_brush::engine()),
        Probe {
            device: Err(EngineError::Unavailable(Operation::Device)),
            trained: Err(EngineError::Unavailable(Operation::Train)),
            frame: Err(EngineError::Unavailable(Operation::Render)),
        }
    );

    let mut engine = Engine::new(MockBackend::default());
    for revision in [11, 22] {
        assert_eq!(
            probe(&mut engine),
            Probe {
                device: Ok(DeviceId(7)),
                trained: Ok(ModelRevision(revision)),
                frame: Ok(FrameId(revision + 15)),
            }
        );
    }
    let stale = ModelRevision(11);
    assert_eq!(
        engine.render(request(stale)),
        Err(EngineError::UnknownRevision(stale))
    );
}
