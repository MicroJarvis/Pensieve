//! One isolated synthetic-97 step per process. Only the control rewrites parameters.
use super::*;

fn reupload(h: &Handles) {
    let guard = CONTROL.lock().unwrap();
    let (slices, values) = guard.as_ref().unwrap();
    let data: Vec<_> = values.iter().flat_map(|v| v.to_ne_bytes()).collect();
    let mut bytes = data.as_slice();
    for (buffer, offset, length, _) in slices {
        let (src, rest) = bytes.split_at(*length as usize);
        h.queue().write_buffer(buffer, *offset, src);
        bytes = rest;
    }
    assert!(bytes.is_empty());
}

#[test]
#[ignore = "run through the local zero-copy capture"]
fn resident() {
    let control = std::env::var("PENSIEVE_CASE").unwrap();
    assert!(matches!(control.as_str(), "direct" | "reupload"));
    let (h, ui, gpu) = display::setup();
    let ledger = gpu.ledger().clone();
    let (mut engine, preview) = crate::attach(gpu).unwrap();
    let device = engine.device().unwrap();
    let revision = engine.train_step(SYNTHETIC_SAMPLE).unwrap();
    let refs = REFERENCE.lock().unwrap().take().unwrap();
    let (slices, _) = CONTROL.lock().unwrap().as_ref().unwrap().clone();
    for (buffer, offset, length, _) in &slices {
        eprintln!(
            "resident buffer={buffer:?} capacity={} usage={:?} offset={offset} bytes={length}",
            buffer.size(),
            buffer.usage()
        );
    }
    h.wait(None).unwrap();
    h.record(&format!(
        "ready case={control} dispatches={} submit={}",
        DISPATCHES.load(SeqCst),
        SUBMIT.load(SeqCst)
    ));
    let mut held = None;
    let mut ids = HashSet::new();
    for id in 1..=5 {
        let size = if id == 5 {
            uvec2(65, 31)
        } else {
            uvec2(17, 13)
        };
        let start = DISPATCHES.load(SeqCst);
        eprintln!("produce frame={id}");
        if control == "reupload" {
            reupload(&h);
        }
        let request = RenderRequest {
            revision,
            width: size.x.try_into().unwrap(),
            height: size.y.try_into().unwrap(),
        };
        assert_eq!(engine.render(request), Ok(FrameId(id)));
        h.wait(None).unwrap();
        let dispatches = DISPATCHES.load(SeqCst) - start;
        assert_eq!(dispatches, 1);
        assert_eq!(engine.device().unwrap(), device);
        h.record(&format!(
            "produced frame={id} dispatches={dispatches} submit={}",
            SUBMIT.load(SeqCst)
        ));
        if id == 1 {
            held = Some(preview.take_latest().unwrap());
            continue;
        }
        if id <= 3 {
            assert!(preview.take_latest().is_none());
            if id == 2 {
                continue;
            }
            eprintln!("superseded frame=2 by=3");
        }
        for expected in if id == 3 { vec![1, 3] } else { vec![id] } {
            let frame = held
                .take()
                .unwrap_or_else(|| preview.take_latest().unwrap());
            assert_eq!(frame.id(), expected);
            let screen = display::Screen::buffered(&h, &frame, &control, size);
            let (image, index) = pensieve_ui::sample_viewport(frame, &ui, |renderer, image| {
                screen.encode(&h, renderer, image)
            });
            ids.insert(image);
            h.record(&format!(
                "sample submit={index:?} image={image:?} present=false"
            ));
            h.wait(Some(index)).unwrap();
            h.record(&format!("sampled frame={expected} image={image:?}"));
            screen.verify(&h, &refs[&size]);
            h.record(&format!(
                "verified frame={expected} submit={}",
                SUBMIT.load(SeqCst)
            ));
        }
    }
    drop(preview);
    assert_eq!(ids.len(), 3);
    for id in ids {
        assert!(ui.renderer.read().texture(&id).is_none());
    }
    assert_eq!(
        (ledger.snapshot().active, ledger.snapshot().reserved),
        (0, 0)
    );
    display::finish(&h);
}
