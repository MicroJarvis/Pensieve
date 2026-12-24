//! Borrowed, synchronous taps for the staged backward/update path. The worker
//! performs this entire path on the caller thread. No tensor escapes a tap.
use spirula_core::{DomainError, ErrorCode};
use std::cell::RefCell;

pub enum Sample<'a> {
    Screen(&'a [u8]),
    Projection {
        input: &'a [u8],
        output: &'a [u8],
    },
    ColorInput {
        start: usize,
        rows: usize,
        coefficients: usize,
        input: &'a [u8],
    },
    ColorOutput {
        start: usize,
        output: &'a [u8],
    },
    Update {
        params: &'a [u8; 128],
        input: &'a [u8],
    },
    Rendered(&'a [u8]),
}

type Sink = Box<dyn FnMut(Sample<'_>) -> std::io::Result<()>>;
type ImageSink = Box<dyn FnMut(&[[f32; 3]], &[u8]) -> std::io::Result<()>>;
thread_local! {
    static SINK: RefCell<Option<Sink>> = const { RefCell::new(None) };
    static IMAGE: RefCell<Option<ImageSink>> = const { RefCell::new(None) };
}

// Image-only checkpoints must not enable the first update's extra mask output.
pub fn observe_image<T>(sink: ImageSink, step: impl FnOnce() -> T) -> T {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            IMAGE.set(None);
        }
    }
    assert!(IMAGE.with_borrow(Option::is_none));
    IMAGE.set(Some(sink));
    let _reset = Reset;
    step()
}

pub fn image(rgb: &[[f32; 3]], target: &[u8]) -> Result<(), DomainError> {
    IMAGE.with_borrow_mut(|sink| {
        if let Some(write) = sink {
            write(rgb, target).map_err(|e| {
                DomainError::try_new(ErrorCode::WriteFailed, "training image observation failed")
                    .expect("message")
                    .with_source(e)
            })?;
        }
        Ok(())
    })
}

pub fn enabled() -> bool {
    SINK.with_borrow(Option::is_some)
}

pub fn observe<T>(sink: Sink, step: impl FnOnce() -> T) -> T {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            SINK.set(None);
        }
    }
    assert!(!enabled(), "nested staged observer");
    SINK.set(Some(sink));
    let _reset = Reset;
    step()
}

pub fn emit(sample: Sample<'_>) -> Result<(), DomainError> {
    SINK.with_borrow_mut(|sink| {
        if let Some(write) = sink {
            write(sample).map_err(|e| {
                DomainError::try_new(ErrorCode::WriteFailed, "staged observation failed")
                    .expect("message")
                    .with_source(e)
            })?;
        }
        Ok(())
    })
}
