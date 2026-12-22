//! Borrowed, synchronous taps for the staged backward/update path. The worker
//! performs this entire path on the caller thread. No tensor escapes a tap.
use spirula_core::{DomainError, ErrorCode};
use std::cell::RefCell;

pub enum Sample<'a> {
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
thread_local! {
    static SINK: RefCell<Option<Sink>> = const { RefCell::new(None) };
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
