use crate::{Error, ErrorCode};
use std::sync::{Arc, OnceLock};

/// Clones share a single cancellation request. The first request fixes its cause.
#[derive(Clone, Debug, Default)]
pub struct Cancellation {
    request: Arc<OnceLock<Error>>,
}

impl Cancellation {
    pub fn cancel(&self) {
        self.request
            .get_or_init(|| Error::new(ErrorCode::Cancelled, "operation cancelled"));
    }

    pub fn cancel_with(&self, cause: impl std::error::Error + Send + Sync + 'static) {
        self.request
            .get_or_init(|| Error::with_source(ErrorCode::Cancelled, "operation cancelled", cause));
    }

    pub fn is_cancelled(&self) -> bool {
        self.request.get().is_some()
    }

    /// Call at safe points between units of work to propagate cancellation with `?`.
    pub fn check(&self) -> Result<(), Error> {
        match self.request.get() {
            Some(error) => Err(error.clone()),
            None => Ok(()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::error::Error as _;

    #[test]
    fn cancellation_is_shared_sticky_and_scoped_to_one_job() {
        let token = Cancellation::default();
        let peer = token.clone();
        assert!(!peer.is_cancelled());
        token.check().unwrap();

        peer.cancel();
        token.cancel_with(std::io::Error::other("late request"));

        assert!(token.is_cancelled());
        for handle in [token, peer] {
            let error = handle.check().unwrap_err();
            assert_eq!(error.code(), ErrorCode::Cancelled);
            assert!(error.source().is_none());
        }
        Cancellation::default().check().unwrap();
    }
}
