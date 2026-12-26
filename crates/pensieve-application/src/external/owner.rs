//! Single-use #125 launcher. The Python owner keeps its pipe open throughout
//! inference. EOF, a cancellation byte and a broken pipe all mean stop.
use pensieve_core::Cancellation;
use std::io::{self, Read};

pub(super) fn receive() -> io::Result<([u8; 32], Cancellation)> {
    let mut key = [0; 32];
    io::stdin().read_exact(&mut key)?;
    let token = Cancellation::default();
    let peer = token.clone();
    std::thread::Builder::new()
        .name("loopmap-owner".into())
        .spawn(move || {
            let _ = io::stdin().read(&mut [0]);
            peer.cancel();
        })?;
    Ok((key, token))
}
