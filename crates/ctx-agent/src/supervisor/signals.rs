//! SIGTERM and SIGINT reach the hub as a message: both are blocked in the
//! calling thread, which every thread started after inherits, and one
//! thread waits for them.

use std::io;
use std::sync::mpsc::Sender;
use std::thread;

use nix::sys::signal::{SigSet, Signal};

use super::Msg;
use crate::log;

/// Blocks SIGTERM and SIGINT and starts the thread that waits for them.
/// Runs before any other thread of the supervisor starts.
pub(super) fn start(tx: Sender<Msg>, stack: usize) -> io::Result<()> {
    let mut set = SigSet::empty();
    set.add(Signal::SIGTERM);
    set.add(Signal::SIGINT);
    set.thread_block().map_err(io::Error::from)?;
    thread::Builder::new()
        .name("signals".to_owned())
        .stack_size(stack)
        .spawn(move || {
            loop {
                match set.wait() {
                    Ok(signal) => {
                        log::info(format_args!("received {signal}; stopping"));
                        if tx.send(Msg::Signal).is_err() {
                            return;
                        }
                    }
                    Err(e) => {
                        log::warn(format_args!("waiting for signals: {e}"));
                        return;
                    }
                }
            }
        })?;
    Ok(())
}
