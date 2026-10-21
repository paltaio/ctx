#![no_main]

use ctx_agent::transport::ws::{Endpoint, FrameReader};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    for endpoint in [Endpoint::Server, Endpoint::Client] {
        let mut frames = FrameReader::new(data, endpoint, 1 << 16);
        while frames.read_message().is_ok() {}
    }
});
