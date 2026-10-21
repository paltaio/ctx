#![no_main]

use ctx_agent::transport::upgrade;
use libfuzzer_sys::fuzz_target;

const KEY: &str = "dGhlIHNhbXBsZSBub25jZQ==";

fuzz_target!(|data: &[u8]| {
    let mut input = data;
    if let Ok(head) = upgrade::read_head(&mut input) {
        let _ = upgrade::parse_request(&head);
        let _ = upgrade::parse_response(&head, KEY);
    }
    let _ = upgrade::parse_request(data);
    let _ = upgrade::parse_response(data, KEY);
});
