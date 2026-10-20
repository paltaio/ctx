fn main() {
    let target = std::env::var("TARGET").expect("cargo sets TARGET for build scripts");
    println!("cargo::rustc-env=CTX_AGENT_TARGET={target}");
    println!("cargo::rerun-if-changed=build.rs");
}
