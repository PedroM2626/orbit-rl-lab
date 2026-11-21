fn main() {
    // Only this script determines the embedded target. Level/doc changes must
    // not trigger a full optimized native rebuild on an external drive.
    println!("cargo:rerun-if-changed=build.rs");
    println!(
        "cargo:rustc-env=MRL_BUILD_TARGET={}",
        std::env::var("TARGET").unwrap()
    );
}
