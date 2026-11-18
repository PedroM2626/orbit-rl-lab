fn main() {
    println!(
        "cargo:rustc-env=MRL_BUILD_TARGET={}",
        std::env::var("TARGET").unwrap()
    );
}
