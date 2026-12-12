use crate::spec::{Arch, Os, PanicStrategy, Target, TargetMetadata, base};

/// Special-purpose target for compiling WebAssembly kernels through the `mlir`
/// codegen backend's Triton/TritonCPU path (see `rustc_codegen_llvm::mlir`),
/// the wasm counterpart of `x86_64-teeny-kernel`.
///
/// A separate triple rather than `wasm32-unknown-unknown` with a different
/// `default_codegen_backend`, which would redirect every ordinary wasm build
/// into this backend. Each kernel is linked into a small standalone module that
/// imports its linear memory from the host (`env.memory`), so a browser or Node
/// runtime runs every kernel on one shared memory holding the tensors.
///
/// `-C target-cpu` is a real LLVM cpu name; the spec enables `simd128`, which
/// every current browser engine supports.
pub(crate) fn target() -> Target {
    let mut options = base::wasm::options();
    options.os = Os::Unknown;
    options.features = "+simd128".into();
    options.panic_strategy = PanicStrategy::Abort;
    options.default_codegen_backend = Some("mlir".into());

    Target {
        llvm_target: "wasm32-unknown-unknown".into(),
        metadata: TargetMetadata {
            description: Some(
                "WebAssembly kernels via the `mlir` codegen backend's Triton/TritonCPU path".into(),
            ),
            tier: Some(3),
            host_tools: Some(false),
            std: Some(false),
        },
        pointer_width: 32,
        data_layout: "e-m:e-p:32:32-p10:8:8-p20:8:8-i64:64-i128:128-n32:64-S128-ni:1:10:20".into(),
        arch: Arch::Wasm32,
        options,
    }
}
