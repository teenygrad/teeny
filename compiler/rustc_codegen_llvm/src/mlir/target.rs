/*
 * Copyright (c) 2026 Teenygrad.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

//! Backend/target-cpu resolution for the MLIR/Triton codegen backend.
//!
//! Follows the same split rustc uses everywhere else: the `--target`
//! triple's *architecture* selects which hardware backend a compile uses
//! (see `nvptx64-nvidia-cuda` and `riscv64-generic` in
//! `rustc_target::spec::targets`, both of which set
//! `default_codegen_backend: Some("mlir")`; x86_64 reuses the standard
//! `x86_64-unknown-linux-gnu` with `-Zcodegen-backend=mlir`), and `-C target-cpu` selects the
//! specific model/capability within that backend. `-C target-cpu` values are
//! never silently reinterpreted across backends -- an unrecognized value is
//! a hard error, not a guessed default.

use std::ffi::CString;

use rustc_mlir::ffi::{CompileOptions, OptionalI32};
use rustc_session::Session;
use rustc_target::spec::Arch;

use crate::mlir::module::resolve_ptx_version;

/// Resolves the `CompileOptions` (and Triton `target` name) to use for this
/// session, from `sess.target.arch` and `-C target-cpu`.
///
/// Returns the options, the target-name string `TritonCompiler::new` expects
/// (e.g. `"cuda"`), and any owned C strings the caller must keep alive for
/// the duration of that call -- `RiscvCompileOptions`'s pointer fields borrow
/// from these.
pub(crate) fn resolve(sess: &Session) -> (CompileOptions, &'static str, Vec<CString>) {
    match &sess.target.arch {
        Arch::Nvptx64 => {
            let options = resolve_cuda(sess);
            (options, "cuda", Vec::new())
        }
        Arch::RiscV32 | Arch::RiscV64 => {
            let (options, keep_alive) = resolve_riscv(sess);
            (options, "riscv", keep_alive)
        }
        Arch::X86_64 => {
            let (options, keep_alive) = resolve_x86(sess);
            (options, "x86", keep_alive)
        }
        Arch::Wasm32 => {
            let (options, keep_alive) = resolve_wasm(sess);
            (options, "wasm", keep_alive)
        }
        other => sess.dcx().fatal(format!(
            "the `mlir` codegen backend does not support target architecture `{}`; supported \
             architectures are `nvptx64` (via the `nvptx64-nvidia-cuda` target), \
             `riscv32`/`riscv64` (via the `riscv64-generic` target), `x86_64` (via \
             `x86_64-unknown-linux-gnu`) and `wasm32` (via the `wasm32-teeny-kernel` target)",
            other.desc(),
        )),
    }
}

fn resolve_cuda(sess: &Session) -> CompileOptions {
    let cpu = crate::llvm_util::target_cpu(sess);
    let capability = parse_cuda_capability(cpu).unwrap_or_else(|msg| sess.dcx().fatal(msg));

    let mut options = CompileOptions::default_cuda();
    // Safety: CompileOptionsData is a union; default_cuda() sets the cuda variant.
    options.data.cuda.capability = capability;
    options.data.cuda.ptx_version = OptionalI32::some(resolve_ptx_version(capability));
    // `debug` gates the C++ backend's per-pass IR printing (see
    // CudaBackend::makeTTIR/makeTTGIR/makeLLIR) -- only worth paying for
    // when a subscriber is actually listening at trace level for this
    // backend's log target.
    options.data.cuda.debug =
        tracing::enabled!(target: crate::mlir::LOG_TARGET, tracing::Level::TRACE);

    options
}

/// Parses an NVIDIA SM version out of a `-C target-cpu` value, e.g.
/// `"sm_90"` or `"sm_90a"` -> `90`.
///
/// Unlike LLVM's real `-mcpu` handling (an open-ended, LLVM-version-dependent
/// name list), this backend only understands the `sm_<NN>[a]` shape used
/// throughout `CudaBackend`/`default_ptx_version_for_capability`. Anything
/// else -- including a RISC-V target-cpu string like `spacemit-k3` that
/// reached this function because of some other bug -- is almost certainly
/// meant for a different backend, so this fails loudly instead of silently
/// falling back to a guessed capability.
fn parse_cuda_capability(cpu: &str) -> Result<i32, String> {
    let digits = cpu.strip_prefix("sm_").ok_or_else(|| invalid_cuda_cpu(cpu))?;
    let digits = digits.strip_suffix('a').unwrap_or(digits);
    digits.parse::<i32>().map_err(|_| invalid_cuda_cpu(cpu))
}

fn invalid_cuda_cpu(cpu: &str) -> String {
    format!(
        "invalid `-C target-cpu` value `{cpu}` for the `mlir` codegen backend's CUDA target: \
         expected an NVIDIA SM version in the form `sm_<NN>` or `sm_<NN>a` (e.g. `sm_90`, `sm_90a`)"
    )
}

fn resolve_riscv(sess: &Session) -> (CompileOptions, Vec<CString>) {
    let cpu = crate::llvm_util::target_cpu(sess);
    if cpu.is_empty() {
        sess.dcx().fatal(
            "the `mlir` codegen backend's RISC-V target requires a non-empty `-C target-cpu` \
             (e.g. `spacemit-k3`, `generic-rvv1.0`)",
        );
    }
    let cpu_c = CString::new(cpu).unwrap_or_else(|_| {
        sess.dcx().fatal(format!("`-C target-cpu` value `{cpu}` contains a NUL byte"))
    });
    // `sess.target.llvm_target` (e.g. "riscv64"), not `sess.opts.target_triple`
    // (the rustc-level tuple, e.g. "riscv64-generic") -- the latter isn't a
    // real LLVM triple `TargetRegistry::lookupTarget` can resolve.
    let triple_c = CString::new(sess.target.llvm_target.as_ref()).ok();
    // Built the same way as the LLVM backend's target machine features: the
    // target spec's (riscv64-generic enables `+v`), then `-C target-feature`.
    // Without them LLVM has no vector extension to lower TritonCPU's
    // fixed-width vector ops to, and expands them element by element.
    let features_c = CString::new(crate::llvm_util::global_llvm_features(sess, false).join(","))
        .unwrap_or_else(|_| sess.dcx().fatal("RISC-V target features contain a NUL byte"));

    let mut options = CompileOptions::default_riscv();
    // Safety: CompileOptionsData is a union; default_riscv() sets the riscv variant.
    options.data.riscv.cpu = cpu_c.as_ptr();
    options.data.riscv.features = features_c.as_ptr();
    if let Some(triple_c) = &triple_c {
        options.data.riscv.target_triple = triple_c.as_ptr();
    }
    options.data.riscv.debug =
        tracing::enabled!(target: crate::mlir::LOG_TARGET, tracing::Level::TRACE);

    let mut keep_alive = vec![cpu_c, features_c];
    keep_alive.extend(triple_c);
    (options, keep_alive)
}

/// The x86_64 backend's options: an LLVM cpu name (`-C target-cpu`, which
/// rustc defaults to the target's `x86-64` and resolves `native` to the host's
/// cpu) and the LLVM features (the target spec's, then `-C target-feature`,
/// plus the host's for `native`). The C++ backend expands them into every
/// feature they imply, which selects its AVX2/AVX-512/AMX lowerings.
fn resolve_x86(sess: &Session) -> (CompileOptions, Vec<CString>) {
    let cpu = crate::llvm_util::target_cpu(sess);
    let cpu_c = CString::new(cpu).unwrap_or_else(|_| {
        sess.dcx().fatal(format!("`-C target-cpu` value `{cpu}` contains a NUL byte"))
    });
    let triple_c = CString::new(sess.target.llvm_target.as_ref()).ok();
    let features_c = CString::new(crate::llvm_util::global_llvm_features(sess, false).join(","))
        .unwrap_or_else(|_| sess.dcx().fatal("x86_64 target features contain a NUL byte"));

    let mut options = CompileOptions::default_x86();
    // Safety: CompileOptionsData is a union; default_x86() sets the x86 variant.
    options.data.x86.cpu = cpu_c.as_ptr();
    options.data.x86.features = features_c.as_ptr();
    if let Some(triple_c) = &triple_c {
        options.data.x86.target_triple = triple_c.as_ptr();
    }
    options.data.x86.debug =
        tracing::enabled!(target: crate::mlir::LOG_TARGET, tracing::Level::TRACE);

    let mut keep_alive = vec![cpu_c, features_c];
    keep_alive.extend(triple_c);
    (options, keep_alive)
}

/// wasm32: `-C target-cpu` is a real LLVM cpu name (the target spec defaults it
/// to `generic`); features are the spec's (`+simd128`) plus `-C target-feature`.
fn resolve_wasm(sess: &Session) -> (CompileOptions, Vec<CString>) {
    let cpu = crate::llvm_util::target_cpu(sess);
    let cpu_c = CString::new(cpu).unwrap_or_else(|_| {
        sess.dcx().fatal(format!("`-C target-cpu` value `{cpu}` contains a NUL byte"))
    });
    let triple_c = CString::new(sess.target.llvm_target.as_ref()).ok();
    let features_c = CString::new(crate::llvm_util::global_llvm_features(sess, false).join(","))
        .unwrap_or_else(|_| sess.dcx().fatal("wasm target features contain a NUL byte"));

    let mut options = CompileOptions::default_wasm();
    // default_wasm() sets the wasm variant of the union.
    options.data.wasm.cpu = cpu_c.as_ptr();
    options.data.wasm.features = features_c.as_ptr();
    if let Some(triple_c) = &triple_c {
        options.data.wasm.target_triple = triple_c.as_ptr();
    }
    options.data.wasm.debug =
        tracing::enabled!(target: crate::mlir::LOG_TARGET, tracing::Level::TRACE);
    let mut keep_alive = vec![cpu_c, features_c];
    keep_alive.extend(triple_c);
    (options, keep_alive)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_bare_sm_version() {
        assert_eq!(parse_cuda_capability("sm_90"), Ok(90));
    }

    #[test]
    fn parses_a_suffixed_sm_version() {
        assert_eq!(parse_cuda_capability("sm_120a"), Ok(120));
    }

    #[test]
    fn rejects_missing_sm_prefix() {
        assert!(parse_cuda_capability("spacemit-k3").is_err());
    }

    #[test]
    fn rejects_non_numeric_suffix() {
        assert!(parse_cuda_capability("sm_ninety").is_err());
    }

    #[test]
    fn rejects_riscv_cpu_string_instead_of_defaulting() {
        // The bug this whole change fixes: the old `unwrap_or(90)` fallback
        // would have silently "parsed" a RISC-V target-cpu string as CUDA
        // capability 90 instead of rejecting it.
        assert!(parse_cuda_capability("generic-rvv1.0").is_err());
    }
}
