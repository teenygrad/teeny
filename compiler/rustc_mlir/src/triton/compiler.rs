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

use std::ffi::{CStr, CString};

use mlir_sys::{MlirContext, MlirModule};

use crate::ffi::{self, CompileOptions, MlirTritonCompiler};

/// Safe wrapper around the Triton compiler C API.
///
/// Use [TritonCompiler::new] to create a compiler, then [TritonCompiler::compile]
/// to run the pipeline on an MLIR module. The compiled output (e.g. IR string)
/// is available via [TritonCompiler::get_output] until the next successful
/// [TritonCompiler::compile] or until the compiler is dropped.
pub struct TritonCompiler {
    raw: MlirTritonCompiler,
}

impl TritonCompiler {
    /// Creates a new Triton compiler for the given MLIR context and target.
    ///
    /// * `context` - MLIR context (e.g. from melior).
    /// * `target`  - Target name, e.g. `"cuda"`.
    /// * `options` - Compile options; use [`CompileOptions::default_cuda`] for
    ///               sensible CUDA defaults.
    ///
    /// Returns `None` if creation failed (e.g. invalid context or target).
    pub fn new(context: MlirContext, target: &str, options: &CompileOptions) -> Option<Self> {
        let target_c = CString::new(target).ok()?;

        let raw = unsafe {
            ffi::mlirTritonCompilerCreate(context, target_c.as_ptr(), options as *const _)
        };

        if raw.ptr.is_null() {
            return None;
        }

        Some(Self { raw })
    }

    /// Runs the Triton compilation pipeline on `module`.
    ///
    /// The module is transformed in-place. On success, the compiler stores
    /// the output (e.g. textual IR) for retrieval via [TritonCompiler::get_output].
    ///
    /// Returns `true` if compilation succeeded, `false` otherwise.
    pub fn compile(&mut self, module: MlirModule) -> bool {
        unsafe { ffi::mlirTritonCompilerCompile(self.raw, module) }
    }

    /// Returns the output string from the last successful [TritonCompiler::compile].
    /// This is the assembly (e.g. PTX) output. Prefer [TritonCompiler::get_asm] for clarity.
    ///
    /// The returned slice is valid until the next successful [TritonCompiler::compile]
    /// on this compiler or until the compiler is dropped. Returns `None` if
    /// there is no output or the pointer is invalid.
    pub fn get_asm(&self) -> Option<&str> {
        ptr_to_str(self, unsafe { ffi::mlirTritonCompilerGetASM(self.raw) })
    }

    /// Returns the raw bytes of the compiled binary from the last successful
    /// [TritonCompiler::compile], e.g. RiscvBackend's linked ELF shared
    /// library. This uses the backend's explicit byte length (`getBINSize`)
    /// rather than scanning for a NUL terminator, since the underlying
    /// buffer is not guaranteed to be NUL-terminated and may contain
    /// embedded NULs. Returns `None` if there is no output.
    ///
    /// The returned slice's lifetime rules match [TritonCompiler::get_asm].
    pub fn get_bin_bytes(&self) -> Option<&[u8]> {
        let ptr = unsafe { ffi::mlirTritonCompilerGetBIN(self.raw) };
        if ptr.is_null() {
            return None;
        }
        let len = unsafe { ffi::mlirTritonCompilerGetBINSize(self.raw) };
        if len == 0 {
            return None;
        }
        // Safety: `ptr` is non-null and owned by `self` (the C++ compiler
        // handle), valid for `len` bytes per getBINSize()'s contract, and
        // the returned slice's lifetime is tied to `&self` below.
        Some(unsafe { std::slice::from_raw_parts(ptr, len) })
    }

    /// Returns the LLIR (input MLIR) string from the last successful compile.
    pub fn get_llir(&self) -> Option<&str> {
        ptr_to_str(self, unsafe { ffi::mlirTritonCompilerGetLLIR(self.raw) })
    }

    /// Returns the TTIR (Triton IR) string from the last successful compile.
    pub fn get_ttir(&self) -> Option<&str> {
        ptr_to_str(self, unsafe { ffi::mlirTritonCompilerGetTTIR(self.raw) })
    }

    /// Returns the TTGIR (Triton GPU IR) string from the last successful compile.
    pub fn get_ttgir(&self) -> Option<&str> {
        ptr_to_str(self, unsafe { ffi::mlirTritonCompilerGetTTGIR(self.raw) })
    }

    /// Returns the LLVM IR string from the last successful compile.
    pub fn get_llvm_ir(&self) -> Option<&str> {
        ptr_to_str(self, unsafe { ffi::mlirTritonCompilerGetLLVMIR(self.raw) })
    }
}

// Tie the returned string's lifetime to the compiler so that:
// - the reference can't outlive the TritonCompiler (which owns the C++ object)
// - a &mut borrow for compile() will conflict with any live reference, preventing
//   use-after-reallocation when m_asm is replaced by the next compile() call.
fn ptr_to_str<'a>(_anchor: &'a TritonCompiler, ptr: *const std::ffi::c_char) -> Option<&'a str> {
    if ptr.is_null() {
        return None;
    }
    unsafe { CStr::from_ptr(ptr).to_str().ok() }
}

impl Drop for TritonCompiler {
    fn drop(&mut self) {
        if !self.raw.ptr.is_null() {
            unsafe {
                ffi::mlirTritonCompilerFree(self.raw);
            }
            self.raw.ptr = std::ptr::null_mut();
        }
    }
}

#[cfg(test)]
mod tests {
    use std::ffi::CString;

    use melior::ir::Module;

    use super::TritonCompiler;
    use crate::ffi::CompileOptions;
    use crate::test::create_test_context;
    use crate::triton::load_triton_dialect;

    /// A 16-entry i8 table read per lane through `tt.gather`: NVFP4's E2M1
    /// decode, which must stay in registers to be worth doing.
    const GATHER_I8_TABLE: &str = r#"
module {
  tt.func public @gather_table(%t: !tt.ptr<i8>, %i: !tt.ptr<i32>, %o: !tt.ptr<i8>) {
    %r = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32>
    %tp = tt.splat %t : !tt.ptr<i8> -> tensor<16x!tt.ptr<i8>>
    %ta = tt.addptr %tp, %r : tensor<16x!tt.ptr<i8>>, tensor<16xi32>
    %table = tt.load %ta : tensor<16x!tt.ptr<i8>>
    %ip = tt.splat %i : !tt.ptr<i32> -> tensor<16x!tt.ptr<i32>>
    %ia = tt.addptr %ip, %r : tensor<16x!tt.ptr<i32>>, tensor<16xi32>
    %idx = tt.load %ia : tensor<16x!tt.ptr<i32>>
    %g = tt.gather %table[%idx] {axis = 0 : i32} : (tensor<16xi8>, tensor<16xi32>) -> tensor<16xi8>
    %op = tt.splat %o : !tt.ptr<i8> -> tensor<16x!tt.ptr<i8>>
    %oa = tt.addptr %op, %r : tensor<16x!tt.ptr<i8>>, tensor<16xi32>
    tt.store %oa, %g : tensor<16x!tt.ptr<i8>>
    tt.return
  }
}
"#;

    /// Compiles `GATHER_I8_TABLE` for riscv64 with `features` and returns the
    /// assembly, or `None` if no assembly was produced.
    ///
    /// The result of `compile` is not checked: its last step links a shared
    /// library with `ld.lld`, which teenyc finds in its sysroot but a unit test
    /// has no sysroot to find it in. The assembly is emitted before that step.
    fn riscv_asm(features: &str) -> Option<String> {
        let context = create_test_context();
        load_triton_dialect(&context);
        let module = Module::parse(&context, GATHER_I8_TABLE).expect("valid TTIR");

        let cpu = CString::new("generic-rv64").unwrap();
        let features = CString::new(features).unwrap();
        let mut options = CompileOptions::default_riscv();
        // Safety: default_riscv() selects the riscv variant of the union, and
        // `cpu` and `features` outlive the compiler that reads them.
        unsafe {
            options.data.riscv.cpu = cpu.as_ptr();
            options.data.riscv.features = features.as_ptr();
        }
        let mut compiler = TritonCompiler::new(context.to_raw(), "riscv", &options)?;
        let _linked = compiler.compile(module.to_raw());
        compiler.get_asm().filter(|asm| !asm.is_empty()).map(str::to_owned)
    }

    /// Compiles `GATHER_I8_TABLE` for x86_64 with `cpu` and returns the assembly. As for
    /// [`riscv_asm`], linking needs a sysroot a unit test lacks, so the result isn't checked.
    fn x86_asm(cpu: &str) -> Option<String> {
        let context = create_test_context();
        load_triton_dialect(&context);
        let module = Module::parse(&context, GATHER_I8_TABLE).expect("valid TTIR");

        let cpu = CString::new(cpu).unwrap();
        let mut options = CompileOptions::default_x86();
        // Safety: default_x86() selects the x86 variant of the union, and `cpu` outlives the
        // compiler that reads it.
        unsafe {
            options.data.x86.cpu = cpu.as_ptr();
        }
        let mut compiler = TritonCompiler::new(context.to_raw(), "x86", &options)?;
        let _linked = compiler.compile(module.to_raw());
        compiler.get_asm().filter(|asm| !asm.is_empty()).map(str::to_owned)
    }

    #[test]
    fn gather_compiles_for_x86_vector_levels() {
        // No RVV, so tt.gather takes the portable lowering through memory, which AVX2 and
        // AVX-512 have gather instructions for.
        for cpu in ["x86-64", "x86-64-v3", "x86-64-v4"] {
            let asm = x86_asm(cpu).unwrap_or_else(|| panic!("tt.gather compiles for {cpu}"));
            assert!(!asm.contains("vrgather"), "RVV code for {cpu}:\n{asm}");
        }
    }

    #[test]
    fn gather_lowers_to_vrgather_with_rvv() {
        let asm = riscv_asm("+m,+a,+f,+d,+c,+v").expect("tt.gather compiles for RVV");
        assert!(asm.contains("vrgather.vv"), "expected vrgather.vv in:\n{asm}");
        // The table is in registers; an indexed load would mean it went
        // through memory.
        assert!(!asm.contains("vluxei"), "unexpected indexed load in:\n{asm}");
    }

    #[test]
    fn gather_compiles_without_rvv() {
        let asm = riscv_asm("+m,+a,+f,+d,+c").expect("tt.gather compiles without RVV");
        assert!(!asm.contains("vrgather"), "vrgather without the V extension:\n{asm}");
    }
}
