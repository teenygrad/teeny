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

    /// `y = x * y + y` on f32.
    const MUL_ADD: &str = r#"
module {
  tt.func public @mul_add(%xp: !tt.ptr<f32>, %yp: !tt.ptr<f32>) {
    %r = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32>
    %xs = tt.splat %xp : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>>
    %xa = tt.addptr %xs, %r : tensor<16x!tt.ptr<f32>>, tensor<16xi32>
    %x = tt.load %xa : tensor<16x!tt.ptr<f32>>
    %ys = tt.splat %yp : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>>
    %ya = tt.addptr %ys, %r : tensor<16x!tt.ptr<f32>>, tensor<16xi32>
    %y = tt.load %ya : tensor<16x!tt.ptr<f32>>
    %m = arith.mulf %x, %y : tensor<16xf32>
    %z = arith.addf %m, %y : tensor<16xf32>
    tt.store %ya, %z : tensor<16x!tt.ptr<f32>>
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

    /// [`x86_asm_with_features`] with only the features `cpu` has.
    fn x86_asm(ttir: &str, cpu: &str) -> Option<String> {
        x86_asm_with_features(ttir, cpu, "")
    }

    /// Compiles `ttir` for x86_64 with `cpu` and `features` and returns the assembly. As for
    /// [`riscv_asm`], linking needs a sysroot a unit test lacks, so the result isn't checked.
    fn x86_asm_with_features(ttir: &str, cpu: &str, features: &str) -> Option<String> {
        let context = create_test_context();
        load_triton_dialect(&context);
        let module = Module::parse(&context, ttir).expect("valid TTIR");

        let cpu = CString::new(cpu).unwrap();
        let features = CString::new(features).unwrap();
        let mut options = CompileOptions::default_x86();
        // Safety: default_x86() selects the x86 variant of the union, and `cpu` and `features`
        // outlive the compiler that reads them.
        unsafe {
            options.data.x86.cpu = cpu.as_ptr();
            options.data.x86.features = features.as_ptr();
        }
        let mut compiler = TritonCompiler::new(context.to_raw(), "x86", &options)?;
        let _linked = compiler.compile(module.to_raw());
        compiler.get_asm().filter(|asm| !asm.is_empty()).map(str::to_owned)
    }

    /// How a dot kernel's `K x 16` right operand is made from its 1-D load.
    #[derive(Clone, Copy, Debug)]
    enum Weights {
        /// Loaded as `[K, N]`.
        ColumnsInterleaved,
        /// Loaded as `[N, K]` and transposed.
        Transposed,
        /// Loaded as `[K / 4, N, 4]`, transposed and reshaped.
        Packed,
    }

    /// `c[2, 16] = a[2, k] . b[k, 16]` on i8 operands with an i32 result.
    fn int8_dot(k: usize, weights: Weights) -> String {
        let (bn, an) = (k * 16, k * 2);
        let b = match weights {
            Weights::ColumnsInterleaved => {
                format!("%b = tt.reshape %b1 : tensor<{bn}xi8> -> tensor<{k}x16xi8>")
            }
            Weights::Transposed => format!(
                "%b2 = tt.reshape %b1 : tensor<{bn}xi8> -> tensor<16x{k}xi8>
    %b = tt.trans %b2 {{order = array<i32: 1, 0>}} : tensor<16x{k}xi8> -> tensor<{k}x16xi8>"
            ),
            Weights::Packed => format!(
                "%b2 = tt.reshape %b1 : tensor<{bn}xi8> -> tensor<{q}x16x4xi8>
    %b3 = tt.trans %b2 {{order = array<i32: 0, 2, 1>}} : tensor<{q}x16x4xi8> -> tensor<{q}x4x16xi8>
    %b = tt.reshape %b3 : tensor<{q}x4x16xi8> -> tensor<{k}x16xi8>",
                q = k / 4
            ),
        };
        format!(
            r#"
module {{
  tt.func public @int8_dot(%ap: !tt.ptr<i8>, %bp: !tt.ptr<i8>, %cp: !tt.ptr<i32>) {{
    %ar = tt.make_range {{end = {an} : i32, start = 0 : i32}} : tensor<{an}xi32>
    %as = tt.splat %ap : !tt.ptr<i8> -> tensor<{an}x!tt.ptr<i8>>
    %aa = tt.addptr %as, %ar : tensor<{an}x!tt.ptr<i8>>, tensor<{an}xi32>
    %a1 = tt.load %aa : tensor<{an}x!tt.ptr<i8>>
    %a = tt.reshape %a1 : tensor<{an}xi8> -> tensor<2x{k}xi8>
    %br = tt.make_range {{end = {bn} : i32, start = 0 : i32}} : tensor<{bn}xi32>
    %bs = tt.splat %bp : !tt.ptr<i8> -> tensor<{bn}x!tt.ptr<i8>>
    %ba = tt.addptr %bs, %br : tensor<{bn}x!tt.ptr<i8>>, tensor<{bn}xi32>
    %b1 = tt.load %ba : tensor<{bn}x!tt.ptr<i8>>
    {b}
    %cr = tt.make_range {{end = 32 : i32, start = 0 : i32}} : tensor<32xi32>
    %cs = tt.splat %cp : !tt.ptr<i32> -> tensor<32x!tt.ptr<i32>>
    %ca = tt.addptr %cs, %cr : tensor<32x!tt.ptr<i32>>, tensor<32xi32>
    %c1 = tt.load %ca : tensor<32x!tt.ptr<i32>>
    %c = tt.reshape %c1 : tensor<32xi32> -> tensor<2x16xi32>
    %d = tt.dot %a, %b, %c : tensor<2x{k}xi8> * tensor<{k}x16xi8> -> tensor<2x16xi32>
    %d1 = tt.reshape %d : tensor<2x16xi32> -> tensor<32xi32>
    tt.store %ca, %d1 : tensor<32x!tt.ptr<i32>>
    tt.return
  }}
}}
"#
        )
    }

    #[test]
    fn gather_lowers_to_pshufb_with_ssse3() {
        for cpu in ["x86-64-v2", "x86-64-v3", "x86-64-v4"] {
            let asm = x86_asm(GATHER_I8_TABLE, cpu)
                .unwrap_or_else(|| panic!("tt.gather compiles for {cpu}"));
            // `pshufb` also matches its VEX form, `vpshufb`. Narrowing the indices can use
            // one too, so the index-by-index byte inserts of the portable lowering must also
            // be gone.
            assert!(asm.contains("pshufb"), "expected pshufb for {cpu}:\n{asm}");
            assert!(!asm.contains("pinsrb"), "bytes gathered one by one for {cpu}:\n{asm}");
        }
    }

    #[test]
    fn gather_compiles_without_ssse3() {
        let asm = x86_asm(GATHER_I8_TABLE, "x86-64").expect("tt.gather compiles for x86-64");
        assert!(!asm.contains("pshufb"), "pshufb without SSSE3:\n{asm}");
    }

    #[test]
    fn gather_of_8_bit_floats_compiles_for_x86() {
        // The byte shuffles take i8 vectors only.
        let ttir = GATHER_I8_TABLE
            .replace("!tt.ptr<i8>", "!tt.ptr<f8E4M3FN>")
            .replace("tensor<16xi8>", "tensor<16xf8E4M3FN>");
        for cpu in ["x86-64", "x86-64-v2", "x86-64-v3", "x86-64-v4"] {
            assert!(x86_asm(&ttir, cpu).is_some(), "f8 tt.gather compiles for {cpu}");
        }
    }

    #[test]
    fn int8_dot_lowers_to_vpdpbusd_with_vnni() {
        // AVX-VNNI alone, AVX512-VNNI with VL, and both.
        for cpu in ["alderlake", "znver4", "znver5"] {
            for weights in [Weights::ColumnsInterleaved, Weights::Transposed, Weights::Packed] {
                let asm = x86_asm(&int8_dot(8, weights), cpu)
                    .unwrap_or_else(|| panic!("{weights:?} dot compiles for {cpu}"));
                assert!(asm.contains("vpdpbusd"), "{weights:?} for {cpu}:\n{asm}");
            }
        }
    }

    #[test]
    fn int8_dot_compiles_without_vnni() {
        for cpu in ["x86-64", "x86-64-v3", "x86-64-v4"] {
            let asm = x86_asm(&int8_dot(8, Weights::Transposed), cpu)
                .unwrap_or_else(|| panic!("int8 dot compiles for {cpu}"));
            assert!(!asm.contains("vpdpbusd"), "vpdpbusd without VNNI for {cpu}:\n{asm}");
        }
    }

    #[test]
    fn int8_dot_with_a_partial_chunk_compiles_with_vnni() {
        // K = 2 is not a whole number of vpdpbusd's four-byte groups, so it takes the
        // generic lowering.
        assert!(x86_asm(&int8_dot(2, Weights::Transposed), "alderlake").is_some());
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

    #[test]
    fn x86_features_turned_off_stay_off() {
        // The cpu name implies the feature, so codegen has to be told it is off as well.
        let on = x86_asm(GATHER_I8_TABLE, "x86-64-v3").expect("tt.gather compiles for x86-64-v3");
        assert!(on.contains("%ymm"), "expected AVX code in:\n{on}");
        let off = x86_asm_with_features(GATHER_I8_TABLE, "x86-64-v3", "-avx")
            .expect("tt.gather compiles without AVX");
        assert!(!off.contains("%ymm") && !off.contains("vmov"), "AVX code despite -avx:\n{off}");

        // Turning a feature off leaves the cpu's others alone.
        let no_f16c = x86_asm_with_features(GATHER_I8_TABLE, "x86-64-v3", "-f16c")
            .expect("tt.gather compiles without F16C");
        assert_eq!(on, no_f16c);

        // The last setting of a feature wins.
        let back_on = x86_asm_with_features(GATHER_I8_TABLE, "x86-64-v3", "-avx2,+avx2")
            .expect("tt.gather compiles");
        assert!(back_on.contains("%ymm"), "expected AVX code in:\n{back_on}");
    }

    #[test]
    fn multiply_adds_fuse_where_the_cpu_has_fma() {
        for cpu in ["x86-64-v3", "x86-64-v4"] {
            let asm = x86_asm(MUL_ADD, cpu).unwrap_or_else(|| panic!("compiles for {cpu}"));
            assert!(asm.contains("vfmadd"), "expected vfmadd for {cpu}:\n{asm}");
            assert!(!asm.contains("mulps"), "separate multiply for {cpu}:\n{asm}");
        }
        // Without FMA the pair stays apart; ivybridge has AVX but no FMA. A call to libm's
        // fmaf per lane would be worse than either.
        for (cpu, features) in
            [("x86-64", ""), ("x86-64-v2", ""), ("ivybridge", ""), ("x86-64-v3", "-fma")]
        {
            let asm = x86_asm_with_features(MUL_ADD, cpu, features)
                .unwrap_or_else(|| panic!("compiles for {cpu} {features}"));
            assert!(!asm.contains("vfmadd"), "vfmadd for {cpu} {features}:\n{asm}");
            assert!(!asm.contains("fmaf"), "fmaf call for {cpu} {features}:\n{asm}");
            assert!(asm.contains("mulps") && asm.contains("addps"), "{cpu} {features}:\n{asm}");
        }
    }
}
