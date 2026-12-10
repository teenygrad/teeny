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

#ifndef TRITON_WASM_BACKEND_H
#define TRITON_WASM_BACKEND_H

#include <memory>
#include <set>
#include <string>

#include "llvm/Target/TargetMachine.h"
#include "llvm/TargetParser/Triple.h"

#include "CpuBackend.h"

namespace mlir {
namespace triton {

/// FFI-safe compilation options for the WebAssembly backend. Same shape as
/// X86CompileOptions; mirrored by `WasmCompileOptions` in rustc_mlir's ffi.rs.
struct WasmCompileOptions {
  const char *target_triple; /// LLVM triple, NULL = "wasm32-unknown-unknown"
  const char *cpu;           /// LLVM cpu name, NULL = "generic"
  const char *features;      /// LLVM target features, e.g. "+simd128"
  bool debug;
};

/// WebAssembly (wasm32) backend. CpuBackend lowers Triton IR through TritonCPU
/// IR to LLVM IR; none of its architecture-specific passes apply to wasm (they
/// are gated on x86/AArch64 features), so dots go through the generic
/// `vector.contract` lowering and LLVM's WebAssembly target maps the 128-bit
/// vectors onto `simd128`.
///
/// makeBIN links the object with `wasm-ld` into a small standalone module that
/// *imports* its linear memory (`env.memory`), so a host runtime can run every
/// kernel on one memory holding all the tensors: pointer arguments are plain
/// offsets into it. The entry point keeps the TritonCPU signature
/// (`args..., pid_x, pid_y, pid_z, grid_x, grid_y, grid_z`) and is exported by
/// name. Scalar math (`expf`, `tanhf`, ...) is left undefined and becomes
/// imports from `env`, which the host provides (e.g. from `Math`). The module's
/// shadow stack sits at the bottom of the memory (`--stack-first`), followed
/// by any constant data; it exports `__data_end` and `__heap_base` so the host
/// can place its buffers above them, and `__stack_pointer` so each thread can
/// run on its own stack. With the `atomics` feature the imported memory is
/// shared (for Web Workers).
class WasmBackend : public CpuBackend {
public:
  WasmBackend(std::string target, WasmCompileOptions options);

  virtual ~WasmBackend();

  virtual LogicalResult makeASM(MLIRContext &context, ModuleOp module) override;

  virtual LogicalResult makeBIN(MLIRContext &context, ModuleOp module) override;

protected:
  virtual std::string getTargetArch() const override;

  virtual std::set<std::string> getTargetFeatures() const override;

  /// There is no SLEEF/libmvec for wasm: scalar libm calls, resolved by the
  /// host through imports.
  virtual bool useVecLib(const std::set<std::string> &features) const override;

  virtual std::unique_ptr<llvm::TargetMachine> createTargetMachine() override;

  /// Kernels are downloaded by browsers, and vector.contract's full unroll
  /// makes a 64x64 dot hundreds of KB: dots are lowered as loops instead.
  /// TEENYC_WASM_UNROLL_DOTS=1 restores the unrolled lowering.
  virtual bool rollDots() const override;

  /// Math runs in the kernel as vectorized polynomials rather than one call
  /// per element into the host's `Math`; TEENYC_WASM_LIBM_MATH=1 keeps the
  /// host calls.
  virtual bool approximateMath() const override;

private:
  llvm::Triple targetTriple() const;
  std::string llvmCpu() const;
  std::string llvmFeatures() const;
  std::unique_ptr<llvm::Module> parseStoredLLVMIR(llvm::LLVMContext &context);
  LogicalResult emit(llvm::CodeGenFileType type, std::string &out);
  static std::string findWasmLd();

  std::string m_target_triple;
  std::string m_cpu;
  std::string m_features;
};

} // namespace triton
} // namespace mlir

#endif /*! TRITON_WASM_BACKEND_H */
