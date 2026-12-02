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

#ifndef TRITON_RISCV_BACKEND_H
#define TRITON_RISCV_BACKEND_H

#include <memory>
#include <set>
#include <stdint.h>
#include <string>

#include "llvm/Target/TargetMachine.h"
#include "llvm/TargetParser/Triple.h"

#include "ElfCpuBackend.h"

namespace mlir {
namespace triton {

// ---------------------------------------------------------------------------
// RISC-V backend compile options (FFI-safe / repr(C))
//
// Mirrors the FFI-safe struct conventions used by CudaCompileOptions in
// CudaBackend.h.
// ---------------------------------------------------------------------------

/// FFI-safe compilation options for the RISC-V backend.
struct RiscvCompileOptions {
  const char *target_triple; /// RISC-V target triple
  const char *cpu;           /// RISC-V CPU
  const char *features;      /// LLVM target features, e.g. "+m,+a,+f,+d,+c,+v"
  bool debug;
};

/// RISC-V backend: describes the RISC-V target to ElfCpuBackend, which
/// compiles and links the kernel into a shared library to dlopen.
class RiscvBackend : public ElfCpuBackend {
public:
  RiscvBackend(std::string target, RiscvCompileOptions options);

  virtual ~RiscvBackend();

  virtual void loadDialects(MLIRContext &context) override;

protected:
  virtual const char *name() const override { return "RiscvBackend"; }

  virtual std::string defaultTriple() const override { return "riscv64"; }

  /// A real, generic LLVM cpu name matching the triple's width rather than
  /// `m_cpu` -- see the comment in the .cpp for why forwarding that
  /// Triton-side chip identifier directly would abort the process instead of
  /// failing gracefully.
  virtual std::string llvmCpu() const override;

  /// `m_features` as passed by rustc, else the "+m,+a,+f,+d,+c" baseline.
  virtual std::string llvmFeatures() const override;

  virtual const char *linkerEmulation() const override { return "elf64lriscv"; }

  /// findSleef()'s libsleef.a when useVecLib() maps math onto it.
  virtual std::string vecLibArchive() const override;

  /// Uses libsleef's RVV functions when the target has V and findSleef()
  /// finds the library makeBIN links them from; libm otherwise.
  virtual bool useVecLib(const std::set<std::string> &features) const override;

  /// 128 bits with V, more with a Zvl<N>b feature, and 0 without V.
  virtual unsigned rvvMinVlen() const override;

private:
  /// Locates the riscv64 `libsleef.a` linked into kernels that call SLEEF:
  /// `$TEENYC_SLEEF_RISCV_LIB` if set, else the copy rustc_mlir's build
  /// script cross-built from `src/sleef`, which is embedded in the compiler
  /// and written to `<user cache dir>/teenyc/` on first use. Returns an empty
  /// string if neither is available.
  static std::string findSleef();
};

} // namespace triton
} // namespace mlir

#endif /*! TRITON_RISCV_BACKEND_H */
