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

#ifndef TRITON_X86_BACKEND_H
#define TRITON_X86_BACKEND_H

#include <set>
#include <string>

#include "ElfCpuBackend.h"

namespace mlir {
namespace triton {

/// FFI-safe compilation options for the x86_64 backend (repr(C)).
struct X86CompileOptions {
  /// LLVM triple; NULL means x86_64-unknown-linux-gnu.
  const char *target_triple;
  /// LLVM cpu, e.g. "x86-64-v3" or "znver4"; NULL means "x86-64".
  const char *cpu;
  /// LLVM target features, e.g. "+avx512f,+amx-tile".
  const char *features;
  bool debug;
};

/// x86_64 backend: describes an x86_64 Linux target to ElfCpuBackend, which
/// compiles and links the kernel into a shared library to dlopen.
///
/// CpuBackend chooses its vector lowerings (AMX, AVX-512 FMA, BF16
/// emulation, the vector math library) by feature name, so the cpu and
/// features are expanded with LLVM's own tables into every feature they
/// enable: `x86-64-v4` alone turns on avx512f, and avx512f turns on avx2.
/// The expanded list is what the target machine is created with too, so
/// pass selection and codegen agree on the target.
class X86Backend : public ElfCpuBackend {
public:
  X86Backend(std::string target, X86CompileOptions options);

  virtual ~X86Backend();

protected:
  virtual const char *name() const override { return "X86Backend"; }

  virtual std::string defaultTriple() const override {
    return "x86_64-unknown-linux-gnu";
  }

  /// `m_cpu`, "x86-64" when none was given, and the host's for "native".
  virtual std::string llvmCpu() const override;

  /// Every feature the cpu and `m_features` enable, as "+name,...".
  virtual std::string llvmFeatures() const override;

  virtual const char *linkerEmulation() const override { return "elf_x86_64"; }

  /// Fails, after saying why, when the cpu is not one LLVM knows.
  virtual std::unique_ptr<llvm::TargetMachine> createTargetMachine() override;

  /// findSleef()'s libsleef.a when useVecLib() maps math onto it.
  virtual std::string vecLibArchive() const override;

  /// SLEEF when the target can call it (CpuBackend::useVecLib) and
  /// findSleef() finds the library makeBIN links it from; libm otherwise.
  virtual bool useVecLib(const std::set<std::string> &features) const override;

private:
  /// Resolves the cpu and expands the features, once.
  void resolve() const;

  /// Locates the x86_64 `libsleef.a` linked into kernels that call SLEEF:
  /// `$TEENYC_SLEEF_X86_64_LIB` if set, else the copy rustc_mlir's build
  /// script built, embedded in the compiler. Empty if neither is available.
  static std::string findSleef();

  mutable bool m_resolved = false;
  mutable std::string m_resolved_cpu;
  mutable std::string m_resolved_features;
  mutable std::string m_resolve_error;
};

} // namespace triton
} // namespace mlir

#endif /*! TRITON_X86_BACKEND_H */
