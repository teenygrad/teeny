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

#ifndef TRITON_ELF_CPU_BACKEND_H
#define TRITON_ELF_CPU_BACKEND_H

#include <memory>
#include <set>
#include <string>

#include "llvm/ADT/SmallVector.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/Target/TargetMachine.h"
#include "llvm/TargetParser/Triple.h"

#include "CpuBackend.h"

namespace mlir {
namespace triton {

/// A CPU backend whose kernels are ELF shared libraries, loaded with dlopen
/// and run on the host: RiscvBackend and X86Backend. CpuBackend lowers the
/// Triton module to LLVM IR; this class compiles that IR with LLVM for the
/// target triple, cpu and features the subclass names, assembles it, and
/// links it into a shared library with `ld.lld`.
class ElfCpuBackend : public CpuBackend {
public:
  /// `targetTriple`, `cpu` and `features` may be NULL (the backend's
  /// default); they are copied, so they need only outlive the constructor.
  ElfCpuBackend(std::string target, const char *targetTriple, const char *cpu,
                const char *features, bool debug);

  virtual ~ElfCpuBackend();

  virtual LogicalResult makeASM(MLIRContext &context, ModuleOp module) override;

  virtual LogicalResult makeBIN(MLIRContext &context, ModuleOp module) override;

protected:
  /// The triple's architecture name, e.g. "riscv64" or "x86_64".
  virtual std::string getTargetArch() const override;

  /// The features llvmFeatures() enables, without their "+".
  virtual std::set<std::string> getTargetFeatures() const override;

  /// A target machine for the triple, llvmCpu() and llvmFeatures().
  virtual std::unique_ptr<llvm::TargetMachine> createTargetMachine() override;

  /// The backend's name, for diagnostics.
  virtual const char *name() const = 0;

  /// The triple used when none was passed.
  virtual std::string defaultTriple() const = 0;

  /// The LLVM cpu name the target machine is created with.
  virtual std::string llvmCpu() const = 0;

  /// The LLVM feature string the target machine is created with, and that
  /// getTargetFeatures() reads, so pass selection and codegen always agree
  /// on the target. `m_features`, as rustc passed it, by default.
  virtual std::string llvmFeatures() const;

  /// The `ld.lld -m` emulation for the target, e.g. "elf_x86_64".
  virtual const char *linkerEmulation() const = 0;

  /// A static archive linked into every kernel after its object, such as
  /// the vector math library its calls resolve against; empty for none.
  virtual std::string vecLibArchive() const { return {}; }

  /// Writes `archive`, a static library embedded in the compiler, to
  /// `<user cache dir>/teenyc/<stem>-<content hash>.a` (once) and returns its
  /// path, for `ld.lld`; empty if `archive` is empty or it can't be written.
  static std::string materializeArchive(llvm::StringRef archive,
                                        llvm::StringRef stem);

  /// The normalized target triple, defaulting to defaultTriple().
  llvm::Triple targetTriple() const;

  // Copied out of the incoming compile options in the constructor rather
  // than storing their raw pointers: those are only guaranteed valid for the
  // duration of the constructor call (see MlirModule::_ffi_strings on the
  // Rust side). Empty means "not set" (a NULL pointer in the options).
  std::string m_target_triple;
  std::string m_cpu;
  std::string m_features;

private:
  /// Reparses `m_llvmir` (populated by makeLLVMIR) into `context`, logging
  /// why and returning nullptr on failure.
  std::unique_ptr<llvm::Module> parseStoredLLVMIR(llvm::LLVMContext &context);

  /// Assembles `m_asm` (populated by makeASM) into an ELF object in `objBuf`
  /// with LLVM's integrated assembler, using `tm`'s triple, cpu and features.
  LogicalResult assembleObject(const llvm::TargetMachine &tm,
                               llvm::SmallVectorImpl<char> &objBuf) const;

  /// Locates the `ld.lld` binary used to link makeBIN's object file into a
  /// shared library: `$TEENYC_LLD_PATH` if set, else the `rust-lld` copy
  /// bundled with this running `teenyc`'s own toolchain (see the .cpp),
  /// else the first `ld.lld` on `PATH` as a last resort. Returns an empty
  /// string if none are found.
  std::string findLld() const;
};

} // namespace triton
} // namespace mlir

#endif /*! TRITON_ELF_CPU_BACKEND_H */
