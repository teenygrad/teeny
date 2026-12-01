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

#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/LegacyPassManager.h"
#include "llvm/IR/Module.h"
#include "llvm/IRReader/IRReader.h"
#include "llvm/MC/MCAsmBackend.h"
#include "llvm/MC/MCAsmInfo.h"
#include "llvm/MC/MCCodeEmitter.h"
#include "llvm/MC/MCContext.h"
#include "llvm/MC/MCInstrInfo.h"
#include "llvm/MC/MCObjectFileInfo.h"
#include "llvm/MC/MCObjectWriter.h"
#include "llvm/MC/MCParser/MCAsmParser.h"
#include "llvm/MC/MCParser/MCTargetAsmParser.h"
#include "llvm/MC/MCRegisterInfo.h"
#include "llvm/MC/MCStreamer.h"
#include "llvm/MC/MCSubtargetInfo.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/Program.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/TargetParser/Triple.h"

#include "riscv/Dialect/RVV/IR/Dialect.h"

#include "RiscvBackend.h"

#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/xxhash.h"

#include <cstdlib>

// libsleef.a is linked into every kernel .so, so it has to travel inside the
// compiler: an installed toolchain has no build tree to find it in, and the
// dist tarballs don't carry it as a separate file.
#if defined(TEENY_SLEEF_RISCV_LIB) && defined(__ELF__)
__asm__(".pushsection .rodata.teeny_sleef_riscv,\"a\",@progbits\n"
        ".balign 16\n"
        ".globl teeny_sleef_riscv_begin\n"
        ".hidden teeny_sleef_riscv_begin\n"
        "teeny_sleef_riscv_begin:\n"
        ".incbin \"" TEENY_SLEEF_RISCV_LIB "\"\n"
        ".globl teeny_sleef_riscv_end\n"
        ".hidden teeny_sleef_riscv_end\n"
        "teeny_sleef_riscv_end:\n"
        ".popsection\n");
extern "C" __attribute__((visibility("hidden"))) const char
    teeny_sleef_riscv_begin[];
extern "C" __attribute__((visibility("hidden"))) const char
    teeny_sleef_riscv_end[];
#define TEENY_HAVE_EMBEDDED_SLEEF 1
#endif

namespace mlir {
namespace triton {

RiscvBackend::RiscvBackend(std::string target, RiscvCompileOptions options)
    : ElfCpuBackend(target, options.target_triple, options.cpu,
                    options.features, options.debug) {}

RiscvBackend::~RiscvBackend() {}

void RiscvBackend::loadDialects(MLIRContext &context) {
  // The TritonCPU lowering does not produce RVVDialect ops yet. It is
  // registered so RVV-specific lowering has somewhere to represent RVV
  // concepts (see RVVDialect.td) once that lowering exists.
  DialectRegistry registry;
  registry.insert<mlir::rvv::RVVDialect>();
  context.appendDialectRegistry(registry);

  CpuBackend::loadDialects(context);
}

std::string RiscvBackend::llvmFeatures() const {
  // rustc passes the target spec's features plus -C target-feature (see
  // resolve_riscv in rustc_codegen_llvm/src/mlir/target.rs); that is where V
  // comes from. The fallback matters because a generic cpu name alone implies
  // no ISA extensions, which defaults codegen to the soft-float ABI
  // (lp64/ilp32) -- incompatible with the hard-float ABI (lp64d/ilp32d)
  // essentially all real RISC-V Linux userspace actually uses.
  if (!m_features.empty()) {
    return m_features;
  }
  return "+m,+a,+f,+d,+c";
}

std::string RiscvBackend::llvmCpu() const {
  // `m_cpu` (e.g. `spacemit-k3`, `generic-rvv1.0`) is a
  // Triton/RiscvBackend-side chip identifier, not an LLVM `-mcpu` name --
  // see RiscvCompileOptions in RiscvBackend.h -- and there is no mapping
  // from that vocabulary to a real LLVM cpu/feature string yet. Passing an
  // unrecognized name straight through is not just silently wrong: LLVM's
  // RISC-V backend calls report_fatal_error (aborting the whole process,
  // not a recoverable LogicalResult::failure()) when it can't derive a
  // valid XLen from the cpu, e.g. "LLVM ERROR: RV64 target requires an
  // RV64 CPU". So this always uses a real, generic LLVM cpu name matching
  // the triple's width, and ignores m_cpu. Extensions such as V come from
  // llvmFeatures() instead; a chip-name-to-LLVM-cpu mapping is still needed
  // before m_cpu can select chip-specific tuning.
  return targetTriple().isArch64Bit() ? "generic-rv64" : "generic-rv32";
}

std::string RiscvBackend::vecLibArchive() const {
  return useVecLib(getTargetFeatures()) ? findSleef() : std::string();
}

bool RiscvBackend::useVecLib(const std::set<std::string> &features) const {
  return features.count("v") != 0 && !findSleef().empty();
}

unsigned RiscvBackend::rvvMinVlen() const {
  const std::set<std::string> features = getTargetFeatures();
  if (features.count("v") == 0)
    return 0;
  // V implies Zvl128b; a Zvl<N>b feature raises the guarantee to N bits.
  unsigned vlen = 128;
  for (const std::string &feature : features) {
    llvm::StringRef f(feature);
    unsigned bits = 0;
    if (f.consume_front("zvl") && f.consume_back("b") &&
        !f.getAsInteger(10, bits))
      vlen = std::max(vlen, bits);
  }
  return vlen;
}

static llvm::StringRef embeddedSleef() {
#ifdef TEENY_HAVE_EMBEDDED_SLEEF
  return llvm::StringRef(teeny_sleef_riscv_begin,
                         teeny_sleef_riscv_end - teeny_sleef_riscv_begin);
#else
  return {};
#endif
}

std::string RiscvBackend::findSleef() {
  if (const char *override_path = std::getenv("TEENYC_SLEEF_RISCV_LIB")) {
    if (llvm::sys::fs::exists(override_path)) {
      return override_path;
    }
  }
  static const std::string embedded =
      materializeArchive(embeddedSleef(), "libsleef-riscv64");
  return embedded;
}

} // namespace triton
} // namespace mlir
