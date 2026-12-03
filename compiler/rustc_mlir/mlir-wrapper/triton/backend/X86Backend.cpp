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

#include "llvm/ADT/StringMap.h"
#include "llvm/MC/MCSubtargetInfo.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/TargetParser/Host.h"
#include "llvm/TargetParser/SubtargetFeature.h"

#include "X86Backend.h"

#include <cstdlib>

// libsleef.a is linked into every kernel .so, so it travels inside the
// compiler, as RiscvBackend's does.
#if defined(TEENY_SLEEF_X86_64_LIB) && defined(__ELF__)
__asm__(".pushsection .rodata.teeny_sleef_x86_64,\"a\",@progbits\n"
        ".balign 16\n"
        ".globl teeny_sleef_x86_64_begin\n"
        ".hidden teeny_sleef_x86_64_begin\n"
        "teeny_sleef_x86_64_begin:\n"
        ".incbin \"" TEENY_SLEEF_X86_64_LIB "\"\n"
        ".globl teeny_sleef_x86_64_end\n"
        ".hidden teeny_sleef_x86_64_end\n"
        "teeny_sleef_x86_64_end:\n"
        ".popsection\n");
extern "C" __attribute__((visibility("hidden"))) const char
    teeny_sleef_x86_64_begin[];
extern "C" __attribute__((visibility("hidden"))) const char
    teeny_sleef_x86_64_end[];
#define TEENY_HAVE_EMBEDDED_SLEEF 1
#endif

namespace mlir {
namespace triton {

X86Backend::X86Backend(std::string target, X86CompileOptions options)
    : ElfCpuBackend(target, options.target_triple, options.cpu,
                    options.features, options.debug) {}

X86Backend::~X86Backend() {}

void X86Backend::resolve() const {
  if (m_resolved) {
    return;
  }
  m_resolved = true;
  initializeLLVMTargets();

  // rustc resolves `-C target-cpu=native` before it gets here (see
  // resolve_x86 in rustc_codegen_llvm/src/mlir/target.rs); resolving it
  // again keeps a direct caller of the FFI correct too.
  std::string cpu = m_cpu.empty() ? "x86-64" : m_cpu;
  std::string features = m_features;
  if (cpu == "native") {
    cpu = llvm::sys::getHostCPUName().str();
    llvm::SubtargetFeatures host(features);
    for (const auto &feature : llvm::sys::getHostCPUFeatures()) {
      host.AddFeature(feature.first(), feature.second);
    }
    features = host.getString();
  }

  llvm::Triple triple = targetTriple();
  std::string error;
  const llvm::Target *target =
      llvm::TargetRegistry::lookupTarget(triple, error);
  if (!target) {
    m_resolve_error = error;
    return;
  }
  // Checked against a known-good cpu first: creating subtarget info for an
  // unknown cpu only warns, and quietly targets a generic one.
  std::unique_ptr<llvm::MCSubtargetInfo> base(
      target->createMCSubtargetInfo(triple, "x86-64", ""));
  if (!base || !base->isCPUStringValid(cpu)) {
    m_resolve_error = "`" + cpu + "` is not an x86 cpu LLVM knows (try " +
                      "x86-64-v2, x86-64-v3, x86-64-v4, a name such as " +
                      "znver4 or sapphirerapids, or native)";
    return;
  }
  std::unique_ptr<llvm::MCSubtargetInfo> sti(
      target->createMCSubtargetInfo(triple, cpu, features));

  // Every feature the cpu and features leave on ("+") or off ("-"), implied
  // ones included. The target machine is created with the cpu name too, which
  // turns a feature the caller disabled back on unless it is listed as off.
  // Tuning flags are left to the cpu name, which carries them.
  const llvm::FeatureBitset &bits = sti->getFeatureBits();
  std::string expanded;
  for (const llvm::SubtargetFeatureKV &kv : sti->getAllProcessorFeatures()) {
    llvm::StringRef key(kv.key());
    if (key.starts_with("tuning-")) {
      continue;
    }
    if (!expanded.empty()) {
      expanded += ",";
    }
    expanded += (bits.test(kv.Value) ? "+" : "-") + key.str();
  }
  m_resolved_cpu = cpu;
  m_resolved_features = expanded;
}

std::string X86Backend::llvmCpu() const {
  resolve();
  return m_resolved_cpu;
}

std::string X86Backend::llvmFeatures() const {
  resolve();
  return m_resolved_features;
}

std::unique_ptr<llvm::TargetMachine> X86Backend::createTargetMachine() {
  resolve();
  if (!m_resolve_error.empty()) {
    llvm::errs() << "X86Backend: " << m_resolve_error << "\n";
    return nullptr;
  }
  auto tm = ElfCpuBackend::createTargetMachine();
  // Fuse a multiply feeding an add into one FMA, as GPU backends do by default.
  // It rounds once instead of twice. TEENYC_X86_NO_FMA=1 keeps them separate.
  if (tm && !std::getenv("TEENYC_X86_NO_FMA")) {
    tm->Options.AllowFPOpFusion = llvm::FPOpFusion::Fast;
  }
  return tm;
}

bool X86Backend::useVecLib(const std::set<std::string> &features) const {
  return CpuBackend::useVecLib(features) && !findSleef().empty();
}

std::string X86Backend::vecLibArchive() const {
  return useVecLib(getTargetFeatures()) ? findSleef() : std::string();
}

std::string X86Backend::findSleef() {
  if (const char *override_path = std::getenv("TEENYC_SLEEF_X86_64_LIB")) {
    if (llvm::sys::fs::exists(override_path)) {
      return override_path;
    }
  }
#ifdef TEENY_HAVE_EMBEDDED_SLEEF
  static const std::string embedded = materializeArchive(
      llvm::StringRef(teeny_sleef_x86_64_begin,
                      teeny_sleef_x86_64_end - teeny_sleef_x86_64_begin),
      "libsleef-x86_64");
  return embedded;
#else
  return {};
#endif
}

} // namespace triton
} // namespace mlir
