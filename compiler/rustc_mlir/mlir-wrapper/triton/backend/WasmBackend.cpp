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
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/Program.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/TargetParser/Host.h"
#include "llvm/TargetParser/Triple.h"

#include "WasmBackend.h"

#include <cstdlib>

namespace mlir {
namespace triton {

WasmBackend::WasmBackend(std::string target, WasmCompileOptions options)
    : CpuBackend(target, options.debug),
      m_target_triple(options.target_triple ? options.target_triple : ""),
      m_cpu(options.cpu ? options.cpu : ""),
      m_features(options.features ? options.features : "") {}

WasmBackend::~WasmBackend() {}

llvm::Triple WasmBackend::targetTriple() const {
  return llvm::Triple(llvm::Triple::normalize(
      m_target_triple.empty() ? "wasm32-unknown-unknown" : m_target_triple));
}

std::string WasmBackend::getTargetArch() const {
  return targetTriple().getArchName().str();
}

std::string WasmBackend::llvmCpu() const {
  // `generic` already has sign-ext, mutable-globals, nontrapping-fptoint,
  // bulk-memory and multivalue; SIMD comes from the feature string.
  return m_cpu.empty() ? "generic" : m_cpu;
}

std::string WasmBackend::llvmFeatures() const {
  // rustc passes the target spec's features (`+simd128`) plus
  // -C target-feature (see resolve_wasm in rustc_codegen_llvm's mlir/target.rs).
  return m_features.empty() ? "+simd128" : m_features;
}

std::set<std::string> WasmBackend::getTargetFeatures() const {
  const std::string featureString = llvmFeatures();
  llvm::SmallVector<llvm::StringRef, 16> parts;
  llvm::StringRef(featureString).split(parts, ',', /*MaxSplit=*/-1,
                                       /*KeepEmpty=*/false);
  std::set<std::string> features;
  for (llvm::StringRef part : parts) {
    part = part.trim();
    if (part.consume_front("+")) {
      features.insert(part.str());
    }
  }
  return features;
}

bool WasmBackend::rollDots() const {
  return !std::getenv("TEENYC_WASM_UNROLL_DOTS");
}

bool WasmBackend::approximateMath() const {
  return !std::getenv("TEENYC_WASM_LIBM_MATH");
}

bool WasmBackend::useVecLib(const std::set<std::string> &) const {
  return false;
}

std::unique_ptr<llvm::TargetMachine> WasmBackend::createTargetMachine() {
  initializeLLVMTargets();

  llvm::Triple triple = targetTriple();
  std::string targetError;
  const llvm::Target *target =
      llvm::TargetRegistry::lookupTarget(triple, targetError);
  if (!target) {
    llvm::errs() << "WasmBackend: " << targetError << "\n";
    return nullptr;
  }

  // Static: makeBIN links a standalone module at fixed addresses (the host
  // keeps its buffers above __heap_base). O3: kernels are hot loops and
  // compile time is cached per kernel. Core wasm has no FMA, so no fusion.
  llvm::TargetOptions opts;
  std::unique_ptr<llvm::TargetMachine> tm(target->createTargetMachine(
      triple, llvmCpu(), llvmFeatures(), opts, llvm::Reloc::Static, std::nullopt,
      llvm::CodeGenOptLevel::Aggressive));
  if (!tm) {
    llvm::errs() << "WasmBackend: failed to create target machine for "
                 << triple.getTriple() << " (cpu=" << llvmCpu() << ")\n";
  }
  return tm;
}

std::unique_ptr<llvm::Module>
WasmBackend::parseStoredLLVMIR(llvm::LLVMContext &context) {
  auto buf = llvm::MemoryBuffer::getMemBuffer(m_llvmir, "<wasm-llvm-ir>");
  llvm::SMDiagnostic err;
  auto mod = llvm::parseIR(buf->getMemBufferRef(), err, context);
  if (!mod) {
    err.print("WasmBackend", llvm::errs());
  }
  return mod;
}

LogicalResult WasmBackend::emit(llvm::CodeGenFileType type, std::string &out) {
  auto tm = createTargetMachine();
  if (!tm) {
    return failure();
  }
  llvm::LLVMContext llvmContext;
  auto mod = parseStoredLLVMIR(llvmContext);
  if (!mod) {
    return failure();
  }
  llvm::SmallVector<char, 0> buf;
  {
    llvm::raw_svector_ostream os(buf);
    llvm::legacy::PassManager pm;
    if (tm->addPassesToEmitFile(pm, os, nullptr, type)) {
      llvm::errs() << "WasmBackend: target cannot emit this file type\n";
      return failure();
    }
    pm.run(*mod);
  }
  out.assign(buf.data(), buf.size());
  return success();
}

LogicalResult WasmBackend::makeASM(MLIRContext &context, ModuleOp module) {
  return emit(llvm::CodeGenFileType::AssemblyFile, m_asm);
}

LogicalResult WasmBackend::makeBIN(MLIRContext &context, ModuleOp module) {
  std::string obj;
  if (failed(emit(llvm::CodeGenFileType::ObjectFile, obj))) {
    return failure();
  }

  llvm::SmallString<128> objPath, wasmPath;
  if (auto ec =
          llvm::sys::fs::createTemporaryFile("wasm_kernel", "o", objPath)) {
    llvm::errs() << "WasmBackend: failed to create temp object file: "
                 << ec.message() << "\n";
    return failure();
  }
  if (auto ec =
          llvm::sys::fs::createTemporaryFile("wasm_kernel", "wasm", wasmPath)) {
    llvm::errs() << "WasmBackend: failed to create temp module file: "
                 << ec.message() << "\n";
    llvm::sys::fs::remove(objPath);
    return failure();
  }
  auto removeTemps = llvm::make_scope_exit([&] {
    llvm::sys::fs::remove(objPath);
    llvm::sys::fs::remove(wasmPath);
  });
  {
    std::error_code ec;
    llvm::raw_fd_ostream objFile(objPath, ec, llvm::sys::fs::OF_None);
    if (ec) {
      llvm::errs() << "WasmBackend: failed to write temp object file: "
                   << ec.message() << "\n";
      return failure();
    }
    objFile << obj;
  }

  std::string ldPath = findWasmLd();
  if (ldPath.empty()) {
    llvm::errs() << "WasmBackend: could not find `wasm-ld` to link the kernel "
                    "(set $TEENYC_WASM_LD_PATH, or put wasm-ld on PATH)\n";
    return failure();
  }
  // A reactor-style module: no `_start`, every non-hidden function exported
  // (the kernel entry points), memory imported from the host, libm calls left
  // as `env` imports. The 1 MiB shadow stack goes first so a stack overflow
  // traps at address 0 instead of corrupting data.
  // With the `atomics` feature (the threaded capability) the module imports
  // a *shared* memory, so Web Workers can run program ids in parallel on the
  // same tensors; each worker gives its instance its own stack by setting the
  // exported __stack_pointer. The import's maximum must cover the host's
  // memory, so it is the full 4 GiB.
  const bool shared = getTargetFeatures().count("atomics") != 0;
  llvm::SmallVector<llvm::StringRef, 20> args = {
      ldPath,
      "--no-entry",
      "--export-dynamic",
      "--import-memory",
      "--allow-undefined",
      "--stack-first",
      "-z",
      "stack-size=1048576",
      "--export=__heap_base",
      "--export=__data_end",
      "--export=__stack_pointer",
      "--strip-debug",
      "-o",
      wasmPath,
      objPath};
  if (shared) {
    args.push_back("--shared-memory");
    args.push_back("--max-memory=4294967296");
  }
  std::string errMsg;
  int rc = llvm::sys::ExecuteAndWait(ldPath, args, std::nullopt, {}, 0, 0,
                                     &errMsg);
  if (rc != 0) {
    llvm::errs() << "WasmBackend: wasm-ld failed (exit " << rc
                 << "): " << errMsg << "\n";
    return failure();
  }
  auto wasmBuf = llvm::MemoryBuffer::getFile(wasmPath);
  if (!wasmBuf) {
    llvm::errs() << "WasmBackend: failed to read linked module: "
                 << wasmBuf.getError().message() << "\n";
    return failure();
  }
  m_bin.assign((*wasmBuf)->getBufferStart(), (*wasmBuf)->getBufferEnd());
  return success();
}

/// `$TEENYC_WASM_LD_PATH`, else the toolchain's bundled
/// `lib/rustlib/<host>/bin/gcc-ld/wasm-ld` (a wrapper running
/// `rust-lld -flavor wasm`), else `wasm-ld` on PATH.
std::string WasmBackend::findWasmLd() {
  if (const char *p = std::getenv("TEENYC_WASM_LD_PATH")) {
    if (llvm::sys::fs::exists(p))
      return p;
  }
  std::string exePath = llvm::sys::fs::getMainExecutable(
      nullptr, reinterpret_cast<void *>(&WasmBackend::findWasmLd));
  if (!exePath.empty()) {
    llvm::SmallString<256> dir(exePath);
    llvm::sys::path::remove_filename(dir);
    llvm::sys::path::remove_filename(dir);
    llvm::sys::path::append(dir, "lib", "rustlib");
    std::error_code ec;
    for (llvm::sys::fs::directory_iterator it(dir, ec), end; !ec && it != end;
         it.increment(ec)) {
      llvm::SmallString<256> c(it->path());
      llvm::sys::path::append(c, "bin", "gcc-ld", "wasm-ld");
      if (llvm::sys::fs::exists(c))
        return std::string(c);
    }
  }
  if (auto found = llvm::sys::findProgramByName("wasm-ld"))
    return *found;
  return {};
}

} // namespace triton
} // namespace mlir
