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

#include "ElfCpuBackend.h"

#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/xxhash.h"

#include <cstdlib>

namespace mlir {
namespace triton {

ElfCpuBackend::ElfCpuBackend(std::string target, const char *targetTriple,
                             const char *cpu, const char *features,
                             bool debug)
    : CpuBackend(target, debug),
      m_target_triple(targetTriple ? targetTriple : ""), m_cpu(cpu ? cpu : ""),
      m_features(features ? features : "") {}

ElfCpuBackend::~ElfCpuBackend() {}

LogicalResult ElfCpuBackend::makeASM(MLIRContext &context, ModuleOp module) {
  auto tm = createTargetMachine();
  if (!tm) {
    return failure();
  }

  llvm::LLVMContext llvmContext;
  auto mod = parseStoredLLVMIR(llvmContext);
  if (!mod) {
    return failure();
  }

  llvm::SmallVector<char, 0> asmBuf;
  {
    llvm::raw_svector_ostream os(asmBuf);
    llvm::legacy::PassManager pm;
    if (tm->addPassesToEmitFile(pm, os, nullptr,
                                llvm::CodeGenFileType::AssemblyFile)) {
      llvm::errs() << name() << ": failed to add passes to emit assembly\n";
      return failure();
    }
    pm.run(*mod);
  }

  m_asm.assign(asmBuf.data(), asmBuf.size());
  return success();
}

LogicalResult ElfCpuBackend::makeBIN(MLIRContext &context, ModuleOp module) {
  // TritonCompiler::compile only calls makeBIN after makeASM succeeded, so the
  // module has already been through codegen once. Assembling that output is
  // far cheaper than running instruction selection a second time.
  if (m_asm.empty()) {
    llvm::errs() << name() << ": makeBIN needs the assembly makeASM emits\n";
    return failure();
  }

  auto tm = createTargetMachine();
  if (!tm) {
    return failure();
  }

  llvm::SmallVector<char, 0> objBuf;
  if (failed(assembleObject(*tm, objBuf))) {
    return failure();
  }

  // Link the object into a shared library so it can be dlopen'd and run at
  // runtime. Uses LLD as a cross-linker (it can target any ELF architecture
  // regardless of the host's, unlike the host's own `cc`/`ld`).
  llvm::SmallString<128> objPath;
  if (auto ec =
          llvm::sys::fs::createTemporaryFile("teeny_kernel", "o", objPath)) {
    llvm::errs() << name() << ": failed to create temp object file: "
                 << ec.message() << "\n";
    return failure();
  }
  llvm::SmallString<128> soPath;
  if (auto ec =
          llvm::sys::fs::createTemporaryFile("teeny_kernel", "so", soPath)) {
    llvm::errs() << name() << ": failed to create temp shared object file: "
                 << ec.message() << "\n";
    llvm::sys::fs::remove(objPath);
    return failure();
  }
  auto removeTemps = llvm::make_scope_exit([&] {
    llvm::sys::fs::remove(objPath);
    llvm::sys::fs::remove(soPath);
  });

  {
    std::error_code ec;
    llvm::raw_fd_ostream objFile(objPath, ec, llvm::sys::fs::OF_None);
    if (ec) {
      llvm::errs() << name() << ": failed to write temp object file: "
                   << ec.message() << "\n";
      return failure();
    }
    objFile << llvm::StringRef(objBuf.data(), objBuf.size());
  }

  std::string lldPath = findLld();
  if (lldPath.empty()) {
    llvm::errs()
        << name() << ": could not find `ld.lld` to link the kernel's shared "
           "library (set $TEENYC_LLD_PATH, or put ld.lld on PATH)\n";
    return failure();
  }
  llvm::errs() << name() << ": linking with " << lldPath << "\n";

  llvm::SmallVector<llvm::StringRef, 8> args = {
      lldPath, "-shared", "-m", linkerEmulation(), "-o", soPath, objPath};
  // Linked statically, so the kernel carries the vector math functions it
  // calls and the device needs nothing installed. The archive must follow
  // the object for its members to resolve the object's references.
  std::string vecLib = vecLibArchive();
  if (!vecLib.empty()) {
    args.push_back(vecLib);
  }
  std::string errMsg;
  int rc = llvm::sys::ExecuteAndWait(lldPath, args, std::nullopt, {}, 0, 0,
                                     &errMsg);
  if (rc != 0) {
    llvm::errs() << name() << ": ld.lld failed (exit " << rc
                 << "): " << errMsg << "\n";
    return failure();
  }

  auto soBuf = llvm::MemoryBuffer::getFile(soPath);
  if (!soBuf) {
    llvm::errs() << name() << ": failed to read linked shared library: "
                 << soBuf.getError().message() << "\n";
    return failure();
  }

  m_bin.assign((*soBuf)->getBufferStart(), (*soBuf)->getBufferEnd());
  return success();
}

LogicalResult
ElfCpuBackend::assembleObject(const llvm::TargetMachine &tm,
                             llvm::SmallVectorImpl<char> &objBuf) const {
  // Build the MC layer from the target machine makeASM emitted with: the
  // assembler rejects instructions, such as RVV's or AVX-512's, whose
  // extensions its subtarget lacks.
  const llvm::Target &target = tm.getTarget();
  const llvm::Triple &triple = tm.getTargetTriple();
  const llvm::MCTargetOptions &mcOptions = tm.Options.MCOptions;

  std::unique_ptr<llvm::MCRegisterInfo> mri(target.createMCRegInfo(triple));
  std::unique_ptr<llvm::MCAsmInfo> mai(
      mri ? target.createMCAsmInfo(*mri, triple, mcOptions) : nullptr);
  std::unique_ptr<llvm::MCSubtargetInfo> sti(target.createMCSubtargetInfo(
      triple, tm.getTargetCPU(), tm.getTargetFeatureString()));
  std::unique_ptr<llvm::MCInstrInfo> mcii(target.createMCInstrInfo());
  if (!mri || !mai || !sti || !mcii) {
    llvm::errs() << name() << ": failed to create the MC target description "
                    "for "
                 << triple.getTriple() << "\n";
    return failure();
  }

  llvm::SourceMgr srcMgr;
  srcMgr.AddNewSourceBuffer(
      llvm::MemoryBuffer::getMemBuffer(m_asm, "<asm>"), llvm::SMLoc());

  llvm::MCContext ctx(triple, *mai, *mri, *sti, &srcMgr);
  std::unique_ptr<llvm::MCObjectFileInfo> mofi(
      target.createMCObjectFileInfo(ctx, tm.isPositionIndependent()));
  ctx.setObjectFileInfo(mofi.get());

  std::unique_ptr<llvm::MCAsmBackend> mab(
      target.createMCAsmBackend(*sti, *mri, mcOptions));
  std::unique_ptr<llvm::MCCodeEmitter> emitter(
      target.createMCCodeEmitter(*mcii, ctx));
  if (!mab || !emitter) {
    llvm::errs() << name() << ": failed to create the assembler backend\n";
    return failure();
  }

  llvm::raw_svector_ostream os(objBuf);
  std::unique_ptr<llvm::MCObjectWriter> writer = mab->createObjectWriter(os);
  std::unique_ptr<llvm::MCStreamer> streamer(target.createMCObjectStreamer(
      triple, ctx, std::move(mab), std::move(writer), std::move(emitter),
      *sti));

  std::unique_ptr<llvm::MCAsmParser> parser(
      llvm::createMCAsmParser(srcMgr, ctx, *streamer, *mai));
  std::unique_ptr<llvm::MCTargetAsmParser> targetParser(
      target.createMCAsmParser(*sti, *parser, *mcii));
  if (!targetParser) {
    llvm::errs() << name() << ": " << triple.getTriple()
                 << " has no assembly parser\n";
    return failure();
  }
  parser->setTargetParser(*targetParser);

  // Diagnostics go through srcMgr; Run returns true if there were any errors.
  if (parser->Run(/*NoInitialTextSection=*/false)) {
    llvm::errs() << name() << ": failed to assemble makeASM's output\n";
    return failure();
  }
  return success();
}

llvm::Triple ElfCpuBackend::targetTriple() const {
  return llvm::Triple(llvm::Triple::normalize(
      m_target_triple.empty() ? defaultTriple() : m_target_triple));
}

std::string ElfCpuBackend::getTargetArch() const {
  return targetTriple().getArchName().str();
}

std::string ElfCpuBackend::llvmFeatures() const { return m_features; }

std::set<std::string> ElfCpuBackend::getTargetFeatures() const {
  // CpuBackend selects passes by bare feature name, so keep only the
  // extensions the LLVM feature string enables, without their "+".
  const std::string featureString = llvmFeatures();
  llvm::SmallVector<llvm::StringRef, 8> parts;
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

std::unique_ptr<llvm::TargetMachine> ElfCpuBackend::createTargetMachine() {
  initializeLLVMTargets();

  llvm::Triple triple = targetTriple();
  std::string targetError;
  const llvm::Target *target =
      llvm::TargetRegistry::lookupTarget(triple, targetError);
  if (!target) {
    llvm::errs() << name() << ": " << targetError << "\n";
    return nullptr;
  }

  std::string cpu = llvmCpu();

  // PIC: makeBIN links the resulting object into a shared library.
  llvm::TargetOptions opts;
  std::unique_ptr<llvm::TargetMachine> tm(target->createTargetMachine(
      triple, cpu, llvmFeatures(), opts, llvm::Reloc::PIC_, std::nullopt,
      llvm::CodeGenOptLevel::Default));
  if (!tm) {
    llvm::errs() << name() << ": failed to create target machine for "
                 << triple.getTriple() << " (cpu=" << cpu << ")\n";
  }
  return tm;
}

std::unique_ptr<llvm::Module>
ElfCpuBackend::parseStoredLLVMIR(llvm::LLVMContext &context) {
  auto buf = llvm::MemoryBuffer::getMemBuffer(m_llvmir, "<llvm-ir>");
  llvm::SMDiagnostic err;
  auto mod = llvm::parseIR(buf->getMemBufferRef(), err, context);
  if (!mod) {
    err.print(name(), llvm::errs());
  }
  return mod;
}

/// Locates the `rust-lld` copy bundled with the running `teenyc`'s own
/// toolchain, at `<prefix>/lib/rustlib/<host-target>/bin/gcc-ld/ld.lld`
/// (present on any standard rustup/cargo-teeny install, precisely so a
/// compiler like this one can self-contained-link without depending on a
/// system linker package). `<prefix>` is derived from the running
/// executable's own path (`<prefix>/bin/teenyc`) rather than assumed, so
/// this works regardless of install location. `<host-target>` is found by
/// scanning `lib/rustlib/*` rather than constructed from a triple string,
/// since only the host's own subdirectory ships `bin/gcc-ld/ld.lld` and its
/// exact spelling doesn't need to match LLVM's triple formatting this way.
///
/// Named `ld.lld` (not the bare `rust-lld` binary one level up) because
/// LLD's driver selects its ELF/Darwin/etc. "flavor" from argv[0]'s
/// basename by default; invoking the bare `rust-lld` binary directly with
/// this backend's plain `-shared -m ... -o ...` arguments (no `-flavor`
/// flag) would not reliably select the ELF driver the way invoking a
/// binary actually named `ld.lld` does.
static std::string findToolchainLld() {
  // Passing this function's own address is the standard LLVM idiom for
  // getMainExecutable's dladdr-based fallback path (used on platforms
  // without a reliable /proc/self/exe equivalent); it never needs to be
  // called.
  std::string exePath = llvm::sys::fs::getMainExecutable(
      nullptr, reinterpret_cast<void *>(&findToolchainLld));
  if (exePath.empty()) {
    return {};
  }

  // exePath is <prefix>/bin/teenyc (or /rustc, /cargo-teeny's teenyc, etc.)
  // -- strip twice to get <prefix>.
  llvm::SmallString<256> rustlibDir(exePath);
  llvm::sys::path::remove_filename(rustlibDir); // drop the executable name
  llvm::sys::path::remove_filename(rustlibDir); // drop "bin"
  llvm::sys::path::append(rustlibDir, "lib", "rustlib");

  std::error_code ec;
  llvm::sys::fs::directory_iterator it(rustlibDir, ec);
  llvm::sys::fs::directory_iterator end;
  for (; !ec && it != end; it.increment(ec)) {
    llvm::SmallString<256> candidate(it->path());
    llvm::sys::path::append(candidate, "bin", "gcc-ld", "ld.lld");
    if (llvm::sys::fs::exists(candidate)) {
      return std::string(candidate);
    }
  }
  return {};
}

std::string ElfCpuBackend::findLld() const {
  if (const char *override_path = std::getenv("TEENYC_LLD_PATH")) {
    if (llvm::sys::fs::exists(override_path)) {
      return override_path;
    }
  }
  // Prefer the toolchain's own bundled linker over anything on PATH (e.g. a
  // separately apt-installed `lld` package) -- this is what "just works"
  // out of the box on any machine with only teenyc/rustup installed, no
  // extra system dependency required.
  if (std::string toolchainLld = findToolchainLld(); !toolchainLld.empty()) {
    return toolchainLld;
  }
  if (auto found = llvm::sys::findProgramByName("ld.lld")) {
    return *found;
  }
  return {};
}

static bool fileHasContents(const llvm::Twine &path,
                            llvm::StringRef contents) {
  auto buf = llvm::MemoryBuffer::getFile(path, /*IsText=*/false,
                                         /*RequiresNullTerminator=*/false);
  return buf && (*buf)->getBuffer() == contents;
}

// ld.lld needs an embedded archive as a file. It goes in the per-user cache
// rather than the shared temp dir so another user can't plant an archive that
// would be linked into this user's kernels. The name carries the content hash
// so toolchains embedding different builds don't overwrite each other.
std::string ElfCpuBackend::materializeArchive(llvm::StringRef archive,
                                              llvm::StringRef stem) {
  if (archive.empty()) {
    return {};
  }
  llvm::SmallString<256> dir;
  if (!llvm::sys::path::cache_directory(dir)) {
    return {};
  }
  llvm::sys::path::append(dir, "teenyc");
  if (llvm::sys::fs::create_directories(dir)) {
    return {};
  }

  uint64_t hash = llvm::xxh3_64bits(llvm::arrayRefFromStringRef(archive));
  llvm::SmallString<256> path(dir);
  llvm::sys::path::append(path, stem + "-" + llvm::utohexstr(hash) + ".a");
  if (fileHasContents(path, archive)) {
    return std::string(path);
  }

  // Written under a unique name and renamed into place, so a teenyc running
  // concurrently never links a half-written archive.
  llvm::SmallString<256> model(dir);
  llvm::sys::path::append(model, stem + "-%%%%%%%%.tmp");
  llvm::SmallString<256> tmp;
  int fd = -1;
  if (llvm::sys::fs::createUniqueFile(model, fd, tmp)) {
    return {};
  }
  bool written = false;
  {
    llvm::raw_fd_ostream os(fd, /*shouldClose=*/true);
    os << archive;
    os.close();
    written = !os.has_error();
    os.clear_error();
  }
  if (!written || llvm::sys::fs::rename(tmp, path)) {
    llvm::sys::fs::remove(tmp);
    return {};
  }
  return std::string(path);
}

} // namespace triton
} // namespace mlir
