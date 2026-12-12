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

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Builders.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Target/LLVMIR/Dialect/NVVM/NVVMToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Export.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Bitcode/BitcodeReader.h"
#include "llvm/IR/DataLayout.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/LegacyPassManager.h"
#include "llvm/IR/Module.h"
#include "llvm/IRReader/IRReader.h"
#include "llvm/Linker/Linker.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Target/TargetMachine.h"
#include "llvm/TargetParser/Triple.h"

#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"

#include "nvidia/hopper/include/Transforms/Passes.h"
#include "nvidia/include/Dialect/NVGPU/IR/Dialect.h"
#include "nvidia/include/Dialect/NVWS/IR/Dialect.h"

#include "CudaBackend.h"

#include <algorithm>
#include <cstdlib>
#include <regex>

using namespace mlir;
using namespace triton;
using namespace nvidia_gpu;

namespace {

/// `value` with its elements extended to `element`, or unchanged if they
/// already have that type.
Value widen(OpBuilder &builder, Location loc, Value value, Type element) {
  auto type = cast<RankedTensorType>(value.getType());
  if (type.getElementType() == element)
    return value;
  auto wide = type.clone(element);
  if (isa<IntegerType>(element))
    return arith::ExtSIOp::create(builder, loc, wide, value);
  return arith::ExtFOp::create(builder, loc, wide, value);
}

/// Makes each dot in `module` whose K is too small for the tensor cores an i32
/// or IEEE f32 one, which Triton lowers to multiply-adds.
///
/// One MMAv2 instruction sums over 256 bits of K: 32 elements of i8, 16 of f16
/// or 8 of f32. Triton gives it a shorter K by repeating elements, so each
/// product is added more than once. From 128 bits that compiles to a wrong
/// result; below, Triton fails to verify the dot or crashes lowering it. Its
/// Python frontend rejects these dots (`min_dot_size`), and nothing after that
/// checks again.
///
/// f64 dots are left alone, as there is no wider type to use.
void widenDotsTooSmallForTensorCores(ModuleOp module) {
  SmallVector<DotOp> dots;
  module.walk([&](DotOp dot) {
    auto a = dot.getA().getType();
    Type operand = a.getElementType();
    bool mayUseTensorCores =
        operand.isInteger(8) || operand.isF16() || operand.isBF16() ||
        (operand.isF32() && dot.getInputPrecision() == InputPrecision::TF32);
    if (mayUseTensorCores && dot.getType().getElementTypeBitWidth() <= 32 &&
        a.getShape().back() * a.getElementTypeBitWidth() < 256)
      dots.push_back(dot);
  });

  for (DotOp dot : dots) {
    OpBuilder builder(dot);
    Location loc = dot.getLoc();
    RankedTensorType resultType = dot.getType();
    bool isInteger = resultType.getElementType().isInteger();
    Type wide = isInteger ? Type(builder.getI32Type()) : builder.getF32Type();

    Value a = widen(builder, loc, dot.getA(), wide);
    Value b = widen(builder, loc, dot.getB(), wide);
    Value c = widen(builder, loc, dot.getC(), wide);
    Value result = DotOp::create(builder, loc, c.getType(), a, b, c,
                                 InputPrecision::IEEE,
                                 dot.getMaxNumImpreciseAcc());
    if (result.getType() != resultType) {
      if (isInteger)
        result = arith::TruncIOp::create(builder, loc, resultType, result);
      else
        result = arith::TruncFOp::create(builder, loc, resultType, result);
    }
    dot.replaceAllUsesWith(result);
    dot.erase();
  }
}

} // namespace

CudaBackend::CudaBackend(std::string target, CudaCompileOptions options)
    : Backend(target), m_options(options) {
  m_capability = static_cast<Capability>(options.capability);

  llvm::outs() << "CudaBackend: capability = " << m_capability << "\n";
  if (options.ptx_version.has_value) {
    llvm::outs() << "CudaBackend: ptx_version = " << options.ptx_version.value
                 << "\n";
  } else {
    llvm::outs() << "CudaBackend: ptx_version = not set\n";
  }
  llvm::outs() << "CudaBackend: ptx_version = " << options.ptx_version.value
               << "\n";
}

CudaBackend::~CudaBackend() {
  // nop
}

void CudaBackend::loadDialects(MLIRContext &context) {
  DialectRegistry registry;

  registry.insert<mlir::triton::nvidia_gpu::TritonNvidiaGPUDialect,
                  mlir::triton::nvgpu::NVGPUDialect,
                  mlir::triton::nvws::NVWSDialect>();

  registerNVVMDialectTranslation(registry);

  context.appendDialectRegistry(registry);
}

Capability CudaBackend::getCapability() const { return m_capability; }

LogicalResult CudaBackend::makeLLVMIR(MLIRContext &context, ModuleOp module) {
  llvm::LLVMContext llvmContext;

  // Address Sanitizer is only supported on the AMD backend; not applicable
  // when using the base Backend (no knobs). Subclasses can override and check
  // enable_asan and return failure() for NVIDIA.

  // Translate MLIR module (LLVM dialect) to LLVM IR module
  auto llvmMod =
      mlir::translateModuleToLLVMIR(module.getOperation(), llvmContext);
  if (!llvmMod) {
    llvm::errs() << "Failed to translate MLIR module to LLVM IR\n";
    return LogicalResult::failure();
  }

  // LLVM refuses to run codegen on a module whose data layout differs from
  // the target machine's, and NVPTX's layout changes between LLVM releases, so
  // take it from the target machine makeASM emits PTX with, as upstream
  // Triton's attach_datalayout does.
  auto tm = createTargetMachine();
  if (!tm) {
    return LogicalResult::failure();
  }
  llvmMod->setTargetTriple(tm->getTargetTriple());
  llvmMod->setDataLayout(tm->createDataLayout());

  if (m_options.enable_reflect_ftz) {
    llvmMod->addModuleFlag(llvm::Module::Override, "nvvm-reflect-ftz", 1u);
  }

  // Collect user-specified extern libs.
  std::vector<std::string> libPaths;
  for (size_t i = 0; i < m_options.extern_libs_len; ++i) {
    libPaths.push_back(m_options.extern_lib_values[i]);
  }

  // Auto-link libdevice when the module references any __nv_* device functions.
  // MLIR lowers math.sqrt / math.rsqrt etc. to __nv_sqrtf / __nv_rsqrtf
  // declarations; the PTX JIT cannot resolve these without libdevice linked at
  // LLVM IR level.
  auto needsLibdevice = [&]() -> bool {
    for (const auto &F : llvmMod->functions()) {
      if (F.isDeclaration() && F.getName().starts_with("__nv_")) {
        return true;
      }
    }
    return false;
  };

  if (needsLibdevice()) {
    // Prefer the env-var override, then the standard CUDA toolkit path.
    const char *env_path = std::getenv("CUDA_LIBDEVICE_PATH");
    static const char *candidates[] = {
        env_path,
        "/usr/local/cuda/nvvm/libdevice/libdevice.10.bc",
    };
    bool found = false;
    for (const char *path : candidates) {
      if (path && llvm::sys::fs::exists(path)) {
        libPaths.push_back(path);
        found = true;
        break;
      }
    }
    if (!found) {
      llvm::errs() << "Warning: module references __nv_* device functions but "
                      "libdevice.10.bc was not found; PTX JIT will likely fail. "
                      "Set CUDA_LIBDEVICE_PATH to override.\n";
    }
  }

  if (!libPaths.empty()) {
    auto result = linkExternLibs(llvmContext, *llvmMod, libPaths);
    if (failed(result)) {
      return result;
    }
  }

  // Do NOT run host O3 here: the pipeline has no TargetMachine for NVPTX, so
  // passes like the CGSCC devirt repeater mis-analyze GPU IR (and can loop on
  // infinite-loop / recursive functions that appear in Rust no_core stubs).
  // Optimization is done at the correct level by llvmTranslateToAsm via the
  // NVPTX TargetMachine's own CodeGen pipeline.

  // Serialize LLVM module to string and store in m_llvmir
  llvm::raw_string_ostream os(m_llvmir);
  llvmMod->print(os, nullptr);

  return LogicalResult::success();
}

LogicalResult CudaBackend::makeASM(MLIRContext &context, ModuleOp module) {
  int ptx_version = ptxVersion();
  auto tm = createTargetMachine();
  if (!tm) {
    return LogicalResult::failure();
  }
  std::vector<std::string> flags = {"nvptx-mad-wide-opt"};

  // 2. Translate LLVM module to assembly (PTX)
  std::string ret = llvmTranslateToAsm(m_llvmir, *tm, flags,
                                       m_options.enable_fp_fusion, false);
  if (ret.empty()) {
    llvm::errs() << "Failed to translate LLVM IR to PTX\n";
    llvm::errs() << "LLVM IR: " << m_llvmir << "\n";
    llvm::errs() << "Triple: " << tm->getTargetTriple().str() << "\n";
    return LogicalResult::failure();
  }
  // 3. Find kernel name
  std::regex kernel_re(R"(\.visible \.entry ([a-zA-Z_][a-zA-Z0-9_]*))");
  std::smatch match;
  std::string kernel_name;
  if (std::regex_search(ret, match, kernel_re)) {
    kernel_name = match[1].str();
  } else {
    llvm::errs() << "Could not find kernel name in PTX output\n";
    return LogicalResult::failure();
  }
  m_metadata.name = kernel_name;

  // 4. Post-process version and target
  char ptx_major_minor[8];
  snprintf(ptx_major_minor, sizeof(ptx_major_minor), "%d.%d", ptx_version / 10,
           ptx_version % 10);
  ret = std::regex_replace(ret, std::regex(R"(\.version \d+\.\d+)"),
                           ".version " + std::string(ptx_major_minor));
  ret = std::regex_replace(ret, std::regex(R"(\.target sm_\d+)"),
                           ".target sm_" + std::to_string(m_capability));

  // 5. Remove debug flag if desired
  // No 'knobs' defined; always remove for now or leave as TODO.
  ret = std::regex_replace(ret, std::regex(R"(,\s*debug|debug,\s*)"), "");

  // 6. Append kernel metadata as PTX line comments. PTX comments are ignored
  //    by ptxas and the CUDA driver, so this is safe. The Rust side parses
  //    these lines to recover launch parameters without a separate FFI channel.
  ret += "\n// --- triton-metadata ---\n";
  ret += "// meta:name="                  + m_metadata.name + "\n";
  ret += "// meta:num_warps="             + std::to_string(m_metadata.num_warps) + "\n";
  ret += "// meta:num_ctas="              + std::to_string(m_metadata.num_ctas) + "\n";
  ret += "// meta:shared="               + std::to_string(m_metadata.shared) + "\n";
  ret += "// meta:tmem_size="             + std::to_string(m_metadata.tmem_size) + "\n";
  ret += "// meta:global_scratch_size="   + std::to_string(m_metadata.global_scratch_size) + "\n";
  ret += "// meta:global_scratch_align="  + std::to_string(m_metadata.global_scratch_align) + "\n";
  ret += "// meta:profile_scratch_size="  + std::to_string(m_metadata.profile_scratch_size) + "\n";
  ret += "// meta:profile_scratch_align=" + std::to_string(m_metadata.profile_scratch_align) + "\n";

  // 7. Save PTX (exposed via getASM())
  m_asm = std::move(ret);
  return LogicalResult::success();
}

std::optional<Error> CudaBackend::addCudaPass(PassManager &pm, CudaPass pass) {
  auto pass_fn = m_nvidia_pass_fns.find(pass);
  if (pass_fn == m_nvidia_pass_fns.end()) {
    m_last_error = std::make_optional(Error::InvalidPass);
    m_last_error_string = "Invalid nvidia pass";
    return m_last_error;
  }

  pm.addPass(pass_fn->second());
  return std::nullopt;
}

std::optional<Error> CudaBackend::addCudaPass(PassManager &pm, CudaPass pass,
                                              int arg0) {
  if (pass != CudaPass::ttnvgpuir_proxy_fence_insertion) {
    m_last_error = std::make_optional(Error::InvalidPass);
    m_last_error_string = "Invalid nvidia pass";
    return m_last_error;
  }

  pm.addPass(CudaBackend::createTritonGPUProxyFenceInsertionWrapper(arg0));
  return std::nullopt;
}

std::optional<Error> CudaBackend::addCudaPass(PassManager &pm, CudaPass pass,
                                              int arg0, int arg1) {
  switch (pass) {
  case CudaPass::ttnvgpuir_to_llvmir:
    pm.addPass(createConvertTritonGPUToLLVMPass(arg0, arg1));
    return std::nullopt;
  case CudaPass::allocate_shared_memory_nv:
    pm.addPass(mlir::triton::createAllocateSharedMemoryNvPass(arg0, arg1));
    return std::nullopt;
  case CudaPass::ttnvgpuir_membar:
    pm.addPass(mlir::triton::createTritonNvidiaGPUMembar({arg0, arg1}));
    return std::nullopt;
  case CudaPass::ttnvgpuir_initialize_ws_cluster_barriers:
    pm.addPass(mlir::triton::createInitializeWSClusterBarriers({arg0, arg1}));
    return std::nullopt;
  default:
    m_last_error = std::make_optional(Error::InvalidPass);
    m_last_error_string = "Invalid nvidia pass";
    return m_last_error;
  }
}

std::optional<Error> CudaBackend::addCudaPass(PassManager &pm, CudaPass pass,
                                              int arg0, bool arg1) {
  if (pass != CudaPass::hopper_warpspec) {
    m_last_error = std::make_optional(Error::InvalidPass);
    m_last_error_string = "Invalid nvidia pass";
    return m_last_error;
  }

  pm.addPass(createNVGPUWarpSpecialization({arg0, arg1}));
  return std::nullopt;
}

LogicalResult CudaBackend::makeTTIR(MLIRContext &context, ModuleOp module) {
  auto structured = structureControlFlow(context, module);
  CHECK_RESULT(structured, "Failed to structure control flow.");

  PassManager pm(&context);
  auto capability = getCapability();
  auto op = module.getOperation();

  if (m_options.debug) {
    pm.enableIRPrinting();
  }

  addPass(pm, MlirPass::inliner);
  if (capability < 90) {
    addPass(pm, MlirPass::ttir_rewrite_tensor_descriptor_to_pointer);
  }
  addPass(pm, MlirPass::canonicalizer);
  addPass(pm, MlirPass::ttir_combine);
  addPass(pm, MlirPass::ttir_reorder_broadcast);
  addPass(pm, MlirPass::cse);
  addPass(pm, MlirPass::symbol_dce);
  addPass(pm, MlirPass::ttir_loop_unroll);

  return pm.run(op);
}

LogicalResult CudaBackend::makeTTGIR(MLIRContext &context, ModuleOp module) {
  auto capability = getCapability();
  auto capability_major = static_cast<int>(capability) / 10;
  auto op = module.getOperation();
  auto emuTF32 = (capability_major >= 8);

  if (m_options.maxnreg.has_value) {
    auto maxnreg = m_options.maxnreg.value;
    OpBuilder builder(&context);
    op->setAttr("ttg.maxnreg", builder.getI32IntegerAttr(maxnreg));
  }

  // Before sm_80, Triton doesn't use the tensor cores at all.
  if (capability_major >= 8)
    widenDotsTooSmallForTensorCores(module);

  std::string capability_str =
      std::string("cuda:").append(std::to_string(static_cast<int>(capability)));

  // Run ttir_convert_to_ttgpuir as a separate pass to get early crash detection.
  {
    PassManager pm0(&context);
    if (m_options.debug) {
      pm0.enableIRPrinting();
    }
    addPass(pm0, MlirPass::ttir_convert_to_ttgpuir, capability_str,
            m_options.num_warps, 32, m_options.num_ctas);
    auto r = pm0.run(op);
    if (failed(r)) return r;
  }

  PassManager pm(&context);
  if (m_options.debug) {
    pm.enableIRPrinting();
  }

  // optimize TTGIR
  addPass(pm, MlirPass::ttgpuir_coalesce);
  addPass(pm, MlirPass::ttgpuir_f32_dot_tc, emuTF32);

  addCudaPass(pm, CudaPass::ttnvgpuir_assign_cga_layouts);
  addPass(pm, MlirPass::ttgpuir_remove_layout_conversions);
  addCudaPass(pm, CudaPass::ttnvgpuir_optimize_cta_locality);
  addPass(pm, MlirPass::ttgpuir_remove_layout_conversions);
  addPass(pm, MlirPass::ttgpuir_optimize_thread_locality);
  addPass(pm, MlirPass::ttgpuir_accelerate_matmul);
  addCudaPass(pm, CudaPass::ttnvgpuir_check_matmul_two_cta);
  addPass(pm, MlirPass::ttgpuir_remove_layout_conversions);
  addPass(pm, MlirPass::ttgpuir_optimize_dot_operands, capability_major >= 8);

  addCudaPass(pm, CudaPass::ttnvgpuir_optimize_descriptor_encoding);
  addPass(pm, MlirPass::ttir_loop_aware_cse);

  if (capability_major == 8 || capability_major == 9) {
    addPass(pm, MlirPass::ttgpuir_fuse_nested_loops);
    addPass(pm, MlirPass::canonicalizer);
    addPass(pm, MlirPass::ttir_triton_licm);
    addPass(pm, MlirPass::canonicalizer);
    addPass(pm, MlirPass::ttgpuir_combine_tensor_select_and_if);
    addCudaPass(pm, CudaPass::hopper_warpspec, m_options.num_stages,
                m_options.dump_enabled);
    addPass(pm, MlirPass::ttgpuir_assign_latencies, m_options.num_stages);
    addPass(pm, MlirPass::ttgpuir_schedule_loops);
    addPass(pm, MlirPass::ttgpuir_pipeline, m_options.num_stages,
            m_options.dump_enabled);
  } else if (capability_major >= 10) {
    addPass(pm, MlirPass::ttgpuir_fuse_nested_loops);
    addPass(pm, MlirPass::canonicalizer);
    addPass(pm, MlirPass::ttir_triton_licm);
    addPass(pm, MlirPass::ttgpuir_optimize_accumulator_init);
    addPass(pm, MlirPass::ttgpuir_hoist_tmem_alloc, false);

    addCudaPass(pm, CudaPass::ttnvgpuir_promote_lhs_to_tmem);
    addPass(pm, MlirPass::ttgpuir_assign_latencies, m_options.num_stages);
    addPass(pm, MlirPass::ttgpuir_schedule_loops);

    addPass(pm, MlirPass::ttgpuir_warp_specialize, m_options.num_stages);
    addPass(pm, MlirPass::ttgpuir_pipeline, m_options.num_stages,
            m_options.dump_enabled);
    addPass(pm, MlirPass::ttgpuir_optimize_partition_warps);
    addPass(pm, MlirPass::ttgpuir_combine_tensor_select_and_if);
    // hoist again and allow hoisting out of if statements
    addPass(pm, MlirPass::ttgpuir_hoist_tmem_alloc, true);
    addCudaPass(pm, CudaPass::ttnvgpuir_remove_tmem_tokens);
  } else {
    addPass(pm, MlirPass::ttir_triton_licm);
  }

  addPass(pm, MlirPass::canonicalizer);
  addPass(pm, MlirPass::ttir_loop_aware_cse);
  addPass(pm, MlirPass::ttgpuir_prefetch);
  addPass(pm, MlirPass::ttgpuir_optimize_dot_operands, capability_major >= 8);

  addPass(pm, MlirPass::ttgpuir_coalesce_async_copy);
  addCudaPass(pm, CudaPass::ttnvgpuir_optimize_tmem_layouts);
  if (capability_major >= 9) {
    addCudaPass(pm, CudaPass::ttnvgpuir_tma_lowering);
  }
  addPass(pm, MlirPass::ttgpuir_remove_layout_conversions);
  addCudaPass(pm, CudaPass::ttnvgpuir_interleave_tmem);

  addPass(pm, MlirPass::ttgpuir_reduce_data_duplication);
  addPass(pm, MlirPass::ttgpuir_reorder_instructions);
  addPass(pm, MlirPass::ttir_loop_aware_cse);
  addPass(pm, MlirPass::symbol_dce);

  addCudaPass(pm, CudaPass::ttnvgpuir_fence_insertion, capability);
  addCudaPass(pm, CudaPass::ttnvgpuir_lower_mma);

  addPass(pm, MlirPass::sccp);
  addPass(pm, MlirPass::cse);
  addPass(pm, MlirPass::canonicalizer);

  return pm.run(op);
}

LogicalResult CudaBackend::gluonToTTGIR(MLIRContext &context, ModuleOp module) {
  PassManager pm(&context);
  auto capability = getCapability();
  auto capability_major = static_cast<int>(capability) / 10;
  auto op = module.getOperation();

  addPass(pm, MlirPass::gluon_inliner);
  addPass(pm, MlirPass::gluon_infer_coalesced_encodings);
  addPass(pm, MlirPass::gluon_resolve_auto_encodings);
  addCudaPass(pm, CudaPass::ttnvgpuir_tma_lowering);
  addPass(pm, MlirPass::gluon_canonicalizer);
  addPass(pm, MlirPass::sccp);
  addPass(pm, MlirPass::ttir_loop_aware_cse);
  addPass(pm, MlirPass::gluon_canonicalizer);
  addPass(pm, MlirPass::ttgpuir_combine_tensor_select_and_if);

  return pm.run(op);
}

LogicalResult CudaBackend::makeLLIR(MLIRContext &context, ModuleOp module) {
  PassManager pm(&context);
  auto capability = getCapability();
  auto capability_major = static_cast<int>(capability) / 10;
  auto ptx_version =
      m_options.ptx_version.has_value ? m_options.ptx_version.value : 90;
  auto op = module.getOperation();

  if (m_options.debug) {
    pm.enableIRPrinting();
  }

  addPass(pm, MlirPass::ttgpuir_combine_tensor_select_and_if);
  addPass(pm, MlirPass::ttgpuir_allocate_warp_groups);
  addPass(pm, MlirPass::scf_to_cf);
  addPass(pm, MlirPass::gluon_inliner);
  addCudaPass(pm, CudaPass::allocate_shared_memory_nv, capability,
              ptx_version);
  addCudaPass(pm, CudaPass::ttnvgpuir_allocate_tensor_memory);

  if (m_options.instrumentation) {
    // AXM TODO: Implement instrumentation
    // CUDABackend.instrumentation.patch("ttgpuir_to_llvmir", pm, mod.context)
  }

  // Since Triton 3.9 shared-memory barriers come from a separate membar pass
  // rather than from ttgpuir_to_llvmir; without it reductions that reuse a
  // scratch buffer race. The order matches upstream's make_llir.
  addCudaPass(pm, CudaPass::ttnvgpuir_proxy_fence_insertion, capability);
  addCudaPass(pm, CudaPass::ttnvgpuir_tmem_barrier_insertion);
  addCudaPass(pm, CudaPass::ttnvgpuir_membar, capability, ptx_version);
  addCudaPass(pm, CudaPass::ttnvgpuir_tmem_wait_insertion);
  if (m_options.enable_experimental_consan) {
    addPass(pm, MlirPass::ttgpuir_concurrency_sanitizer);
  }
  addCudaPass(pm, CudaPass::ttnvgpuir_cluster_barrier_mbar_allocator);
  addPass(pm, MlirPass::ttgpuir_allocate_global_scratch_memory);

  addCudaPass(pm, CudaPass::ttnvgpuir_to_llvmir, capability, ptx_version);
  addCudaPass(pm, CudaPass::ttnvgpuir_initialize_ws_cluster_barriers,
              capability, ptx_version);
  addPass(pm, MlirPass::canonicalizer);
  addPass(pm, MlirPass::cse);
  addCudaPass(pm, CudaPass::ttnvgpuir_nvgpu_to_llvm);
  addCudaPass(pm, CudaPass::ttnvgpuir_warp_specialize_to_llvm);
  addPass(pm, MlirPass::canonicalizer);
  addPass(pm, MlirPass::cse);
  addPass(pm, MlirPass::symbol_dce);
  addPass(pm, MlirPass::nvvm_to_llvm);
  if (!m_options.disable_line_info && !m_options.dump_ir_extract_di_local_variables) {
    addPass(pm, MlirPass::llvmir_di_scope);
  }

  if (m_options.instrumentation) {
    // AXM TODO: Implement instrumentation
    // CUDABackend.instrumentation.patch("llvmir_to_llvm", pm, mod.context)
  }

  auto result = pm.run(op);

  if (succeeded(result) && m_options.dump_ir_extract_di_local_variables) {
    if (!m_options.disable_line_info) {
      PassManager diScopePm(&context);
      if (m_options.debug) {
        diScopePm.enableIRPrinting();
      }
      addPass(diScopePm, MlirPass::llvmir_di_scope);
      result = diScopePm.run(op);
    }

    if (succeeded(result)) {
      // Insert dbg intrinsics with several DI attributes (source var name,
      // type info). This pass and llvmir_di_scope must run in separate
      // PassManagers -- combining them into the main pipeline triggers a
      // segfault without any error message, possibly an MLIR/pybind11 bug.
      PassManager diLocalVarPm(&context);
      if (m_options.debug) {
        diLocalVarPm.enableIRPrinting();
      }
      addPass(diLocalVarPm, MlirPass::llvmir_di_local_variable);
      result = diLocalVarPm.run(op);
    }
  }

  if (succeeded(result)) {
    // Read resource metadata written by the allocation passes as MLIR module
    // attributes. These are later appended to the PTX as comments so Rust can
    // recover them without a separate FFI channel.
    auto getInt = [&](llvm::StringRef key, int32_t def = 0) -> int32_t {
      auto attr = op->getAttrOfType<mlir::IntegerAttr>(key);
      return attr ? static_cast<int32_t>(attr.getInt()) : def;
    };

    // Warp-specialization may have mutated the warp count, so prefer the
    // post-pipeline attribute over the original options value.
    auto totalWarps = op->getAttrOfType<mlir::IntegerAttr>("ttg.total-num-warps");
    m_metadata.num_warps   = totalWarps ? static_cast<int32_t>(totalWarps.getInt())
                                        : m_options.num_warps;
    m_metadata.num_ctas              = m_options.num_ctas;
    m_metadata.shared                = getInt("ttg.shared");
    m_metadata.tmem_size             = getInt("ttg.tensor_memory_size");
    m_metadata.global_scratch_size   = getInt("ttg.global_scratch_memory_size");
    m_metadata.global_scratch_align  = getInt("ttg.global_scratch_memory_alignment", 1);
    m_metadata.profile_scratch_size  = getInt("ttg.profile_scratch_memory_size");
    m_metadata.profile_scratch_align = getInt("ttg.profile_scratch_memory_alignment", 1);
  }
  return result;
}

std::unique_ptr<mlir::Pass>
CudaBackend::createTritonGPUProxyFenceInsertionWrapper(int32_t capability) {
  ttng::TritonGPUProxyFenceInsertionOptions options;
  options.computeCapability = capability;
  return ttng::createTritonGPUProxyFenceInsertion(options);
}

LogicalResult CudaBackend::makeBIN(MLIRContext &context, ModuleOp module) {
  return LogicalResult::success();
}

LogicalResult
CudaBackend::linkExternLibs(llvm::LLVMContext &llvmContext,
                            llvm::Module &module,
                            const std::vector<std::string> &libPaths) {
  llvm::Linker linker(module);
  for (const auto &libPath : libPaths) {
    auto buf = llvm::MemoryBuffer::getFile(libPath);
    if (!buf) {
      llvm::errs() << "Failed to get memory buffer: " << libPath << "\n";
      return LogicalResult::failure();
    }

    // Use parseBitcodeFile (not getLazyBitcodeModule) so that all function
    // bodies from libdevice are fully materialized before linking. The lazy
    // variant leaves functions as declarations, so the linker cannot inline
    // them and __nv_rsqrtf / __nv_sqrtf etc. remain as .extern in PTX.
    // LinkOnlyNeeded ensures we only pull in symbols actually referenced by
    // our module, keeping PTX size reasonable.
    auto src = llvm::parseBitcodeFile((*buf)->getMemBufferRef(), llvmContext);
    if (!src) {
      llvm::errs() << "Failed to parse bitcode file: " << libPath << "\n";
      return LogicalResult::failure();
    }

    if (linker.linkInModule(std::move(*src),
                            llvm::Linker::Flags::LinkOnlyNeeded)) {
      llvm::errs() << "Failed to link extern library: " << libPath << "\n";
      return LogicalResult::failure();
    }
  }

  return LogicalResult::success();
}

int CudaBackend::ptxVersion() const {
  return m_options.ptx_version.has_value ? m_options.ptx_version.value : 90;
}

int CudaBackend::llvmCapability() const {
  // LLVM's NVPTX backend has no sm_107 (Jetson Thor): it ignores the unknown
  // processor and compiles for a generic subtarget. Upstream Triton compiles
  // 107 as sm_100; makeASM still stamps the real capability on `.target`.
  return m_capability == 107 ? 100 : static_cast<int>(m_capability);
}

std::string CudaBackend::llvmCpu() const {
  const int capability = llvmCapability();
  std::string cpu = "sm_" + std::to_string(capability);
  if (capability >= 90) {
    cpu += "a";
  }
  return cpu;
}

std::string CudaBackend::llvmFeatures() const {
  // As upstream Triton's get_features, which still caps the version at PTX 9.0
  // for LLVM 23 even though its NVPTX backend defines features up to ptx93.
  return "+ptx" + std::to_string(std::min(90, ptxVersion()));
}

std::unique_ptr<llvm::TargetMachine> CudaBackend::createTargetMachine() const {
  initializeLLVMTargets();

  llvm::Triple triple(llvm::Triple::normalize("nvptx64-nvidia-cuda"));
  std::string targetError;
  const llvm::Target *target =
      llvm::TargetRegistry::lookupTarget(triple, targetError);
  if (!target) {
    llvm::errs() << "CudaBackend: " << targetError << "\n";
    return nullptr;
  }

  const std::string cpu = llvmCpu();
  llvm::TargetOptions opts;
  std::unique_ptr<llvm::TargetMachine> tm(target->createTargetMachine(
      triple, cpu, llvmFeatures(), opts, llvm::Reloc::Static, std::nullopt,
      llvm::CodeGenOptLevel::Default));
  if (!tm) {
    llvm::errs() << "CudaBackend: failed to create target machine for "
                 << triple.getTriple() << " (cpu=" << cpu << ")\n";
  }
  return tm;
}

/// Translates LLVM IR to NVPTX assembly (PTX) with `tm`. Returns the PTX
/// string or empty on error.
std::string CudaBackend::llvmTranslateToAsm(
    const std::string &llvmIr, llvm::TargetMachine &tm,
    const std::vector<std::string> & /*flags*/, bool /*enableFpFusion*/,
    bool /*verbose*/) {
  llvm::LLVMContext ctx;
  auto buf = llvm::MemoryBuffer::getMemBuffer(llvmIr, "<llvm-ir>");
  llvm::SMDiagnostic err;
  std::unique_ptr<llvm::Module> mod =
      llvm::parseIR(buf->getMemBufferRef(), err, ctx);
  if (!mod) {
    err.print("CudaBackend", llvm::errs());
    return {};
  }

  llvm::SmallVector<char, 0> asmBuf;
  {
    llvm::raw_svector_ostream os(asmBuf);
    llvm::legacy::PassManager pm;
    if (tm.addPassesToEmitFile(pm, os, nullptr,
                               llvm::CodeGenFileType::AssemblyFile)) {
      llvm::errs() << "Failed to add passes to emit file\n";
      return {};
    }
    (void)pm.run(*mod);
  }
  // Build return string after stream and pass manager are destroyed so
  // no shared state can cause use-after-free or hang when copying.
  return std::string(asmBuf.data(), asmBuf.size());
}
