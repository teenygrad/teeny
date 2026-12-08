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

#include "llvm/Support/raw_ostream.h"

#include "mlir/IR/MLIRContext.h"

#include "TritonCompiler.h"
#include "backend/CudaBackend.h"
#include "backend/RiscvBackend.h"
#include "backend/WasmBackend.h"
#include "backend/X86Backend.h"

using namespace std;

namespace mlir {
namespace triton {

TritonCompiler::TritonCompiler(MLIRContext *context, std::string target,
                               CompileOptions options)
    : Compiler(context, target, options) {
  switch (options.backend) {
  case TargetBackend_Riscv:
    backend = new RiscvBackend(target, options.data.riscv);
    break;
  case TargetBackend_X86:
    backend = new X86Backend(target, options.data.x86);
    break;
  case TargetBackend_Wasm:
    backend = new WasmBackend(target, options.data.wasm);
    break;
  case TargetBackend_Cuda:
  default:
    backend = new CudaBackend(target, options.data.cuda);
    break;
  }
  backend->loadDialects(*context);
}

TritonCompiler::~TritonCompiler() { delete backend; }

LogicalResult TritonCompiler::compile(ModuleOp mlir_module) {
  auto result = applyTritonPasses(mlir_module);
  if (failed(result)) {
    llvm::errs() << "Failed to apply Triton passes. Aborting translation.\n";
    return result;
  }

  // Generate ASM and BIN from the backend
  auto asmResult = backend->makeASM(*context, mlir_module);
  if (failed(asmResult)) {
    llvm::errs() << "Failed to generate ASM from backend.\n";
    return asmResult;
  }

  auto binResult = backend->makeBIN(*context, mlir_module);
  if (failed(binResult)) {
    llvm::errs() << "Failed to generate BIN from backend.\n";
    return binResult;
  }

  return LogicalResult::success();
}

const char *TritonCompiler::getLLIR() const { return backend->getLLIR(); }
const char *TritonCompiler::getTTIR() const { return backend->getTTIR(); }
const char *TritonCompiler::getTTGIR() const { return backend->getTTGIR(); }
const char *TritonCompiler::getLLVMIR() const { return backend->getLLVMIR(); }
const char *TritonCompiler::getASM() const { return backend->getASM(); }
const uint8_t *TritonCompiler::getBIN() const { return backend->getBIN(); }
size_t TritonCompiler::getBINSize() const { return backend->getBINSize(); }

LogicalResult TritonCompiler::applyTritonPasses(ModuleOp mlir_module) {
  auto result = backend->applyPasses(*context, mlir_module, Language::TRITON);
  if (failed(result)) {
    llvm::errs() << "Failed to apply Triton passes. Aborting translation.\n";
  }

  return result;
}

} // namespace triton
} // namespace mlir
