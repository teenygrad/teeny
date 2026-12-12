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
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Math/Transforms/Passes.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#include "ApproximateMath.h"

namespace mlir {
namespace triton {

namespace {

/// a * b + c as a multiply and an add.
struct ExpandFma : public OpRewritePattern<math::FmaOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(math::FmaOp op,
                                PatternRewriter &rewriter) const override {
    Value mul = arith::MulFOp::create(rewriter, op.getLoc(), op.getA(), op.getB(),
                                      op.getFastmath());
    rewriter.replaceOpWithNewOp<arith::AddFOp>(op, mul, op.getC(),
                                               op.getFastmath());
    return success();
  }
};

/// Replaces scalar-library math (`math.exp`, `math.tanh`, ...) with MLIR's
/// polynomial approximations, which stay vectorized and need no libm. Only
/// targets that ask for it (CpuBackend::approximateMath) run it.
struct ApproximateMathPass
    : public PassWrapper<ApproximateMathPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ApproximateMathPass)

  StringRef getArgument() const final { return "teeny-approximate-math"; }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<arith::ArithDialect, math::MathDialect,
                    vector::VectorDialect>();
  }

  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    // rsqrt's approximation is AVX2-only.
    populateMathPolynomialApproximationPatterns(
        patterns, [](StringRef name) { return name != "rsqrt"; });
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns))))
      return signalPassFailure();
    // The approximations use math.fma, which targets without a fused
    // multiply-add (core wasm) would scalarize into one libm call per lane.
    RewritePatternSet expand(&getContext());
    expand.add<ExpandFma>(&getContext());
    if (failed(applyPatternsGreedily(getOperation(), std::move(expand))))
      signalPassFailure();
  }
};

} // namespace

std::unique_ptr<Pass> createApproximateMathPass() {
  return std::make_unique<ApproximateMathPass>();
}

} // namespace triton
} // namespace mlir
