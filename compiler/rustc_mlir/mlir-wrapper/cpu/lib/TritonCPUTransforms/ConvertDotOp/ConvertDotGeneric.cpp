#include "cpu/include/TritonCPUTransforms/OptCommon.h"

#include "cpu/include/TritonCPUTransforms/Passes.h"

#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#include "cpu/include/Dialect/TritonCPU/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include <cstdlib>
#include <iostream>
#include <optional>
#include <utility>

namespace mlir {
namespace triton {
namespace cpu {
#define GEN_PASS_DEF_CONVERTDOTGENERIC
#include "cpu/include/TritonCPUTransforms/Passes.h.inc"
} // namespace cpu
} // namespace triton
} // namespace mlir

using namespace mlir;
using namespace mlir::triton;
using namespace mlir::triton::cpu;

namespace {

class DotConversionTarget : public ConversionTarget {
public:
  explicit DotConversionTarget(MLIRContext &ctx) : ConversionTarget(ctx) {
    addLegalDialect<vector::VectorDialect>();
    addLegalDialect<arith::ArithDialect>();
    addLegalDialect<scf::SCFDialect>();
    addLegalDialect<memref::MemRefDialect>();
    addLegalDialect<TritonDialect>();
    addLegalDialect<TritonCPUDialect>();
    addIllegalOp<cpu::DotOp>();
  }
};

struct DotOpConversion : public OpConversionPattern<cpu::DotOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(cpu::DotOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    MLIRContext *ctx = op.getContext();
    Location loc = op.getLoc();
    Value a = op.getA();
    Value b = op.getB();
    Value c = op.getC();
    VectorType aType = cast<VectorType>(a.getType());
    VectorType bType = cast<VectorType>(b.getType());
    VectorType cType = cast<VectorType>(c.getType());

    uint32_t rank = aType.getRank();
    if (rank == 2) {
      auto aMap = AffineMap::getMultiDimMapWithTargets(3, {0, 2}, ctx);
      auto bMap = AffineMap::getMultiDimMapWithTargets(3, {2, 1}, ctx);
      auto cMap = AffineMap::getMultiDimMapWithTargets(3, {0, 1}, ctx);
      auto iteratorTypes = rewriter.getArrayAttr(
          {vector::IteratorTypeAttr::get(ctx, vector::IteratorType::parallel),
           vector::IteratorTypeAttr::get(ctx, vector::IteratorType::parallel),
           vector::IteratorTypeAttr::get(ctx,
                                         vector::IteratorType::reduction)});
      rewriter.replaceOpWithNewOp<vector::ContractionOp>(
          op, a, b, c, rewriter.getAffineMapArrayAttr({aMap, bMap, cMap}),
          iteratorTypes);
      return success();
    } else if (rank == 3) {
      auto aMap = AffineMap::getMultiDimMapWithTargets(4, {0, 1, 3}, ctx);
      auto bMap = AffineMap::getMultiDimMapWithTargets(4, {0, 3, 2}, ctx);
      auto cMap = AffineMap::getMultiDimMapWithTargets(4, {0, 1, 2}, ctx);
      auto iteratorTypes = rewriter.getArrayAttr(
          {vector::IteratorTypeAttr::get(ctx, vector::IteratorType::parallel),
           vector::IteratorTypeAttr::get(ctx, vector::IteratorType::parallel),
           vector::IteratorTypeAttr::get(ctx, vector::IteratorType::parallel),
           vector::IteratorTypeAttr::get(ctx,
                                         vector::IteratorType::reduction)});
      rewriter.replaceOpWithNewOp<vector::ContractionOp>(
          op, a, b, c, rewriter.getAffineMapArrayAttr({aMap, bMap, cMap}),
          iteratorTypes);
      return success();
    }

    return failure();
  }

  SmallVector<Value> deinterleave(Location loc, ArrayRef<Value> vals,
                                  ConversionPatternRewriter &rewriter) const {
    SmallVector<Value> res;
    for (auto &val : vals) {
      auto op = vector::DeinterleaveOp::create(rewriter, loc, val);
      res.push_back(op.getResult(0));
      res.push_back(op.getResult(1));
    }
    return res;
  }
};

/// C[M, N] = A[M, K] * B[K, N] + C as loops: A, B and C go to stack buffers
/// (allocated once at function entry), then for each row m and each k,
/// C[m, :] += A[m, k] * B[k, :] on N-wide vectors. The code is one row update
/// regardless of M and K, where vector.contract unrolls to M * K of them.
struct RolledDotConversion : public OpConversionPattern<cpu::DotOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(cpu::DotOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value a = op.getA(), b = op.getB(), c = op.getC();
    auto aType = cast<VectorType>(a.getType());
    auto bType = cast<VectorType>(b.getType());
    auto cType = cast<VectorType>(c.getType());
    Type elem = cType.getElementType();
    if (aType.getRank() != 2 || !isa<FloatType>(elem) ||
        aType.getElementType() != elem || bType.getElementType() != elem)
      return failure();
    auto func = op->getParentOfType<FunctionOpInterface>();
    if (!func || func.isExternal())
      return failure();

    const int64_t M = aType.getDimSize(0), K = aType.getDimSize(1),
                  N = bType.getDimSize(1);
    if (std::getenv("TEENYC_DEBUG_ROLLED_DOTS")) {
      for (Value v : {a, b, c}) {
        llvm::errs() << "rolled dot operand: ";
        if (Operation *def = v.getDefiningOp())
          def->print(llvm::errs());
        else
          llvm::errs() << "block argument";
        llvm::errs() << "\n";
      }
    }
    Value zero = arith::ConstantIndexOp::create(rewriter, loc, 0);
    Value one = arith::ConstantIndexOp::create(rewriter, loc, 1);
    SmallVector<bool> inBounds = {true, true};

    // Operands that are plain in-bounds reads of a rank-2 memref are used
    // where they live; anything else is copied to a stack buffer first.
    auto direct = [&](Value v) -> std::optional<std::pair<Value, SmallVector<Value>>> {
      auto read = v.getDefiningOp<vector::TransferReadOp>();
      if (!read || read.getMask() || !read.getPermutationMap().isMinorIdentity())
        return std::nullopt;
      auto src = dyn_cast<MemRefType>(read.getBase().getType());
      if (!src || src.getRank() != 2 || src.getElementType() != elem)
        return std::nullopt;
      for (bool ib : read.getInBoundsValues())
        if (!ib)
          return std::nullopt;
      return std::make_pair(read.getBase(), SmallVector<Value>(read.getIndices()));
    };
    auto buffer = [&](Value v, int64_t rows, int64_t cols)
        -> std::pair<Value, SmallVector<Value>> {
      if (auto d = direct(v))
        return *d;
      Value buf;
      {
        OpBuilder::InsertionGuard guard(rewriter);
        rewriter.setInsertionPointToStart(&func.getFunctionBody().front());
        buf = memref::AllocaOp::create(rewriter, loc, MemRefType::get({rows, cols}, elem));
      }
      vector::TransferWriteOp::create(rewriter, loc, v, buf, ValueRange{zero, zero}, inBounds);
      return {buf, {zero, zero}};
    };
    auto [aSrc, aIdx] = buffer(a, M, K);
    auto [bSrc, bIdx] = buffer(b, K, N);
    Value cBuf;
    {
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointToStart(&func.getFunctionBody().front());
      cBuf = memref::AllocaOp::create(rewriter, loc, MemRefType::get({M, N}, elem));
    }
    vector::TransferWriteOp::create(rewriter, loc, c, cBuf, ValueRange{zero, zero}, inBounds);

    auto rowType = VectorType::get({N}, elem);
    Value mEnd = arith::ConstantIndexOp::create(rewriter, loc, M);
    Value kEnd = arith::ConstantIndexOp::create(rewriter, loc, K);
    scf::ForOp::create(
        rewriter, loc, zero, mEnd, one, ValueRange{},
        [&](OpBuilder &bm, Location l, Value m, ValueRange) {
          Value acc0 = vector::LoadOp::create(bm, l, rowType, cBuf, ValueRange{m, zero});
          auto kLoop = scf::ForOp::create(
              bm, l, zero, kEnd, one, ValueRange{acc0},
              [&](OpBuilder &bk, Location l2, Value k, ValueRange iter) {
                Value am = arith::AddIOp::create(bk, l2, aIdx[0], m);
                Value ak = arith::AddIOp::create(bk, l2, aIdx[1], k);
                Value aval = memref::LoadOp::create(bk, l2, aSrc, ValueRange{am, ak});
                Value asplat = vector::BroadcastOp::create(bk, l2, rowType, aval);
                Value bk0 = arith::AddIOp::create(bk, l2, bIdx[0], k);
                Value brow = vector::LoadOp::create(bk, l2, rowType, bSrc, ValueRange{bk0, bIdx[1]});
                Value prod = arith::MulFOp::create(bk, l2, asplat, brow);
                Value sum = arith::AddFOp::create(bk, l2, iter[0], prod);
                scf::YieldOp::create(bk, l2, sum);
              });
          vector::StoreOp::create(bm, l, kLoop.getResult(0), cBuf, ValueRange{m, zero});
          scf::YieldOp::create(bm, l);
        });
    Value pad = arith::ConstantOp::create(rewriter, loc, elem, rewriter.getFloatAttr(elem, 0.0));
    rewriter.replaceOpWithNewOp<vector::TransferReadOp>(
        op, cType, cBuf, ValueRange{zero, zero}, pad, inBounds);
    return success();
  }
};

struct ConvertDotGeneric
    : public triton::cpu::impl::ConvertDotGenericBase<ConvertDotGeneric> {
  using ConvertDotGenericBase::ConvertDotGenericBase;


  void runOnOperation() override {
    MLIRContext *context = &getContext();
    ModuleOp mod = getOperation();

    DotConversionTarget convTarget(*context);
    RewritePatternSet patterns(context);
    if (rolled) {
      // Higher benefit: the rolled lowering wins where it applies; other dots
      // (rank 3, integer) still get vector.contract.
      patterns.add<RolledDotConversion>(context, /*benefit=*/2);
    }
    patterns.add<DotOpConversion>(context);

    if (failed(applyPartialConversion(mod, convTarget, std::move(patterns))))
      return signalPassFailure();
  }
};

} // namespace

namespace mlir {
namespace triton {
namespace cpu {

std::unique_ptr<OperationPass<ModuleOp>> createConvertDotGeneric() {
  return std::make_unique<ConvertDotGeneric>();
}

std::unique_ptr<OperationPass<ModuleOp>> createConvertDotGeneric(bool rolled) {
  ConvertDotGenericOptions options;
  options.rolled = rolled;
  return std::make_unique<ConvertDotGeneric>(options);
}

} // namespace cpu
} // namespace triton
} // namespace mlir
