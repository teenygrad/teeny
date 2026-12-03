#include "OpTypeConversion.h"
#include "TypeConverter.h"

#include "cpu/include/TritonToTritonCPU/Passes.h"

#include "mlir/Analysis/DataFlowFramework.h"
#include "mlir/Dialect/Index/IR/IndexDialect.h"
#include "mlir/Dialect/Index/IR/IndexOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#include "cpu/include/Dialect/TritonCPU/IR/Dialect.h"
#include "triton/Analysis/Allocation.h"
#include "triton/Analysis/AxisInfo.h"
#include "triton/Analysis/Membar.h"
#include "triton/Dialect/Triton/IR/Dialect.h"

namespace mlir {
namespace triton {
namespace cpu {
#define GEN_PASS_DEF_CONVERTELEMMANIPOPS
#include "cpu/include/TritonToTritonCPU/Passes.h.inc"
} // namespace cpu
} // namespace triton
} // namespace mlir

using namespace mlir;
using namespace mlir::triton;
using namespace mlir::triton::cpu;

namespace {

class ElemManipOpConversionTarget : public ConversionTarget {
public:
  explicit ElemManipOpConversionTarget(MLIRContext &ctx,
                                       TypeConverter &converter)
      : ConversionTarget(ctx) {
    addLegalDialect<vector::VectorDialect>();
    addLegalDialect<arith::ArithDialect>();
    addLegalDialect<math::MathDialect>();
    addLegalDialect<TritonDialect>();
    addLegalDialect<TritonCPUDialect>();
    // The RVV gather lowering calls an LLVM intrinsic directly, and the
    // portable one goes through a stack buffer.
    addLegalDialect<LLVM::LLVMDialect>();
    addLegalDialect<memref::MemRefDialect>();
    addLegalOp<mlir::UnrealizedConversionCastOp>();

    addIllegalOp<triton::BroadcastOp>();
    addIllegalOp<triton::GatherOp>();
    addIllegalOp<triton::ExpandDimsOp>();
    addIllegalOp<triton::ReshapeOp>();
    addIllegalOp<triton::TransOp>();
    addIllegalOp<triton::JoinOp>();
    addIllegalOp<triton::CatOp>();
    addIllegalOp<triton::SplitOp>();
  }
};

struct ReshapeOpConversion : public OpConversionPattern<triton::ReshapeOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(triton::ReshapeOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    assert(isa<RankedTensorType>(op.getType()));
    auto loc = op.getLoc();
    auto src = rewriter.getRemappedValue(op.getSrc());
    auto srcShape = dyn_cast<VectorType>(src.getType()).getShape();
    auto resTy =
        dyn_cast<VectorType>(getTypeConverter()->convertType(op.getType()));
    auto dstShape = resTy.getShape();
    auto elemTy = resTy.getElementType();

    // There are restrictions on how shape can be modified by ShapeCastOp
    // when rank is changed. For now, we simply detect it and handle through
    // a cast to 1D vector. Better solution may be required later.
    if (canCastShape(srcShape, dstShape)) {
      rewriter.replaceOpWithNewOp<vector::ShapeCastOp>(
          op, VectorType::get(dstShape, elemTy), src);
    } else {
      SmallVector<int64_t> tmpShape({resTy.getNumElements()});
      auto tmp = vector::ShapeCastOp::create(
          rewriter, loc, VectorType::get(tmpShape, elemTy), src);
      rewriter.replaceOpWithNewOp<vector::ShapeCastOp>(
          op, VectorType::get(dstShape, elemTy), tmp);
    }
    return success();
  }

private:
  bool canCastShape(ArrayRef<int64_t> src, ArrayRef<int64_t> dst) const {
    if (src.size() == dst.size())
      return true;
    if (src.size() > dst.size())
      return canCastShape(dst, src);

    size_t srcIdx = 0;
    size_t dstIdx = 0;
    while (srcIdx < src.size() && dstIdx < dst.size()) {
      if (src[srcIdx] == 1) {
        ++srcIdx;
      } else {
        // Source dim size should be a product of continuous dest dim sizes.
        int64_t srcSize = src[srcIdx++];
        int64_t dstSize = dst[dstIdx++];
        while (dstSize < srcSize && dstIdx < dst.size())
          dstSize *= dst[dstIdx++];
        if (dstSize != srcSize)
          return false;
      }
    }

    // Skip trailing 1s.
    while (srcIdx < src.size() && src[srcIdx] == 1)
      ++srcIdx;
    while (dstIdx < dst.size() && dst[dstIdx] == 1)
      ++dstIdx;

    return srcIdx == src.size() && dstIdx == dst.size();
  }
};

struct TransOpConversion : public OpConversionPattern<triton::TransOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(triton::TransOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto val = rewriter.getRemappedValue(op.getSrc());
    auto order = op.getOrder();
    SmallVector<int64_t> permutation(order.begin(), order.end());
    rewriter.replaceOpWithNewOp<vector::TransposeOp>(op, val, permutation);
    return success();
  }
};

struct JoinOpConversion : public OpConversionPattern<triton::JoinOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(triton::JoinOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto lhs = rewriter.getRemappedValue(op.getLhs());
    auto rhs = rewriter.getRemappedValue(op.getRhs());
    auto interleave = vector::InterleaveOp::create(rewriter, loc, lhs, rhs);
    // JoinOp creates a new dimension, but InterleaveOp doubles the final one.
    // Use ShapeCastOp to get the required shape.
    auto resTy = getTypeConverter()->convertType(op.getType());
    rewriter.replaceOpWithNewOp<vector::ShapeCastOp>(op, resTy, interleave);
    return success();
  }
};

struct CatOpConversion : public OpConversionPattern<triton::CatOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(triton::CatOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto lhs = rewriter.getRemappedValue(op.getLhs());
    auto rhs = rewriter.getRemappedValue(op.getRhs());
    auto lhsTy = dyn_cast<VectorType>(lhs.getType());
    auto rhsTy = dyn_cast<VectorType>(rhs.getType());
    SmallVector<int64_t> indices(lhsTy.getShape()[0] + rhsTy.getShape()[0]);
    std::iota(indices.begin(), indices.end(), 0);
    rewriter.replaceOpWithNewOp<vector::ShuffleOp>(op, lhs, rhs, indices);
    return success();
  }
};

struct SplitOpConversion : public OpConversionPattern<triton::SplitOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(triton::SplitOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto src = rewriter.getRemappedValue(op.getSrc());
    auto srcTy = cast<VectorType>(src.getType());
    auto resTy = getTypeConverter()->convertType(op.getType(0));
    assert(srcTy.getShape().back() == 2);

    SmallVector<Value> results;
    if (srcTy.getRank() == 1) {
      results.push_back(vector::ExtractOp::create(rewriter, loc, src, 0));
      results.push_back(vector::ExtractOp::create(rewriter, loc, src, 1));
      rewriter.replaceOp(op, results);
    } else {
      SmallVector<int64_t> tmpShape(srcTy.getShape().drop_back());
      tmpShape.back() *= 2;
      auto tmp = vector::ShapeCastOp::create(
          rewriter, loc, VectorType::get(tmpShape, srcTy.getElementType()),
          src);
      rewriter.replaceOpWithNewOp<vector::DeinterleaveOp>(op, tmp);
    }
    return success();
  }
};

// `tt.gather` along the only axis of a 1-D tensor: out[i] = src[indices[i]].
//
// Kernels use it as a small lookup table indexed per lane -- NVFP4's sixteen
// E2M1 values, for one -- so the result must stay in registers. With RVV that is
// one `vrgather.vv`. Generic MLIR has no dynamic in-register permute, so the RVV
// path calls the intrinsic, which exists only on scalable vectors: both operands
// are placed in the low lanes of a scalable vector large enough to hold them at
// any VLEN, and `vl` limits the instruction to the lanes the result needs.
//
// On x86 with SSSE3/AVX2, a table of at most 16 bytes is `pshufb` (32 lanes per
// `vpshufb ymm`), and one of at most 8 32-bit elements is `vpermd`/`vpermps`.
//
// Elsewhere the table goes through a stack buffer and a `vector.gather`, which is
// correct on every target but is a memory gather: on x86, a lane-by-lane loop of
// address extracts and byte inserts.
struct GatherOpConversion : public OpConversionPattern<triton::GatherOp> {
  GatherOpConversion(const TypeConverter &typeConverter, MLIRContext *context,
                     unsigned rvvMinVlen, unsigned x86ShuffleBits)
      : OpConversionPattern(typeConverter, context), rvvMinVlen(rvvMinVlen),
        x86ShuffleBits(x86ShuffleBits) {}

  LogicalResult
  matchAndRewrite(triton::GatherOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Value src = rewriter.getRemappedValue(op.getSrc());
    Value indices = rewriter.getRemappedValue(op.getIndices());
    auto srcTy = cast<VectorType>(src.getType());
    auto idxTy = cast<VectorType>(indices.getType());
    auto resTy =
        cast<VectorType>(getTypeConverter()->convertType(op.getType()));
    if (srcTy.getRank() != 1 || idxTy.getRank() != 1)
      return rewriter.notifyMatchFailure(
          op, "only 1-D tt.gather is lowered for CPU targets");

    if (rvvMinVlen != 0) {
      if (Value result = lowerToVrgather(op.getLoc(), src, indices, resTy,
                                         rewriter)) {
        rewriter.replaceOp(op, result);
        return success();
      }
    }
    if (x86ShuffleBits != 0) {
      if (Value result =
              lowerToX86Shuffle(op.getLoc(), src, indices, resTy, rewriter)) {
        rewriter.replaceOp(op, result);
        return success();
      }
    }
    rewriter.replaceOp(op, lowerThroughMemory(op.getLoc(), src, indices,
                                              resTy, rewriter));
    return success();
  }

private:
  Value lowerToVrgather(Location loc, Value src, Value indices,
                        VectorType resTy,
                        ConversionPatternRewriter &rewriter) const {
    auto srcTy = cast<VectorType>(src.getType());
    auto idxTy = cast<VectorType>(indices.getType());
    Type elemTy = srcTy.getElementType();
    if (!elemTy.isIntOrFloat())
      return {};
    const unsigned width = elemTy.getIntOrFloatBitWidth();
    if (width < 8 || width > 64)
      return {};

    // <vscale x M x T> holds M * VLEN / 64 elements, and VLEN is at least
    // rvvMinVlen, so M is sized for that VLEN: sizing for VLEN=64 would ask for
    // eight times the registers on a VLEN=512 target and refuse tables that
    // fit. 64/width is LMUL=1; past LMUL=8 there is no register group.
    const int64_t lanes =
        std::max(srcTy.getNumElements(), idxTy.getNumElements());
    const int64_t vscaleMin = std::max<int64_t>(1, rvvMinVlen / 64);
    const int64_t minElems = std::max<int64_t>(
        64 / width, llvm::PowerOf2Ceil(llvm::divideCeil(lanes, vscaleMin)));
    if (minElems * width > 64 * 8)
      return {};

    // vrgather.vv takes indices as wide as the data, so a 16-entry i8 table
    // is indexed by i8. The table is at most 512 elements. An index past its
    // end reads an unspecified lane rather than faulting, as tt.gather leaves
    // out-of-range indices undefined.
    auto intTy = rewriter.getIntegerType(width);
    auto fixedIdxTy = VectorType::get(idxTy.getShape(), intTy);
    const unsigned idxWidth = idxTy.getElementType().getIntOrFloatBitWidth();
    if (idxWidth > width)
      indices = arith::TruncIOp::create(rewriter, loc, fixedIdxTy, indices);
    else if (idxWidth < width)
      indices = arith::ExtUIOp::create(rewriter, loc, fixedIdxTy, indices);

    auto scalableTy = VectorType::get({minElems}, elemTy, {true});
    auto scalableIdxTy = VectorType::get({minElems}, intTy, {true});
    // Poison, not zeros, for every lane nothing reads: the lanes past the
    // fixed vectors and the instruction's passthrough. With a defined value
    // there LLVM must keep the tail undisturbed, which costs a whole register
    // group copy before every vrgather and every index computation.
    Value poison = LLVM::PoisonOp::create(rewriter, loc, scalableTy);
    Value poisonIdx = LLVM::PoisonOp::create(rewriter, loc, scalableIdxTy);
    Value table =
        vector::ScalableInsertOp::create(rewriter, loc, src, poison, 0);
    Value lanesIdx =
        vector::ScalableInsertOp::create(rewriter, loc, indices, poisonIdx, 0);
    Value vl = arith::ConstantIntOp::create(rewriter, loc,
                                            idxTy.getNumElements(), 64);
    auto gathered = LLVM::CallIntrinsicOp::create(
        rewriter, loc, scalableTy,
        rewriter.getStringAttr("llvm.riscv.vrgather.vv"),
        ValueRange{poison, table, lanesIdx, vl});
    return vector::ScalableExtractOp::create(rewriter, loc, resTy,
                                             gathered.getResult(0), 0);
  }

  // Lanes are processed one register at a time: 32 bytes or 8 dwords with AVX2,
  // 16 bytes with SSSE3. The table is padded to one 128-bit lane of bytes
  // (repeated into both halves for vpshufb ymm, which shuffles within each
  // 128-bit half) or to 8 dwords. tt.gather leaves out-of-range indices
  // undefined; here they read some lane (pshufb zeroes on bit 7), never fault.
  Value lowerToX86Shuffle(Location loc, Value src, Value indices,
                          VectorType resTy,
                          ConversionPatternRewriter &rewriter) const {
    auto srcTy = cast<VectorType>(src.getType());
    auto idxTy = cast<VectorType>(indices.getType());
    Type elemTy = srcTy.getElementType();
    if (!elemTy.isIntOrFloat())
      return {};
    const unsigned width = elemTy.getIntOrFloatBitWidth();
    const int64_t tableLen = srcTy.getNumElements();
    const int64_t n = idxTy.getNumElements();

    int64_t chunk = 0, padTo = 0;
    const char *intrinsic = nullptr;
    // pshufb takes <N x i8> only, so 8-bit floats go through memory.
    if (elemTy.isInteger(8) && tableLen <= 16) {
      padTo = 16;
      if (x86ShuffleBits >= 256 && n % 32 == 0) {
        chunk = 32;
        intrinsic = "llvm.x86.avx2.pshuf.b";
      } else if (n % 16 == 0) {
        chunk = 16;
        intrinsic = "llvm.x86.ssse3.pshuf.b.128";
      }
    } else if (width == 32 && tableLen <= 8 && x86ShuffleBits >= 256 &&
               n % 8 == 0) {
      padTo = 8;
      chunk = 8;
      intrinsic =
          elemTy.isF32() ? "llvm.x86.avx2.permps" : "llvm.x86.avx2.permd";
    }
    if (chunk == 0)
      return {};

    // Indices as wide as the shuffle takes them: i8 for pshufb, i32 for vperm.
    auto idxElemTy = rewriter.getIntegerType(width == 8 ? 8 : 32);
    auto fixedIdxTy = VectorType::get({n}, idxElemTy);
    const unsigned idxWidth = idxTy.getElementType().getIntOrFloatBitWidth();
    if (idxWidth > idxElemTy.getWidth())
      indices = arith::TruncIOp::create(rewriter, loc, fixedIdxTy, indices);
    else if (idxWidth < idxElemTy.getWidth())
      indices = arith::ExtUIOp::create(rewriter, loc, fixedIdxTy, indices);

    SmallVector<int64_t> padMask;
    for (int64_t i = 0; i < chunk; ++i)
      padMask.push_back((i % padTo) < tableLen ? (i % padTo) : 0);
    Value table = vector::ShuffleOp::create(rewriter, loc, src, src, padMask);

    auto chunkTy = VectorType::get({chunk}, elemTy);
    SmallVector<Value> parts;
    for (int64_t off = 0; off < n; off += chunk) {
      Value idx = indices;
      if (n != chunk)
        idx = vector::ExtractStridedSliceOp::create(
            rewriter, loc, indices, ArrayRef<int64_t>{off},
            ArrayRef<int64_t>{chunk}, ArrayRef<int64_t>{1});
      auto call = LLVM::CallIntrinsicOp::create(
          rewriter, loc, chunkTy, rewriter.getStringAttr(intrinsic),
          ValueRange{table, idx});
      parts.push_back(call.getResult(0));
    }
    // Concatenate the chunks back into one vector of n lanes.
    while (parts.size() > 1) {
      SmallVector<Value> next;
      for (size_t i = 0; i + 1 < parts.size(); i += 2) {
        int64_t a = cast<VectorType>(parts[i].getType()).getNumElements();
        int64_t b = cast<VectorType>(parts[i + 1].getType()).getNumElements();
        SmallVector<int64_t> mask(a + b);
        std::iota(mask.begin(), mask.end(), 0);
        next.push_back(vector::ShuffleOp::create(rewriter, loc, parts[i],
                                                 parts[i + 1], mask));
      }
      if (parts.size() % 2)
        next.push_back(parts.back());
      parts = std::move(next);
    }
    Value result = parts.front();
    if (result.getType() != resTy)
      result = vector::ShapeCastOp::create(rewriter, loc, resTy, result);
    return result;
  }

  Value lowerThroughMemory(Location loc, Value src, Value indices,
                           VectorType resTy,
                           ConversionPatternRewriter &rewriter) const {
    auto srcTy = cast<VectorType>(src.getType());
    auto bufTy = MemRefType::get(srcTy.getShape(), srcTy.getElementType());
    Value buf = memref::AllocaOp::create(rewriter, loc, bufTy);
    Value c0 = arith::ConstantIndexOp::create(rewriter, loc, 0);
    vector::StoreOp::create(rewriter, loc, src, buf, ValueRange{c0});
    auto maskTy = VectorType::get(resTy.getShape(), rewriter.getI1Type());
    Value mask = arith::ConstantOp::create(
        rewriter, loc, maskTy, DenseElementsAttr::get(maskTy, true));
    Value passThru = arith::ConstantOp::create(rewriter, loc, resTy,
                                               rewriter.getZeroAttr(resTy));
    return vector::GatherOp::create(rewriter, loc, resTy, buf,
                                    ValueRange{c0}, indices, mask, passThru);
  }

  unsigned rvvMinVlen;
  unsigned x86ShuffleBits;
};

struct ConvertElemManipOps
    : public cpu::impl::ConvertElemManipOpsBase<ConvertElemManipOps> {
  using ConvertElemManipOpsBase::ConvertElemManipOpsBase;

  ConvertElemManipOps() : ConvertElemManipOpsBase() {}
  ConvertElemManipOps(unsigned rvvMinVlen) : ConvertElemManipOpsBase() {
    this->rvvMinVlen = rvvMinVlen;
  }
  ConvertElemManipOps(unsigned rvvMinVlen, unsigned x86ShuffleBits)
      : ConvertElemManipOpsBase() {
    this->rvvMinVlen = rvvMinVlen;
    this->x86ShuffleBits = x86ShuffleBits;
  }

  void runOnOperation() override {
    MLIRContext *context = &getContext();
    ModuleOp mod = getOperation();

    TritonToTritonCPUTypeConverter typeConverter;
    ElemManipOpConversionTarget convTarget(*context, typeConverter);
    RewritePatternSet patterns(context);
    patterns.add<OpTypeConversion<triton::BroadcastOp, vector::BroadcastOp>>(
        typeConverter, context);
    patterns.add<OpTypeConversion<triton::ExpandDimsOp, vector::ShapeCastOp>>(
        typeConverter, context);
    patterns.add<ReshapeOpConversion>(typeConverter, context);
    patterns.add<TransOpConversion>(typeConverter, context);
    patterns.add<JoinOpConversion>(typeConverter, context);
    patterns.add<CatOpConversion>(typeConverter, context);
    patterns.add<SplitOpConversion>(typeConverter, context);
    patterns.add<GatherOpConversion>(typeConverter, context, rvvMinVlen,
                                      x86ShuffleBits);

    if (failed(applyPartialConversion(mod, convTarget, std::move(patterns))))
      return signalPassFailure();
  }
};

} // namespace

namespace mlir {
namespace triton {
namespace cpu {

std::unique_ptr<OperationPass<ModuleOp>> createConvertElemManipOps() {
  return std::make_unique<ConvertElemManipOps>();
}

std::unique_ptr<OperationPass<ModuleOp>>
createConvertElemManipOps(unsigned rvvMinVlen) {
  return std::make_unique<ConvertElemManipOps>(rvvMinVlen);
}

std::unique_ptr<OperationPass<ModuleOp>>
createConvertElemManipOps(unsigned rvvMinVlen, unsigned x86ShuffleBits) {
  return std::make_unique<ConvertElemManipOps>(rvvMinVlen, x86ShuffleBits);
}

} // namespace cpu
} // namespace triton
} // namespace mlir
