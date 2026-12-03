// Lowers an int8 triton_cpu.dot to x86 VNNI (vpdpbusd), exactly.
//
//   c[m, n] += sum(k) a[m, k] * b[k, n]      a, b: i8    c: i32
//
// vpdpbusd multiplies four unsigned bytes by four signed bytes inside each 32-bit
// lane and adds the sum to that lane. Lanes are the N columns: for each chunk of
// four k, b's four bytes of column n are packed into lane n, a's four bytes of row
// m are broadcast to every lane, and one instruction covers 8 columns x 4 k.
//
// Both operands of tt.dot are signed, and VNNI's first is unsigned, so b goes in
// biased: b XOR 0x80 is b + 128 as a u8. That adds 128 * sum(k) a[m, k] to every
// column of row m, which is subtracted once per row. The result is exact: every
// partial sum fits in i32 for K < 2^17.
//
// When b is the transpose of a [N, K] value -- the kernel loaded the weights
// row-major, four consecutive k per row adjacent -- each chunk of b is already
// packed and the transpose folds away; otherwise the four rows of a chunk are
// interleaved byte by byte.
//
// Rank-2 dots only, with K % 4 == 0 and N % 8 == 0; anything else is left for
// ConvertDotGeneric.

#include "cpu/include/TritonCPUTransforms/OptCommon.h"

#include "cpu/include/TritonCPUTransforms/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#include "cpu/include/Dialect/TritonCPU/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Dialect.h"

namespace mlir {
namespace triton {
namespace cpu {
#define GEN_PASS_DEF_CONVERTDOTTOVNNI
#include "cpu/include/TritonCPUTransforms/Passes.h.inc"
} // namespace cpu
} // namespace triton
} // namespace mlir

using namespace mlir;
using namespace mlir::triton;
using namespace mlir::triton::cpu;

namespace {

constexpr int64_t kLanes = 8; // i32 lanes per ymm

struct DotToVNNI : public OpRewritePattern<cpu::DotOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(cpu::DotOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto aTy = cast<VectorType>(op.getA().getType());
    auto bTy = cast<VectorType>(op.getB().getType());
    auto cTy = cast<VectorType>(op.getC().getType());
    if (aTy.getRank() != 2 || !aTy.getElementType().isInteger(8) ||
        !bTy.getElementType().isInteger(8) ||
        !cTy.getElementType().isInteger(32))
      return rewriter.notifyMatchFailure(op, "not a 2-D i8 x i8 -> i32 dot");
    const int64_t M = aTy.getDimSize(0), K = aTy.getDimSize(1);
    const int64_t N = bTy.getDimSize(1);
    if (K % 4 != 0 || N % kLanes != 0)
      return rewriter.notifyMatchFailure(op, "needs K % 4 == 0, N % 8 == 0");

    auto i8 = rewriter.getI8Type();
    auto i32 = rewriter.getI32Type();
    auto laneTy = VectorType::get({kLanes}, i32);
    auto rowTy = VectorType::get({N}, i32);

    // b's chunks, packed: chunk q is vector<N x i32>, lane n = b[4q..4q+3, n].
    const int64_t Q = K / 4;
    SmallVector<Value> packed;
    Value bT;
    if (auto tr = op.getB().getDefiningOp<vector::TransposeOp>()) {
      ArrayRef<int64_t> perm = tr.getPermutation();
      if (perm.size() == 2 && perm[0] == 1 && perm[1] == 0)
        bT = tr.getVector(); // [N, K]
    }
    // b = reshape(transpose(P, [0, 2, 1])) with P = [K / 4, N, 4]: chunk q is P[q],
    // already packed -- the layout a kernel builds from bytes it decoded in place.
    Value bChunks;
    if (!bT) {
      if (auto sc = op.getB().getDefiningOp<vector::ShapeCastOp>())
        if (auto tr = sc.getSource().getDefiningOp<vector::TransposeOp>()) {
          ArrayRef<int64_t> perm = tr.getPermutation();
          auto pTy = cast<VectorType>(tr.getVector().getType());
          if (perm.size() == 3 && perm[0] == 0 && perm[1] == 2 && perm[2] == 1 &&
              pTy.getDimSize(0) == K / 4 && pTy.getDimSize(1) == N &&
              pTy.getDimSize(2) == 4)
            bChunks = tr.getVector();
        }
    }
    Value bias = arith::ConstantOp::create(
        rewriter, loc, DenseElementsAttr::get(VectorType::get({N * 4}, i8),
                                              rewriter.getI8IntegerAttr(-128)));
    for (int64_t q = 0; q < Q; ++q) {
      Value bytes; // vector<4N x i8> in (n, i) order
      if (bChunks) {
        Value tile = vector::ExtractOp::create(rewriter, loc, bChunks,
                                               ArrayRef<int64_t>{q}); // <N x 4>
        bytes = vector::ShapeCastOp::create(
            rewriter, loc, VectorType::get({N * 4}, i8), tile);
      } else if (bT) {
        Value tile = vector::ExtractStridedSliceOp::create(
            rewriter, loc, bT, ArrayRef<int64_t>{0, 4 * q},
            ArrayRef<int64_t>{N, 4}, ArrayRef<int64_t>{1, 1});
        bytes = vector::ShapeCastOp::create(
            rewriter, loc, VectorType::get({N * 4}, i8), tile);
      } else {
        Value rows[4];
        for (int i = 0; i < 4; ++i)
          rows[i] = vector::ExtractOp::create(rewriter, loc, op.getB(),
                                              ArrayRef<int64_t>{4 * q + i});
        SmallVector<int64_t> m2;
        for (int64_t n = 0; n < N; ++n)
          for (int j = 0; j < 2; ++j)
            m2.push_back(j * N + n);
        Value s01 = vector::ShuffleOp::create(rewriter, loc, rows[0], rows[1], m2);
        Value s23 = vector::ShuffleOp::create(rewriter, loc, rows[2], rows[3], m2);
        SmallVector<int64_t> m4;
        for (int64_t n = 0; n < N; ++n)
          for (int i = 0; i < 4; ++i)
            m4.push_back(i < 2 ? n * 2 + i : 2 * N + n * 2 + (i - 2));
        bytes = vector::ShuffleOp::create(rewriter, loc, s01, s23, m4);
      }
      bytes = arith::XOrIOp::create(rewriter, loc, bytes, bias);
      packed.push_back(vector::BitCastOp::create(rewriter, loc, rowTy, bytes));
    }

    Value c = op.getC();
    Value result = c;
    for (int64_t m = 0; m < M; ++m) {
      Value aRow = vector::ExtractOp::create(rewriter, loc, op.getA(),
                                             ArrayRef<int64_t>{m}); // <K x i8>
      Value aWords = vector::BitCastOp::create(
          rewriter, loc, VectorType::get({Q}, i32), aRow); // <Q x i32>
      // 128 * sum(k) a[m, k]: the bias VNNI's unsigned operand added.
      Value aWide = arith::ExtSIOp::create(rewriter, loc,
                                           VectorType::get({K}, i32), aRow);
      Value sum = vector::ReductionOp::create(
          rewriter, loc, vector::CombiningKind::ADD, aWide);
      Value corr = arith::MulIOp::create(
          rewriter, loc, sum,
          arith::ConstantOp::create(rewriter, loc, rewriter.getI32IntegerAttr(128)));
      Value corrV = vector::BroadcastOp::create(rewriter, loc, laneTy, corr);

      // Each chunk's four activation bytes, broadcast once for every lane group.
      // LLVM 23's vpdpbusd.256 takes its two byte operands as <32 x i8>.
      auto bytesTy = VectorType::get({kLanes * 4}, i8);
      SmallVector<Value> xs;
      for (int64_t q = 0; q < Q; ++q) {
        Value x = vector::BroadcastOp::create(
            rewriter, loc, laneTy,
            vector::ExtractOp::create(rewriter, loc, aWords, ArrayRef<int64_t>{q}));
        xs.push_back(vector::BitCastOp::create(rewriter, loc, bytesTy, x));
      }

      Value cRow = vector::ExtractOp::create(rewriter, loc, c, ArrayRef<int64_t>{m});
      Value outRow = cRow;
      for (int64_t g = 0; g < N / kLanes; ++g) {
        Value acc = vector::ExtractStridedSliceOp::create(
            rewriter, loc, cRow, ArrayRef<int64_t>{g * kLanes},
            ArrayRef<int64_t>{kLanes}, ArrayRef<int64_t>{1});
        acc = arith::SubIOp::create(rewriter, loc, acc, corrV);
        for (int64_t q = 0; q < Q; ++q) {
          Value w = vector::ExtractStridedSliceOp::create(
              rewriter, loc, packed[q], ArrayRef<int64_t>{g * kLanes},
              ArrayRef<int64_t>{kLanes}, ArrayRef<int64_t>{1});
          // vpdpbusd(acc, u8 x 4, s8 x 4): weights biased to u8, activations s8.
          Value wb = vector::BitCastOp::create(rewriter, loc, bytesTy, w);
          Value xb = xs[q];
          acc = LLVM::CallIntrinsicOp::create(
                    rewriter, loc, laneTy,
                    rewriter.getStringAttr("llvm.x86.avx512.vpdpbusd.256"),
                    ValueRange{acc, wb, xb})
                    .getResult(0);
        }
        outRow = vector::InsertStridedSliceOp::create(
            rewriter, loc, acc, outRow, ArrayRef<int64_t>{g * kLanes},
            ArrayRef<int64_t>{1});
      }
      result = vector::InsertOp::create(rewriter, loc, outRow, result,
                                        ArrayRef<int64_t>{m});
    }
    rewriter.replaceOp(op, result);
    return success();
  }
};

struct ConvertDotToVNNI
    : public triton::cpu::impl::ConvertDotToVNNIBase<ConvertDotToVNNI> {
  using ConvertDotToVNNIBase::ConvertDotToVNNIBase;

  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    patterns.add<DotToVNNI>(&getContext());
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns))))
      return signalPassFailure();
  }
};

} // namespace

namespace mlir {
namespace triton {
namespace cpu {

std::unique_ptr<OperationPass<ModuleOp>> createConvertDotToVNNI() {
  return std::make_unique<ConvertDotToVNNI>();
}

} // namespace cpu
} // namespace triton
} // namespace mlir
