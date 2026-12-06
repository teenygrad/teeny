// Lowers int8 and fp16 triton_cpu.dot to SpacemiT's IME matrix multiply-accumulate.
//
//   c[m, n] += sum(k) a[m, k] * b[k, n]
//
// smt.vmadot (i8 x i8 -> i32) and smt.vfwmadot (f16 x f16 -> f32) each multiply one
// tile held in vector registers:
//
//   vs1   A: TM rows of TK, row-major, one register
//   vs2   B: TN columns of TK, each column contiguous, one register
//   vd    C: TM x TN, row-major, an even register pair, accumulated into
//
// so an A tile is a row-major slice of a, a B tile a row-major slice of b's
// transpose, and a C tile a row-major slice of c, each flattened. The tile shape
// follows the vector width: TM = TN = VLEN / (32 lambda) and TK = 4 lambda for int8,
// with lambda 2 at 256 bits and 4 at 1024 (4x8x4 and 8x16x8). smt.vfwmadot is
// 8x8x8, on 1024-bit IME2 cores only. These were measured on a SpacemiT K3
// (teenygrad#239); the instructions ignore vl and need LMUL = 1.
//
// LLVM assembles these instructions but has no intrinsics or patterns for them, so
// each is emitted as inline asm that sets vtype itself and clobbers vtype and vl.
// The accumulator is tied to the result; at LMUL 2 it occupies an aligned, so even,
// register pair, as vd must. The asm's operands are integer vectors of the same
// bits: LLVM 23's RISC-V backend crashes selecting an inline-asm vector register
// for a fixed-length f16 vector (RISCVTargetLowering::getNumRegisters), so f16
// tiles go in as i16 and the f32 accumulator as i32.
//
// When b is the transpose of a [N, K] value -- a kernel loaded the weights
// row-major -- the transpose folds away and B tiles are slices of that value.
//
// Rank-2 dots only, whose M, N and K are multiples of the tile; anything else is
// left for ConvertDotGeneric.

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
#define GEN_PASS_DEF_CONVERTDOTTOIME
#include "cpu/include/TritonCPUTransforms/Passes.h.inc"
} // namespace cpu
} // namespace triton
} // namespace mlir

using namespace mlir;
using namespace mlir::triton;
using namespace mlir::triton::cpu;

namespace {

/// One IME instruction's tile and how to emit it.
struct ImeTile {
  int64_t m, n, k;
  /// The asm: sets vtype for the inputs' element width, then multiplies.
  const char *asmString;
};

/// The int8 tile for a VLEN, or none for a width the shape isn't known for.
std::optional<ImeTile> int8Tile(unsigned vlen) {
  static constexpr const char *kAsm =
      "vsetvli t0, zero, e8, m1, ta, ma\n\tsmt.vmadot $0, $1, $2";
  if (vlen == 256)
    return ImeTile{4, 4, 8, kAsm};
  if (vlen == 1024)
    return ImeTile{8, 8, 16, kAsm};
  return std::nullopt;
}

/// The fp16 tile: IME2 on 1024-bit cores only.
std::optional<ImeTile> fp16Tile(unsigned vlen) {
  if (vlen == 1024)
    return ImeTile{8, 8, 8,
                   "vsetvli t0, zero, e16, m1, ta, ma\n\tsmt.vfwmadot $0, $1, $2"};
  return std::nullopt;
}

struct DotToIME : public OpRewritePattern<cpu::DotOp> {
  DotToIME(MLIRContext *context, unsigned vlen, bool fp16)
      : OpRewritePattern(context), vlen(vlen), fp16(fp16) {}

  LogicalResult matchAndRewrite(cpu::DotOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto aTy = cast<VectorType>(op.getA().getType());
    auto bTy = cast<VectorType>(op.getB().getType());
    auto cTy = cast<VectorType>(op.getC().getType());
    if (aTy.getRank() != 2 || bTy.getRank() != 2 || cTy.getRank() != 2)
      return rewriter.notifyMatchFailure(op, "not a 2-D dot");
    Type aEl = aTy.getElementType(), bEl = bTy.getElementType(),
         cEl = cTy.getElementType();

    std::optional<ImeTile> tile;
    if (aEl.isInteger(8) && bEl.isInteger(8) && cEl.isInteger(32))
      tile = int8Tile(vlen);
    else if (fp16 && aEl.isF16() && bEl.isF16() && cEl.isF32())
      tile = fp16Tile(vlen);
    else
      return rewriter.notifyMatchFailure(
          op, "not an i8 x i8 -> i32 or f16 x f16 -> f32 dot IME has");
    if (!tile)
      return rewriter.notifyMatchFailure(op, "no IME tile for this VLEN");

    const int64_t M = aTy.getDimSize(0), K = aTy.getDimSize(1);
    const int64_t N = bTy.getDimSize(1);
    if (M % tile->m != 0 || N % tile->n != 0 || K % tile->k != 0)
      return rewriter.notifyMatchFailure(op, "M, N or K not a multiple of the tile");

    // b as [N, K]: the value a transpose was taken of, or the transpose itself.
    Value bT;
    if (auto tr = op.getB().getDefiningOp<vector::TransposeOp>()) {
      ArrayRef<int64_t> perm = tr.getPermutation();
      if (perm.size() == 2 && perm[0] == 1 && perm[1] == 0)
        bT = tr.getVector();
    }
    if (!bT)
      bT = vector::TransposeOp::create(rewriter, loc, op.getB(),
                                       ArrayRef<int64_t>{1, 0});

    auto aTileTy = VectorType::get({tile->m * tile->k}, aEl);
    auto bTileTy = VectorType::get({tile->n * tile->k}, bEl);
    auto cTileTy = VectorType::get({tile->m * tile->n}, cEl);
    auto cTile2dTy = VectorType::get({tile->m, tile->n}, cEl);
    // The same tiles as integers, for the asm (see the file comment).
    auto asInt = [&](VectorType ty) {
      return VectorType::get(ty.getShape(),
                             rewriter.getIntegerType(ty.getElementTypeBitWidth()));
    };
    auto cAsmTy = asInt(cTileTy);
    auto bitcast = [&](Value v, VectorType ty) -> Value {
      return v.getType() == ty ? v
                               : vector::BitCastOp::create(rewriter, loc, ty, v)
                                     .getResult();
    };
    // $0 = vd, tied to the accumulator; early-clobber, as vd may not overlap vs1
    // or vs2. `^vr` is LLVM IR's spelling of the two-letter `vr` (a vector
    // register); plain `vr` would read as `v` or `r`. t0 takes the vsetvli's vl.
    const char *constraints = "=&^vr,^vr,^vr,0,~{x5},~{vl},~{vtype}";

    // A's tiles for each block of rows and B's for each block of columns, each
    // flattened once and shared by every C tile that reads it.
    auto flatten = [&](Value v, int64_t row, int64_t col, int64_t rows,
                       VectorType flatTy) {
      Value slice = vector::ExtractStridedSliceOp::create(
          rewriter, loc, v, ArrayRef<int64_t>{row, col},
          ArrayRef<int64_t>{rows, tile->k}, ArrayRef<int64_t>{1, 1});
      return bitcast(vector::ShapeCastOp::create(rewriter, loc, flatTy, slice),
                     asInt(flatTy));
    };
    const int64_t Q = K / tile->k;
    SmallVector<SmallVector<Value>> aTiles(M / tile->m), bTiles(N / tile->n);
    for (int64_t i = 0; i < M / tile->m; ++i)
      for (int64_t q = 0; q < Q; ++q)
        aTiles[i].push_back(
            flatten(op.getA(), i * tile->m, q * tile->k, tile->m, aTileTy));
    for (int64_t j = 0; j < N / tile->n; ++j)
      for (int64_t q = 0; q < Q; ++q)
        bTiles[j].push_back(flatten(bT, j * tile->n, q * tile->k, tile->n, bTileTy));

    Value result = op.getC();
    for (int64_t i = 0; i < M / tile->m; ++i) {
      for (int64_t j = 0; j < N / tile->n; ++j) {
        const SmallVector<int64_t, 2> at{i * tile->m, j * tile->n};
        Value acc = vector::ExtractStridedSliceOp::create(
            rewriter, loc, op.getC(), at, ArrayRef<int64_t>{tile->m, tile->n},
            ArrayRef<int64_t>{1, 1});
        acc = bitcast(vector::ShapeCastOp::create(rewriter, loc, cTileTy, acc),
                      cAsmTy);
        for (int64_t q = 0; q < Q; ++q)
          acc = LLVM::InlineAsmOp::create(
                    rewriter, loc, cAsmTy,
                    ValueRange{aTiles[i][q], bTiles[j][q], acc},
                    tile->asmString, constraints,
                    /*has_side_effects=*/false, /*is_align_stack=*/false,
                    LLVM::TailCallKind::None,
                    /*asm_dialect=*/LLVM::AsmDialectAttr(),
                    /*operand_attrs=*/ArrayAttr())
                    .getResult(0);
        acc = vector::ShapeCastOp::create(rewriter, loc, cTile2dTy,
                                          bitcast(acc, cTileTy));
        result = vector::InsertStridedSliceOp::create(rewriter, loc, acc, result,
                                                      at, ArrayRef<int64_t>{1, 1});
      }
    }
    rewriter.replaceOp(op, result);
    return success();
  }

  unsigned vlen;
  bool fp16;
};

struct ConvertDotToIME
    : public triton::cpu::impl::ConvertDotToIMEBase<ConvertDotToIME> {
  using ConvertDotToIMEBase::ConvertDotToIMEBase;

  ConvertDotToIME(unsigned vlen, bool fp16) {
    this->vlen = vlen;
    this->convertFp16 = fp16;
  }

  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    patterns.add<DotToIME>(&getContext(), vlen, convertFp16);
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns))))
      return signalPassFailure();
  }
};

} // namespace

namespace mlir {
namespace triton {
namespace cpu {

std::unique_ptr<OperationPass<ModuleOp>> createConvertDotToIME() {
  return std::make_unique<ConvertDotToIME>();
}

std::unique_ptr<OperationPass<ModuleOp>> createConvertDotToIME(unsigned vlen,
                                                               bool convertFp16) {
  return std::make_unique<ConvertDotToIME>(vlen, convertFp16);
}

} // namespace cpu
} // namespace triton
} // namespace mlir
