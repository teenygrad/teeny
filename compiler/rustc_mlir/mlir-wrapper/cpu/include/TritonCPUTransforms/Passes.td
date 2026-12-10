#ifndef TRITONCPUOPT_CONVERSION_PASSES
#define TRITONCPUOPT_CONVERSION_PASSES

include "mlir/Pass/PassBase.td"

def ConvertUnsupportedOps : Pass<"triton-cpu-add-casts-for-unsupported-ops", "mlir::ModuleOp"> {
    let summary = "Convert operations on unsupported types.";
    let description = [{
        This pass converts various operations on data types that are not supported
        by the target natively. Operations are converted to a supported data type
        with casts added for inputs and the result.
    }];

    let options = [
        Option<"promoteBf16ToFp32", "promote-bf16-to-fp32",
               "bool", /*default*/"false",
               "Convert BF16 operations to FP32.">,
        Option<"convertMixedPrecisionMatmul", "convert-mixed-precision-matmul",
               "bool", /*default*/"false",
               "Convert inputs of a mixed-precision matmul to a destination type.">,
        Option<"promoteLibMathToFp32", "promote-lib-math-to-fp32",
               "bool", /*default*/"true",
               "Promote FP8, FP16, BF16 math operations mapped to libm function to FP32.">,
    ];

    let constructor = "mlir::triton::cpu::createConvertUnsupportedOps()";

    let dependentDialects = ["mlir::arith::ArithDialect",
                             "mlir::vector::VectorDialect",
                             "mlir::triton::TritonDialect",
                             "mlir::triton::cpu::TritonCPUDialect"];
}

def DecomposeFpConversions : Pass<"triton-cpu-decompose-fp-conversions", "mlir::ModuleOp"> {
    let summary = "Decompose fp conversion ops.";
    let description = [{
        This pass is used for targets lacking native instructions to convert FP
        vectors. By default, LLVM would decompose them using scalar FP conversion
        intrinsics. This pass transforms such conversions into vector code
        instead.
    }];

    let options = [
        Option<"decomposeBf16Conversions", "decompose-bf16-conversions",
               "bool", /*default*/"false",
               "Lower BF16 conversions to arith operations.">,
        Option<"decomposeFp8Conversions", "decompose-fp8-conversions",
               "bool", /*default*/"false",
               "Lower FP8 conversions to arith operations.">,
    ];

    let constructor = "mlir::triton::cpu::createDecomposeFpConversions()";

    let dependentDialects = ["mlir::arith::ArithDialect",
                             "mlir::vector::VectorDialect",
                             "mlir::triton::TritonDialect",
                             "mlir::triton::cpu::TritonCPUDialect"];
}

def OptimizeMasks : Pass<"triton-cpu-optimize-masks", "mlir::ModuleOp"> {
    let summary = "Optimize masked memory accesses.";
    let description = [{
        This pass tries to detect masked memory accesses with mask values that
        can be proven to be all-ones or all-zeros.
    }];

    let options = [
    ];

    let constructor = "mlir::triton::cpu::createOptimizeMasks()";

    let dependentDialects = ["mlir::arith::ArithDialect",
                             "mlir::vector::VectorDialect",
                             "mlir::triton::TritonDialect",
                             "mlir::triton::cpu::TritonCPUDialect"];
}

def ConvertDotProduct : Pass<"triton-cpu-convert-dot-product", "mlir::ModuleOp"> {
    let summary = "Convert dot product op.";
    let description = [{
        This pass is used for indentifying dot product pattern
        (for example, elementwise mul followed by a sum) and
        converting it to dot product intrinsics like bfdot.
    }];

    let options = [
        Option<"useHorizontalSum", "use-horizontal-sum",
               "bool", /*default*/"true",
               "Use Horizontal Sum kernel for the dot product (gemv). Otherwise use a kernel with packing.">,
    ];

    let constructor = "mlir::triton::cpu::createConvertDotProduct()";

    let dependentDialects = ["mlir::arith::ArithDialect",
                             "mlir::vector::VectorDialect",
                             "mlir::LLVM::LLVMDialect",
                             "mlir::triton::TritonDialect",
                             "mlir::triton::cpu::TritonCPUDialect"];
}

def ConvertDotToAMX : Pass<"triton-cpu-convert-dot-to-amx", "mlir::ModuleOp"> {
    let summary = "Convert dot product op to AMX dialect.";
    let description = [{
        This pass is used to lower matmul operations to amx dialect.
    }];

    let options = [
        Option<"convertInt8", "convert-i8",
               "bool", /*default*/"false",
               "Use AMX extensions for int8 type.">,
        Option<"convertFp16", "convert-fp16",
               "bool", /*default*/"false",
               "Use AMX extensions for ifp16 type.">,
        Option<"convertBf16", "convert-bf16",
               "bool", /*default*/"false",
               "Use AMX extensions for bf16 type.">,
    ];

    let constructor = "mlir::triton::cpu::createConvertDotToAMX()";

    let dependentDialects = ["mlir::arith::ArithDialect",
                             "mlir::vector::VectorDialect",
                             "mlir::x86::X86Dialect",
                             "mlir::triton::TritonDialect",
                             "mlir::triton::cpu::TritonCPUDialect"];
}

def ConvertDotToFMA : Pass<"triton-cpu-convert-dot-to-fma", "mlir::ModuleOp"> {
    let summary = "Decompose dot product op to a series of FMA operations.";
    let description = [{ }];

    let constructor = "mlir::triton::cpu::createConvertDotToFMA()";
    let dependentDialects = ["mlir::arith::ArithDialect",
                             "mlir::vector::VectorDialect",
                             "mlir::triton::TritonDialect",
                             "mlir::triton::cpu::TritonCPUDialect"];
}

def ConvertDotOpToUkernelOps : Pass<"triton-cpu-convert-dot-to-ukernels", "mlir::ModuleOp"> {
    let summary = "Convert dot product op to ukernel ops.";
    let description = [{
        This pass is used to lower DotOp operations to ukernel ops.
    }];

    let options = [
        Option<"ukernels", "ukernels",
               "mlir::triton::cpu::Ukernels", /*default*/"mlir::triton::cpu::Ukernels::OneDNN",
               "Ukernels provider to be used for replacement of dot op (OneDNN/XSMM/etc).",
               [{::llvm::cl::values(
               clEnumValN(mlir::triton::cpu::Ukernels::OneDNN, "oneDNN",
                "Use OneDNN as a ukernels provider"),
               clEnumValN(mlir::triton::cpu::Ukernels::XSMM, "XSMM",
                "Use XSMM as a ukernels provider")
              )}]>,
    ];

    let constructor = "mlir::triton::cpu::createConvertDotOpToUkernelOps()";

    let dependentDialects = ["mlir::arith::ArithDialect",
                             "mlir::vector::VectorDialect",
                             "mlir::triton::TritonDialect",
                             "mlir::triton::cpu::TritonCPUDialect"];
}

def ConvertDotGeneric : Pass<"triton-cpu-convert-dot-generic", "mlir::ModuleOp"> {
    let summary = "Generic convertion of dot product op.";
    let description = [{
        This pass is used to lower matmul operations to generic vector code.
        With `rolled`, 2-D float dots become loops over rows and the reduction
        dimension (one N-wide row update per iteration) instead of a
        vector.contract, which later lowering fully unrolls: much smaller code
        for targets where size matters, such as WebAssembly.
    }];

    let options = [
        Option<"rolled", "rolled", "bool", /*default*/"false",
               "Lower 2-D float dots to scf loops over stack buffers.">
    ];

    let constructor = "mlir::triton::cpu::createConvertDotGeneric()";

    let dependentDialects = ["mlir::vector::VectorDialect",
                             "mlir::scf::SCFDialect",
                             "mlir::memref::MemRefDialect",
                             "mlir::triton::cpu::TritonCPUDialect"];
}

def ConvertDotToIME : Pass<"triton-cpu-convert-dot-to-ime", "mlir::ModuleOp"> {
    let summary = "Lower i8 and f16 dot products to SpacemiT IME (smt.vmadot, smt.vfwmadot).";
    let description = [{
        Rank-2 i8 x i8 -> i32 dots, and with convert-fp16 f16 x f16 -> f32 dots, whose
        M, N and K are multiples of IME's tile become one smt.vmadot or smt.vfwmadot per
        tile, emitted as inline asm. The tile follows the vector width: 4x8x4 int8 at
        256 bits, 8x16x8 int8 and 8x8x8 fp16 at 1024.
    }];

    let options = [
        Option<"vlen", "vlen", "unsigned", /*default*/"0",
               "The cores' vector width in bits, which sets the tile; 256 or 1024.">,
        Option<"convertFp16", "convert-fp16", "bool", /*default*/"false",
               "Lower f16 dots to smt.vfwmadot (IME2, 1024-bit cores).">,
    ];

    let constructor = "mlir::triton::cpu::createConvertDotToIME()";

    let dependentDialects = ["mlir::arith::ArithDialect",
                             "mlir::LLVM::LLVMDialect",
                             "mlir::vector::VectorDialect",
                             "mlir::triton::cpu::TritonCPUDialect"];
}

def ConvertDotToVNNI : Pass<"triton-cpu-convert-dot-to-vnni", "mlir::ModuleOp"> {
    let summary = "Lower i8 x i8 -> i32 dot products to x86 VNNI (vpdpbusd).";
    let description = [{
        Rank-2 int8 dots with K % 4 == 0 and N % 8 == 0 become vpdpbusd with the
        columns as lanes, biasing b to unsigned and correcting exactly per row.
    }];

    let constructor = "mlir::triton::cpu::createConvertDotToVNNI()";

    let dependentDialects = ["mlir::arith::ArithDialect",
                             "mlir::LLVM::LLVMDialect",
                             "mlir::vector::VectorDialect",
                             "mlir::triton::cpu::TritonCPUDialect"];
}

def ConvertDotToNanokernel : Pass<"triton-cpu-convert-dot-to-nanokernel", "mlir::ModuleOp"> {
    let summary = "Convert dot product op to vector contraction and apply upstream patterns.";
    let description = [{
        This pass attempts to lower tl.dot operations inside an accumulation
        loop to optimal vector code for AMX, AVX-512, AVX10.2 and
        AVX_NE_CONVERT, using upstream MLIR patterns.
    }];

    let options = [
        Option<"cpuFeatures", "cpu-features",
               "std::string", /*default*/"",
               "Comma-separated list of CPU features available for lowering of dot op.">
    ];

    let constructor = "mlir::triton::cpu::createConvertDotToNanokernel()";

    let dependentDialects = ["mlir::vector::VectorDialect",
                             "mlir::x86::X86Dialect"];
}

def UnrollAndReorderElementwiseOps : Pass<"triton-cpu-unroll-and-reorder-elementwise-ops", "mlir::ModuleOp"> {
    let summary = "Unroll and reorder elementwise computations.";
    let description = [{
        This pass transforms DAGs of elementwise operations to heuristically shorten value lifetimes/lower register
        pressure.
    }];

    let options = [
        Option<"cpuFeatures", "cpu-features",
               "std::string", /*default*/"",
               "Comma-separated list of CPU features.">
    ];

    let constructor = "mlir::triton::cpu::createUnrollAndReorderElementwiseOps()";

    let dependentDialects = ["mlir::vector::VectorDialect",
                             "mlir::scf::SCFDialect"];
}

def Canonicalize : Pass<"triton-cpu-canonicalize", "mlir::ModuleOp"> {
    let summary = "Canonicalization pass.";
    let description = [{
        This pass applies various foldings to simplify analysis and transformations
        in optimization passes.
    }];

    let constructor = "mlir::triton::cpu::createCanonicalize()";

    let dependentDialects = ["mlir::vector::VectorDialect",
                             "mlir::triton::cpu::TritonCPUDialect"];
}

#endif
