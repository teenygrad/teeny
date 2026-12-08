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

#ifndef TRITON_APPROXIMATE_MATH_H
#define TRITON_APPROXIMATE_MATH_H

#include <memory>

#include "mlir/Pass/Pass.h"

namespace mlir {
namespace triton {

/// Replaces math functions (`math.exp`, `math.tanh`, ...) with MLIR's
/// polynomial approximations, which stay vectorized and need no libm. Used by
/// CpuBackend for targets that ask for it (CpuBackend::approximateMath).
std::unique_ptr<Pass> createApproximateMathPass();

} // namespace triton
} // namespace mlir

#endif /*! TRITON_APPROXIMATE_MATH_H */
