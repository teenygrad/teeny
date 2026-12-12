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

#![allow(non_camel_case_types)]
#![allow(internal_features)]
#![allow(non_snake_case)]
#![allow(dead_code)]
#![feature(no_core)]
#![feature(intrinsics, lang_items)]
#![feature(arbitrary_self_types)]
#![feature(const_trait_impl)]
#![feature(auto_traits)]
#![feature(rustc_attrs)]
#![no_core]
#![no_implicit_prelude]

// `include!` is defined in `core`, which a `no_core` crate doesn't have, so declare the
// compiler built-in directly.
#[rustc_builtin_macro]
macro_rules! include {
    ($file:expr $(,)?) => {{ /* compiler built-in */ }};
}

include!("triton_prelude.rs");

// teenygrad#381, teenygrad#382: an int8 matmul, `c[m, n] = sum(k) a[m, k] * b[n, k]`, summed as i32
// over four K tiles. b is loaded as `[N, K]` and transposed, as Linear's weights are. Each
// `T::dot` is M x K x N = 8 x 16 x 8: one IME tile of a SpacemiT A100 core, eight of an X100's.
fn int8_matmul<T: Triton, const M: i32, const N: i32, const K: i32, const BLOCK_K: i32>(
    a_ptr: T::Pointer<i8>,
    b_ptr: T::Pointer<i8>,
    c_ptr: T::Pointer<i32>,
) {
    let a_desc = T::make_tensor_descriptor(a_ptr, &[M, K], &[K, 1], &[M, BLOCK_K], None);
    let b_desc = T::make_tensor_descriptor(b_ptr, &[N, K], &[K, 1], &[N, BLOCK_K], None);
    let c_desc = T::make_tensor_descriptor(c_ptr, &[M, N], &[N, 1], &[M, N], None);

    let mut acc = T::zeros::<i32>(&[M, N]);
    for k in 0..4 {
        let a = T::load_tensor_descriptor(a_desc, &[0, k * BLOCK_K]);
        let b = T::load_tensor_descriptor(b_desc, &[0, k * BLOCK_K]);
        let b = T::permute(b, &[1, 0]);
        acc = T::dot::<i8, i32>(a, b, Some(acc), InputPrecision::IEEE, None);
    }
    T::store_tensor_descriptor(c_desc, &[0, 0], acc);
}

use triton::llvm::triton::pointer::LlvmPointer;
type LlvmTriton = triton::llvm::triton::LlvmTriton;

#[no_mangle]
pub extern "C" fn entry_point(a: *mut i8, b: *mut i8, c: *mut i32) {
    int8_matmul::<LlvmTriton, 8, 8, 64, 16>(
        LlvmPointer(a as *mut _),
        LlvmPointer(b as *mut _),
        LlvmPointer(c as *mut _),
    );
}
