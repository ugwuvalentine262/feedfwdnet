#pragma once

#include <simd>

#include "matrix.hpp"

namespace nn {
inline Matrix elementwise_mult(const Matrix& A, const Matrix& B)
{
  auto result(A);
  auto i=0ull;
#if defined(USE_SIMD)
  simd_for(i, B.size()) {
    simd_vector v = simd_load_ps(&result[i]);
    simd_vector x = simd_load_ps(&B[i]);
    simd_store_ps(&result[i], simd_mul_ps(v, x));
  }
#endif 
  for (;i<B.size();i++) {
    result[i] *= B[i];
  }
  return result;
}
}

inline nn::Matrix operator*(float b, const nn::Matrix& A)
{
  auto result(A);
  auto i=0ull;
#if defined(USE_SIMD)
  simd_vector v = simd_set1_ps(b);
  simd_for(i, result.size()) {
    simd_vector x = simd_load_ps(&result[i]);
    simd_store_ps(&result[i], simd_mul_ps(v, x));
  }
#endif 
  for (;i<A.size();i++) {
    result[i] *= b;
  }
  return result;
}

inline nn::Matrix operator/(const nn::Matrix& A, float b)
{
  auto result(A);
  auto i=0ull;
#if defined(USE_SIMD)
  simd_vector v = simd_set1_ps(b);
  simd_for(i, result.size()) {
    simd_vector x = simd_load_ps(&result[i]);
    simd_store_ps(&result[i], simd_div_ps(x, v));
  }
#endif
  for (;i<A.size();i++) {
    result[i] /= b;
  }
  return result;
}

inline nn::Matrix operator+(const nn::Matrix& A, const nn::Matrix& B)
{
  auto result(A);
  auto i=0ull;
#if defined(USE_SIMD)
  simd_for(i, B.size()) {
    simd_vector v = simd_load_ps(&result[i]);
    simd_vector x = simd_load_ps(&B[i]);
    simd_store_ps(&result[i], simd_add_ps(v, x));
  }
#endif 
  for (;i<B.size();i++) {
    result[i] += B[i];
  }
  return result;
}

inline nn::Matrix operator-(const nn::Matrix& A, const nn::Matrix& B)
{
  auto result(A);
  auto i=0ull;
#if defined(USE_SIMD)
  simd_for(i, B.size()) {
    simd_vector v = simd_load_ps(&result[i]);
    simd_vector x = simd_load_ps(&B[i]);
    simd_store_ps(&result[i], simd_sub_ps(v, x));
  }
#endif 
  for (;i<B.size();i++) {
    result[i] -= B[i];
  }
  return result;
}

inline nn::Matrix& operator+=(nn::Matrix& A, const nn::Matrix& B)
{
  auto i=0ull;
#if defined(USE_SIMD)
  simd_for(i, A.size()) {
    simd_vector v = simd_load_ps(&A[i]);
    simd_vector x = simd_load_ps(&B[i]);
    simd_store_ps(&A[i], simd_add_ps(v, x));
  }
#endif 
  for (;i<A.size();i++) {
    A[i] += B[i];
  }
  return A;
}

inline nn::Matrix operator-=(nn::Matrix& A, const nn::Matrix& B)
{
  auto i=0ull;
#if defined(USE_SIMD)
  simd_for(i, A.size()) {
    simd_vector v = simd_load_ps(&A[i]);
    simd_vector x = simd_load_ps(&B[i]);
    simd_store_ps(&A[i], simd_sub_ps(v, x));
  }
#endif 
  for (;i<A.size();i++) {
    A[i] -= B[i];
  }
  return A;
}