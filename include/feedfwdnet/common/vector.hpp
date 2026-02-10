#pragma once

#include <vector>
#include <cstdint>
#include <io>
#include <simd>
#include <runtime_assert>
#include <iostream>

namespace nn {

/**
 * @brief this class implements a custom allocator.
 * the allocator ensures that memory allocations are aligned 
 */
template<typename T>
struct CustomAllocator {

  using value_type = T;

  static_assert(std::is_same<value_type, float>::value==true, "Only 32-bit float is allowed in this class");

#if defined(USE_SIMD)
  static constexpr size_t Alignment=64;
#endif

  T *allocate(std::size_t n) {
    return static_cast<T*>(
    #if defined(USE_SIMD)
      ::operator new(n * sizeof(T), std::align_val_t{Alignment})
    #else 
      ::operator new(n * sizeof(T))
    #endif
    );
  }

  void deallocate(T *p, std::size_t) noexcept {
  #if defined(USE_SIMD)
    ::operator delete(p, std::align_val_t{Alignment});
  #else 
    ::operator delete(p);
  #endif
  }

  template<typename U>
  bool operator==(const CustomAllocator<U>&) const noexcept {
    return true;
  }

  template<typename U>
  bool operator!=(const CustomAllocator<U>&) const noexcept {
    return false;
  } 

  template<typename U>
  CustomAllocator(const CustomAllocator<U>&) {}

  CustomAllocator() {}

};

/**
 * @brief std::vector<float> with a custom allocator to ensure dynamic 
 * memory is aligned with respect to the SIMD instruction set in use.
 */
using Vector = std::vector<float, CustomAllocator<float>>;

/**
 * @brief this is actually a vector of our custom vector.
 * essentially a 2D array.
 */
using Batch = std::vector<Vector>;

/**
 * @brief this fuction loads the values of our custom vector {params} from 
 * the specified input file-stream {ifs}.
 * @return true if the operation was successful, otherwise false.
 * @note file stream must be in binary mode.
 */
inline bool Load(std::ifstream& ifs, Vector& params)
{
  read(ifs, params.data(), sizeof(float), params.size());
  return read<size_t>(ifs)==params.size() && !ifs.eof();
}

/**
 * @brief saves the values of our custom vector {params} to the given
 * output file-stream {ofs}.
 * @note file stream must be in binary mode.
 */
inline void Save(std::ofstream& ofs, const Vector& params)
{
  write(ofs, params.data(), sizeof(float), params.size());
  write(ofs, params.size());
}

} // namespace nn

inline nn::Vector& operator+=(nn::Vector& a, const nn::Vector& b) 
{
  RUNTIME_ASSERT(a.size()==b.size(), "DIMENSIONS_MISMATCH");
  auto i=0ull;
#if defined(USE_SIMD)
  simd_for(i, a.size()) {
    simd_vector a_ = simd_load_ps(&a[i]);
    simd_vector b_ = simd_load_ps(&b[i]);
    simd_store_ps(&a[i], simd_add_ps(a_, b_));
  }
#endif 
  for (;i<a.size(); i++) {
    a[i] += b[i];
  }
  return a;
}

