#include <cmath>
#include <simd>

#include "feedfwdnet/metric/root_mean_squared_error.hpp"

namespace nn {

  /**
   * @brief this function gets the error of the 
   * prediction with respect to the target. 
   * @note this function does not store any info necessary 
   * for computing gradients wrt network output.
   */
  float RMSE::magnitude(const Matrix& z, const Matrix& y) const {

    auto v = 0.0f;
    auto i=0ull;

  #if defined(USE_SIMD)
    simd_vector r = simd_setzero_ps();
    simd_for(i, z.size()) {
      simd_vector a = simd_load_ps(&y[i]);
      simd_vector b = simd_load_ps(&z[i]);
      simd_vector c = simd_sub_ps(a, b);
      r = simd_fmadd_ps(c, c, r);
    }
    v = simd_accumulate_ps(r);
  #endif
    for (; i < z.size(); i++) {
      auto r = y[i] - z[i];
      v += r * r;
    }
    return std::sqrt(v / z.rows());
  }

} // namespace nn
