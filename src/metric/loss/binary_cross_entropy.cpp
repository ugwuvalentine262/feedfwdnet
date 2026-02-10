#include <cmath>
#include <algorithm>
#include <simd>

#include "feedfwdnet/metric/loss/binary_cross_entropy.hpp"
#include "feedfwdnet/common/matrix_ops.hpp"

namespace nn {

  /**
   * @brief computes the error matrix of the prediction {z}
   * with respect to the target {y}.
   */
  Matrix BCE::operator()(const Matrix& z, const Matrix& y) const {
    Matrix result(z.rows(), z.cols());
    for (auto i = 0ull; i < z.size(); i++) {
      const float a = std::clamp(y[i], 0.0f, 1.0f);
      const float b = std::clamp(z[i], eps, 1 - eps);
      result[i] = -(a * std::log(b) + (1 - a) * std::log(1 - b));
    }
    return result/z.cols();
  }

  /** 
   * @brief gets the gradient of the binary-cross-entropy
   * function with respect to the prediction.
   */
  Matrix BCE::grad() const {
    Matrix result(z_.rows(), z_.cols());
    auto i=0ull;
  #if defined(USE_SIMD)
    const simd_vector one = simd_set1_ps(1.0f);
    simd_for(i, z_.size()) {
      simd_vector a = simd_load_ps(&y_[i]);
      simd_vector b = simd_load_ps(&z_[i]);
      simd_vector c = simd_sub_ps(b, a);
      simd_vector d = simd_mul_ps(b, simd_sub_ps(one, b));
      simd_store_ps(&result[i], simd_div_ps(c, d));
    }
  #endif
    for (; i < z_.size(); i++) {
      const float a = y_[i];
      const float b = z_[i];
      result[i] = (b - a) / (b * (1 - b));
    }
    return result / z_.size();
  }

} // namespace nn
