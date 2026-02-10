#include <cmath>
#include <algorithm>
#include <simd>

#include "feedfwdnet/metric/loss/categorical_cross_entropy.hpp"
#include "feedfwdnet/common/matrix_ops.hpp"

namespace nn {

  /**
   * @brief computes the error matrix of the prediction {z}
   * with respect to the target {y}.
   */
  Matrix CCE::operator()(const Matrix& z, const Matrix& y) const {
    Matrix result(z.rows(), z.cols());
    for (auto i=0ull; i < z.size(); i++) {
      result[i] = -y[i] * std::log(z[i]);
    }
    return result;
  } 

  /** 
   * @brief gets the gradient of the categorical-cross-entropy
   * loss with respect to the model prediction.
   */
  Matrix CCE::grad() const {
    Matrix result(z_.rows(), z_.cols());
    auto i=0ull;
  #if defined(USE_SIMD)
    const simd_vector n = simd_set1_ps(-0.0f);
    simd_for(i, z_.size()) {
      simd_vector v = simd_load_ps(&y_[i]);
      simd_vector a = simd_xor_ps(v, n);
      simd_vector b = simd_load_ps(&z_[i]);
      simd_store_ps(&result[i], simd_div_ps(a, b));
    }
  #endif
    for (; i < z_.size(); i++) {
      result[i] = -y_[i] / z_[i];
    }
    return result / z_.rows();
  }

} // namespace nn
