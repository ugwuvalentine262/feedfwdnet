#include <cmath>
#include <simd>

#include "feedfwdnet/metric/loss/mean_squared_error.hpp"
#include "feedfwdnet/common/matrix_ops.hpp"

namespace nn {

  /**
   * @brief computes the error matrix of the prediction {z}
   * with respect to the target {y}.
   */
  Matrix MSE::operator()(const Matrix& z, const Matrix& y) const {
    Matrix result(z.rows(), z.cols());
    auto i = 0ull;
  #if defined(USE_SIMD)
    simd_for(i, z.size()) {
      simd_vector a = simd_load_ps(&y[i]);
      simd_vector b = simd_load_ps(&z[i]);
      simd_vector c = simd_sub_ps(a, b);
      simd_store_ps(&result[i], simd_mul_ps(c, c));
    }
  #endif
    for (; i < z.size(); i++) {
      auto r = y[i] - z[i];
      result[i] = r * r;
    }
    return result / z.cols(); 
  }

  /**
   * @brief gets the gradient of the mean-squared-error
   * with respect to the prediction.
   */
  Matrix MSE::grad() const {
    Matrix result(z_.rows(), z_.cols());
    auto i=0ull;
  #if defined(USE_SIMD)
    simd_vector t = simd_set1_ps(2.0f);
    simd_for(i, z_.size()) {
      simd_vector a = simd_load_ps(&z_[i]);
      simd_vector b = simd_load_ps(&y_[i]);
      simd_vector c = simd_mul_ps(simd_sub_ps(a, b), t);
      simd_store_ps(&result[i], c);
    }
  #endif
    for (; i < z_.size(); i++) {
      result[i] = (Loss::z_[i] - Loss::y_[i]) * 2.0f;
    }
    return result / z_.size();
  }

} // namespace nn
