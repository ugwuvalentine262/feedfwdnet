#include <cmath>
#include <simd>

#include "feedfwdnet/metric/loss/mean_absolute_error.hpp"
#include "feedfwdnet/common/matrix_ops.hpp"

namespace nn {

  /**
   * @brief computes the error matrix of the prediction {z}
   * with respect to the target {y}.
   */
  Matrix MAE::operator()(const Matrix& z, const Matrix& y) const {
    Matrix result(z.rows(), z.cols());
    auto i=0ull;
  #if defined(USE_SIMD)
    simd_vector abs_mask = simd_castsi_ps(simd_set1_epi32(0x7FFFFFFF));
    simd_for(i, z.size()) {
      simd_vector a = simd_load_ps(&z[i]);
      simd_vector b = simd_load_ps(&y[i]);
      simd_vector c = simd_sub_ps(a, b);
      simd_store_ps(&result[i], simd_and_ps(c, abs_mask));
    }
  #endif
    for (; i < z.size(); i++) {
      result[i] = std::fabs(z[i] - y[i]);
    }
    return result/z.cols();
  }

  /** 
   * @brief gets the gradient of the mean-absolute-error
   * with respect to the prediction.
   */
  Matrix MAE::grad() const {
    Matrix result(z_.rows(), z_.cols());
    for (auto i=0ull; i < z_.size(); i++) {
      auto diff = z_[i] - y_[i];
      result[i] = diff<0?-1.0f:diff>0?1.0f:0.0f;
    }
    return result/z_.size();
  }

} // namespace nn
