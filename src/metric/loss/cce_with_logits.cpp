#include <cmath>
#include <simd>

#include "feedfwdnet/common/matrix_ops.hpp"
#include "feedfwdnet/metric/loss/cce_with_logits.hpp"
#include "feedfwdnet/layer/softmax.hpp"

namespace nn {

  /**
   * @brief computes the error matrix of the prediction {z}
   * with respect to the target {y}.
   */
  Matrix CCEWithLogits::operator()(const Matrix& z, const Matrix& y) const {

    Matrix result(z.rows(), z.cols());
  
    for (auto i= 0ull; i < z.rows(); i++) {
      auto h=0.0f, m=-1E20F;
      for (auto j=0ull; j < z.cols(); j++) {
        m = std::max(m, z(i, j));
      }
      for (auto j =0ull; j < z.cols(); j++) {
        h += std::exp(z(i, j) - m);
      }

      h = m + std::log(h); // log-sum-exponent
      auto k=0ull;
      auto r = &result(i, 0);
      const auto _y = &y(i, 0); 
      const auto _z = &z(i, 0);

    #if defined(USE_SIMD)
      const simd_vector n = simd_set1_ps(-0.0f);
      const simd_vector q = simd_set1_ps(h);
      simd_for(k, z.cols()) {
        simd_vector v = simd_load_ps(_y+k);
        simd_vector a = simd_xor_ps(n, v);
        simd_vector b = simd_load_ps(_z+k);
        simd_store_ps(r+k, simd_mul_ps(a, simd_sub_ps(b, q)));
      }
    #endif
      for (; k < z.cols(); k++) {
        r[k] = -_y[k] * (_z[k] - h);
      }
    }
    return result;
  }

  /** 
   * @brief gets the gradient of the bce with logits
   * function with respect to the prediction.
   */
  Matrix CCEWithLogits::grad() const {

    return (Softmax()(z_) - y_) / z_.rows(); 
  }

} // namespace nn