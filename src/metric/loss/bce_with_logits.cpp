#include <cmath>

#include "feedfwdnet/common/matrix_ops.hpp"
#include "feedfwdnet/metric/loss/bce_with_logits.hpp"
#include "feedfwdnet/layer/sigmoid.hpp"

namespace nn {

  /**
   * @brief computes the error matrix of the prediction {z}
   * with respect to the target {y}.
   */
  Matrix BCEWithLogits::operator()(const Matrix& z, const Matrix& y) const {

    Matrix result(z.rows(), z.cols());

    for (auto i=0ull; i<z.size(); i++)
    {
      const auto h = z[i];
      result[i] = std::max(0.0f, h) - h * y[i] + std::log(1 + std::exp(-std::fabs(h)));
    }
    return result / z_.cols();
  }

  /** 
   * @brief gets the gradient of the bce with logits
   * function with respect to the prediction.
   */
  Matrix BCEWithLogits::grad() const {

    return (Sigmoid()(z_) - y_) / z_.size();
  }

} // namespace nn