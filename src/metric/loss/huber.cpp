#include <cmath>

#include "feedfwdnet/metric/loss/huber.hpp"
#include "feedfwdnet/common/matrix_ops.hpp"

namespace nn {

  /**
   * @brief computes the error matrix of the prediction {z}
   * with respect to the target {y}.
   */
  Matrix Huber::operator()(const Matrix& z, const Matrix& y) const {

    Matrix result(z.rows(), z.cols());

    for (auto i = 0ull; i < z.size(); i++)
    {
      auto r = z[i] - y[i];

      if (std::fabs(r) < delta_) {
        result[i] = r * r * 0.5f;
      } else {
        result[i] = delta_ * (std::fabs(r) - 0.5f*delta_);
      }
    }
    return result / z.cols();
  }

  /** 
   * @brief gets the gradient of the huber-loss
   * with respect to the prediction.
   */
  Matrix Huber::grad() const {

    Matrix result(z_.rows(), z_.cols());

    for (auto i=0ull; i < z_.size(); i++) {
      auto r = z_[i] - y_[i];

      if (std::fabs(r) <= delta_) {
        result[i] = r;
      } else {
        result[i] = r<0?-delta_:r>0?delta_:0.0f;
      }
    }
    return result / z_.size();
  }

  /**
   * @brief constructor initializes huber loss with
   * with delta which defaults to 1.0
   */
  Huber::Huber(float delta)
    : delta_(delta)
  {}

} // namespace nn