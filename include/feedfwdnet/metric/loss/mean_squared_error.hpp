#pragma once

#include "base.hpp"

namespace nn {

/**
 * @brief the mean-squared-error (mse) also known as the L2 loss is
 * defined by the square of the difference between the output and the
 * target value. this is mostly used for regression.
 */
struct MeanSquaredError : public Loss
{
  /**
   * @brief computes the error matrix of the prediction {z}
   * with respect to the target {y}.
   */
  Matrix operator()(const Matrix& z, const Matrix& y) const override;
  
public:

  /**
   * @brief gets the gradient of the mean-squared-error
   * with respect to the prediction.
   */
  Matrix grad() const override;

};

using MSE = MeanSquaredError;

} // namespace nn

