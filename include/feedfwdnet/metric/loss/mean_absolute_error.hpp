#pragma once

#include "base.hpp"

namespace nn {

/**
 * @brief the mean-absolute-error (mae) also known as the L1 loss
 * is defined by the absolute value of the difference between the 
 * prediction and the target values.
 */
class MeanAbsoluteError : public Loss
{
  /**
   * @brief computes the error matrix of the prediction {z}
   * with respect to the target {y}.
   */
  Matrix operator()(const Matrix& z, const Matrix& y) const override;
  
public:

  /** 
   * @brief gets the gradient of the mean-absolute-error
   * with respect to the prediction.
   */
  Matrix grad() const override;
  
};

using MAE = MeanAbsoluteError;

} // namespace nn
