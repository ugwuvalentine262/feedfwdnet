#pragma once

#include "base.hpp"

namespace nn {

/** 
 * @brief huber loss is a robust regression loss function which
 * is a mixture of the mean-squared-error and the mean-absolute-error.
 * it automatically switches between these loss functions based 
 * on some hyperparameter {delta}. 
 */
class Huber : public Loss
{
  // a hyperparameter which controls the
  // switching between MSE and MAE.
  const float delta_;

private:

  /**
   * @brief computes the error matrix of the prediction {z}
   * with respect to the target {y}.
   */
  Matrix operator()(const Matrix& z, const Matrix& y) const override;

public:

  /** 
   * @brief gets the gradient of the huber-loss
   * with respect to the prediction.
   */
  Matrix grad() const override;

  /**
   * @brief constructor initializes huber loss with
   * with delta which defaults to 1.0
   */
  Huber(float delta=1.0f);
  
};

} // namespace nn
