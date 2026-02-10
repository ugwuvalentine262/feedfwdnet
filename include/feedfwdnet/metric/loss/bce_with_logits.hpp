#pragma once


#include "base.hpp"

namespace nn {

/**
 * @brief this class implements the sigmoid function coupled with 
 * the binary-cross-entropy function.
 */
class BCEWithLogits : public Loss
{
  /**
   * @brief computes the error matrix of the prediction {z}
   * with respect to the target {y}.
   */
  Matrix operator()(const Matrix& z, const Matrix& y) const override;

public:

  /** 
   * @brief gets the gradient of the bce with logits
   * function with respect to the prediction.
   */
  Matrix grad() const override;

};

} // namespace nn