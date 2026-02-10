#pragma once

#include "base.hpp"

namespace nn {

/**
 * @brief this class implements the softmax function coupled with 
 * the categorical-cross-entropy function.
 */
class CCEWithLogits : public Loss
{
  /**
   * @brief computes the error matrix of the prediction {z}
   * with respect to the target {y}.
   */
  Matrix operator()(const Matrix& z, const Matrix& y) const override;
  
public:

  /** 
   * @brief gets the gradient of the categorical-cross-entropy
   * loss with respect to the raw logits.
   */
  Matrix grad() const override;
  
};

} // namespace nn
