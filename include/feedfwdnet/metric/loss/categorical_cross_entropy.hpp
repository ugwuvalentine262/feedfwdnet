#pragma once

#include "base.hpp"

namespace nn {

/**
 * @brief the categorical cross-entropy (cce) also known as the softmax 
 * loss is used together with the softmax activation layer for multi-class
 * classification problems, or cases where we need a 
 * probability distribution.
 */
class CategoricalCrossEntropy : public Loss
{
  /**
   * @brief computes the error matrix of the prediction {z}
   * with respect to the target {y}.
   */
  Matrix operator()(const Matrix& z, const Matrix& y) const override;

public:

  /** 
   * @brief gets the gradient of the categorical-cross-entropy
   * loss with respect to the model prediction.
   */
  Matrix grad() const override;
  
};

using CCE = CategoricalCrossEntropy;

} // namespace nn
