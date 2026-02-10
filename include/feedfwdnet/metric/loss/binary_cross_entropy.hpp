#pragma once

#include "base.hpp"

namespace nn {

/**
 * @brief the binary cross-entropy also known as the log-loss is mostly used 
 * by the binary classifiers. it works really well with the sigmoid function.
 */
class BinaryCrossEntropy : public Loss
{
  /**
   * @brief computes the error matrix of the prediction {z}
   * with respect to the target {y}.
   */
  Matrix operator()(const Matrix& z, const Matrix& y) const override;
  
public:

  /** 
   * @brief gets the gradient of the binary-cross-entropy
   * function with respect to the prediction.
   */
  Matrix grad() const override;

};

using BCE = BinaryCrossEntropy;

} // namespace nn

