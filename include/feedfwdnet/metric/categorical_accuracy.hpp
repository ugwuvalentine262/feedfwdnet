#pragma once

#include "base.hpp"

namespace nn {

/**
 * @brief this class implements the categorical-accuracy metric
 * for evaluating models for categorical classification tasks.
 */
class CategoricalAccuracy : public Metric
{

public:
  /**
   * @brief this function gets the accuracy of the 
   * prediction with respect to the target. 
   * @note this function does not test if the target or prediction
   * are actually softmax outputs. 
   */
  float magnitude(const Matrix& z, const Matrix& y) const override;

};

} // namespace nn

