#pragma once

#include "base.hpp"

namespace nn {

/**
 * @brief this metric is defined as the square-root of the 
 * mean-squared-erro. it is normally used for regression problems.
 */
class RootMeanSquaredError : public Metric
{

public:
  /**
   * @brief this function gets the error of the 
   * prediction with respect to the target. 
   * @note this function does not store any info necessary 
   * for computing gradients wrt network output.
   */
  float magnitude(const Matrix& z, const Matrix& y) const override;

};

using RMSE = RootMeanSquaredError;

} // namespace nn

