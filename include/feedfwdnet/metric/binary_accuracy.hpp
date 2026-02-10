#pragma once

#include "base.hpp"

namespace nn {

/**
 * @brief this is our utility for calculating accuracy for
 * binary classification tasks.
 */
class BinaryAccuracy : public Metric
{

public:
  /**
   * @brief this function gets the accuracy of the 
   * prediction with respect to the target. 
   * @note this function does not store any info necessary 
   * for computing gradients wrt network output.
   */
  float magnitude(const Matrix& z, const Matrix& y) const override;

};

} // namespace nn

