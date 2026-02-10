#pragma once

#include "base.hpp"

namespace nn {

/**
 * @brief the normal random weight initializer generated random numbers
 * sampled from a normal distribution. the parameters of the distribution is
 * computed using the number of input and output neurons of the 
 * fully-connected layer.
 */
class NormalRandom : public WeightInit 
{
  mutable std::normal_distribution<float> gen_;

  /**
   * @brief yields a scalar sampled from the
   * gaussian distribution.
   */
  float operator()() const override;

public:

  /**
   * @brief constructor initializes the object with the parameters
   * of the gaussian distribution, which defaults to zero mean
   * and unit variance.
   */
  NormalRandom(float mean=0.0, float stddev=1.0);

};

} // namespace nn
