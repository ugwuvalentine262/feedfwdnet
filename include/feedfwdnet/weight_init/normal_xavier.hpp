#pragma once

#include "base.hpp"

namespace nn {

/**
 * @brief the normal-xavier/glorot initializer generates random values
 * for weights, sampled from a normal distribution. the parameters of the 
 * gaussian distribution is computed from the number of input and output 
 * neurons of the fully-connected layer.
 * @note this weight initializer is suitable for layers using the 
 * sigmoid or the hyperbolic-tangent activation functions.
 */
class NormalXavier : public WeightInit 
{
  mutable std::normal_distribution<float> gen_;

  /**
   * @brief yields a scalar sampled from the
   * gaussian distribution.
   */
  float operator()() const override;
  
public:

  /**
   * @brief this method initializes the parameters of the normal distribution
   * using a function which depends on the number of input and output
   * neurons of the fully-connected layer.
   */
  const WeightInit& operator()(int fan_in, int fan_out) const override;

  /**
   * @brief constructor initializes the object with the parameters
   * of the gaussian distribution, which defaults to zero mean
   * and unit variance.
   */
  NormalXavier();
  
};

} // namespace nn

