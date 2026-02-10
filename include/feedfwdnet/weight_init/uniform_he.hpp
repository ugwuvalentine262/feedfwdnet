#pragma once

#include "base.hpp"

namespace nn {

/**
 * @brief the uniform-HE weight initializer generates random values for 
 * weights, sampled from a uniform distribution.
 * @note this initializer is suitable for fully-connected layers 
 * with ReLu-like activation functions.
 */
class UniformHE : public WeightInit 
{
  mutable std::uniform_real_distribution<float> gen_;

  /**
   * @brief this member function yields a scalar 
   * sampled from a uniform distribution.
   */
  float operator()() const override;
  
public:

  /**
   * @brief this method initializes the parameters of the uniform distribution
   * using a function which depends on the number of input and output
   * neurons of the fully-connected layer.
   */
  const WeightInit& operator()(int fan_in, int fan_out) const override;

  /**
   * @brief constructor initializes the uniform distribution 
   * from [-0.05, 0.05]
   */
  UniformHE();

};

} // namespace nn
