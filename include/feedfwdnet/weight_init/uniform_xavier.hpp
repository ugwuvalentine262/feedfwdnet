#pragma once

#include "base.hpp"

namespace nn {

/**
 * @brief the uniform-xavier weight initializer generates random values 
 * for weights, sampled from a uniform distribution.
 * @note this is suitable for layers using the sigmoid or tanh
 * activation functions.
 */
class UniformXavier : public WeightInit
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
   * using [-0.05, 0.05].
   */
  UniformXavier();

};

} // namespace nn
