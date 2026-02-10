#pragma once

#include "base.hpp"

namespace nn {

/**
 * @brief the normal-HE weight initializer generates random numbers  
 * sampled from a normal distribution. 
 * @note this initialization technique is suitable for layers using 
 * the ReLu activation function.
 */
class NormalHE : public WeightInit 
{
  mutable std::normal_distribution<float> gen_;

  /**
   * @brief yields a scalar sampled from a gaussian distribution.
   */
  float operator()() const override;

public:

  /**
   * @brief this member function initializes the generator with 
   * respect to the number of input neurons to the fully-connected layer.
   */
  const WeightInit& operator()(int fan_in, int) const override;

  /**
   * @brief constructor initializes the gaussian distribution 
   * with zero mean and unit variance.
   */
  NormalHE();

};

} // namespace nn
