#pragma once

#include "base.hpp"

namespace nn {

/**
 * @brief the uniform random weight initializer generates values for 
 * weights sampled from a uniform distribution.
 */
class UniformRandom : public WeightInit
{
  mutable std::uniform_real_distribution<float> gen_;

  /**
   * @brief this member function yields a scalar 
   * sampled from a uniform distribution.
   */
  float operator()() const override;
  
public:

  /**
   * @brief constructor initializes the uniform distribution 
   * with {min} and {max} which defaults to -0.5 and 0.5 respectively.
   * @note if {max} is ever smaller than {min}, the values
   * are interchanged.
   */
  UniformRandom(float min=-0.5, float max=0.5);

};

} // namespace nn
