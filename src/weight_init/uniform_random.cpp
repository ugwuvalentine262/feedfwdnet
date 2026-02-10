#include "feedfwdnet/weight_init/uniform_random.hpp"

namespace nn {

  /**
   * @brief this member function yields a scalar 
   * sampled from a uniform distribution.
   */
  float UniformRandom::operator()() const {
    return gen_(rand_);
  }

  /**
   * @brief constructor initializes the uniform distribution 
   * with {min} and {max} which defaults to -0.5 and 0.5 respectively.
   * @note if {max} is ever smaller than {min}, the values
   * are interchanged.
   */
  UniformRandom::UniformRandom(float min, float max)
   : WeightInit()
   , gen_(std::min(min, max), std::max(min, max))
  {}

} // namespace nn

