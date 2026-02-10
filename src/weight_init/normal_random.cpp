#include "feedfwdnet/weight_init/normal_random.hpp"

namespace nn {

  /**
   * @brief yields a scalar sampled from the
   * gaussian distribution.
   */
  float NormalRandom::operator()() const {
    return gen_(rand_);
  }

  /**
   * @brief constructor initializes the object with the parameters
   * of the gaussian distribution, which defaults to zero mean
   * and unit variance.
   */
  NormalRandom::NormalRandom(float mean, float stddev)
   : WeightInit()
   , gen_(mean, stddev)
 {}

} // namespace nn

