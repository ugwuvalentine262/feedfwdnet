#include "feedfwdnet/weight_init/normal_he.hpp"

namespace nn {

  /**
   * @brief this member function initializes the generator with 
   * respect to the number of input neurons to the fully-connected layer.
   */
  const WeightInit& NormalHE::operator()(int fan_in, int) const {
    gen_=std::normal_distribution<float>(0.0f, sqrt(2.0 / (fan_in + 1e-8)));
    return *this;
  }

  /**
   * @brief yields a scalar sampled from a gaussian distribution.
   */
  float NormalHE::operator()() const {
    return gen_(rand_);
  }

  /**
   * @brief constructor initializes the gaussian distribution 
   * with zero mean and unit variance.
   */
  NormalHE::NormalHE()
   : WeightInit(), gen_(0, 1) 
  {}

} // namespace nn
