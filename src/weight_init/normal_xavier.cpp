#include "feedfwdnet/weight_init/normal_xavier.hpp"

namespace nn {

  /**
   * @brief this method initializes the parameters of the normal distribution
   * using a function which depends on the number of input and output
   * neurons of the fully-connected layer.
   */
  const WeightInit& NormalXavier::operator()(int fan_in, int fan_out) const {
    gen_=std::normal_distribution<float>(0, sqrt(6.0 / (fan_in + fan_out + 1e-8)));
    return *this;
  }

  /**
   * @brief yields a scalar sampled from the
   * gaussian distribution.
   */
  float NormalXavier::operator()() const {
    return gen_(rand_);
  }

  /**
   * @brief constructor initializes the object with the parameters
   * of the gaussian distribution, which defaults to zero mean
   * and unit variance.
   */
  NormalXavier::NormalXavier()
    : WeightInit(), gen_(0, 1)
  {}

} // namespace nn

