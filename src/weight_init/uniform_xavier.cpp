#include "feedfwdnet/weight_init/uniform_xavier.hpp"

namespace nn {

  /**
   * @brief this method initializes the parameters of the uniform distribution
   * using a function which depends on the number of input and output
   * neurons of the fully-connected layer.
   */
  const WeightInit& UniformXavier::operator()(int fan_in, int fan_out) const 
  {
    gen_=std::uniform_real_distribution<float>(-sqrt(6.0 / (fan_in + fan_out + 1e-8))
        , sqrt(6.0 / (fan_in + fan_out + 1e-8)));

    return *this;
  }

  /**
   * @brief this member function yields a scalar 
   * sampled from a uniform distribution.
   */
  float UniformXavier::operator()() const {
    return gen_(rand_);
  }

  /**
   * @brief constructor initializes the uniform distribution
   * using [-0.05, 0.05].
   */
  UniformXavier::UniformXavier()
    : WeightInit(), gen_(-0.05, 0.05)
  {}

} // namespace nn

