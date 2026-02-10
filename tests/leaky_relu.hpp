#include "unit_test.hpp"

#include "feedfwdnet/layer/leaky_relu.hpp"
#include "feedfwdnet/metric/loss/huber.hpp"

namespace nn {

/**
 * @brief this class implements a test utility for the leaky-ReLU activation 
 * function, coupled with the huber loss function.
 */
class LeakyReLU_Test : public ActivationTest<LeakyReLU, Huber> {

  bool okay(float, float z) const override {
    return std::fabs(z) > 0.01;
  }
public:

  /**
   * @brief constructor
   */
  LeakyReLU_Test(size_t samples, const char name[]) 
    : ActivationTest(name, "Huber", samples, -20.0f, 20.0f, 0.005)
  {}

};

}