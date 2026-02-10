#include "unit_test.hpp"

#include "feedfwdnet/layer/relu.hpp"
#include "feedfwdnet/metric/loss/huber.hpp"

namespace nn {

/**
 * @brief this class implements a test utility for the ReLU activation 
 * function, coupled with the huber loss function.
 */
class ReLU_Test : public ActivationTest<ReLU, Huber> {

  bool okay(float, float z) const override {
    return std::fabs(z) > 0.01;
  }
public:

  /**
   * @brief constructor
   */
  ReLU_Test(size_t samples, const char name[]) 
    : ActivationTest(name, "Huber", samples, -20.0f, 20.0f, 0.005)
  {}

};

}