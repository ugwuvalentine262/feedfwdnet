#include "unit_test.hpp"

#include "feedfwdnet/layer/sigmoid.hpp"
#include "feedfwdnet/metric/loss/binary_cross_entropy.hpp"

namespace nn {

/**
 * @brief this class implements a test utility for the sigmoid activation 
 * function, coupled with the binary-cross-entropy loss function.
 */
class Sigmoid_Test : public ActivationTest<Sigmoid, BCE> {

  Matrix generate_y(size_t batch, size_t dim) override {
    return Sigmoid()(ActivationTest<Sigmoid, BCE>::generate_y(batch, dim));
  }

public:

  /**
   * @brief constructor
   */
  Sigmoid_Test(size_t samples, const char name[])
    : ActivationTest(name, "BCE", samples, -7.0f, 7.0f, 0.001f)
  {}

};

}