#include "unit_test.hpp"

#include "feedfwdnet/layer/softmax.hpp"
#include "feedfwdnet/metric/loss/categorical_cross_entropy.hpp"

namespace nn {

/**
 * @brief this class implements a test utility for the softmac activation 
 * function, coupled with the categorical-cross-entropy loss function.
 */
class Softmax_Test : public ActivationTest<Softmax, CCE> {

  Matrix generate_y(size_t batch, size_t dim) override {
    return Softmax()(ActivationTest<Softmax, CCE>::generate_y(batch, dim));
  }
public:

  /**
   * @brief constructor
   */
  Softmax_Test(size_t samples, const char name[]) 
    : ActivationTest(name, "CCE", samples, -20.0f, 20.0f, 0.001f)
  {}

};

}