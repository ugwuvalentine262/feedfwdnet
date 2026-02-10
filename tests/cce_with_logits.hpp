#include <cmath>

#include "feedfwdnet/layer/softmax.hpp"
#include "feedfwdnet/metric/loss/cce_with_logits.hpp"
#include "unit_test.hpp"

namespace nn {

/**
 * @brief our utility for testing the mean-squared-error loss function.
 */
class CCEWithLogits_Test : public LossTest<CCEWithLogits> {

  Matrix generate_y(size_t batch, size_t dim) override {
    return Softmax()(LossTest<CCEWithLogits>::generate_y(batch, dim));
  }

public:

  /**
   * @brief constructor.
   */
  CCEWithLogits_Test(size_t samples, const char name[])
    : LossTest(name, samples, -20.0f, 20.0f, 0.0005)
  {}

};

}