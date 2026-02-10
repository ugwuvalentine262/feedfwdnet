#include <string>
#include <iostream>
#include <cmath>

#include "unit_test.hpp"
#include "feedfwdnet/metric/loss/mean_absolute_error.hpp"

namespace nn {

/**
 * @brief our utility for testing the mean-absolute-error loss function.
 */
class MAE_Test : public LossTest<MeanAbsoluteError> {

  bool okay(float target, float prediction) const override {
    return 5e-3 * std::max(1.0f, std::fabs(prediction - target)) > 0.005;
  }

public:

  /**
   * @brief constructor.
   */
  MAE_Test(size_t samples, const char name[])
    : LossTest(name, samples, -10.0f, 10.0f, 0.0005)
  {}

};

}