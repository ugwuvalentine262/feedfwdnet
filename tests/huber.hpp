#include <cmath>

#include "feedfwdnet/metric/loss/huber.hpp"
#include "unit_test.hpp"

namespace nn {

/**
 * @brief our utility for testing the huber loss function.
 */
class Huber_Test : public LossTest<Huber> {

  bool okay(float prediction, float target) const override {
    if (std::fabs(prediction)<=1.0&&std::fabs(target<=1.0)) { return true; }
    return 5e-3 * std::max(1.0f, std::fabs(prediction - target)) > 0.01;
  }

public:

  /**
   * @brief constructor.
   */
  Huber_Test(size_t samples, const char name[])
    : LossTest(name, samples, -10.0, 10.0f, 0.0005)
  {}

};

}