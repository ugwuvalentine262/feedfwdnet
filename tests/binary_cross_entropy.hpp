#include <cmath>

#include "feedfwdnet/metric/loss/binary_cross_entropy.hpp"
#include "unit_test.hpp"

namespace nn {

/**
 * @brief our utility for testing the mean-squared-error loss function.
 */
class BCE_Test : public LossTest<BinaryCrossEntropy> {

  float get_delta(float) const override {
    return 1e-3;
  }

public:

  /**
   * @brief constructor.
   */
  BCE_Test(size_t samples, const char name[])
    : LossTest(name, samples, 0.1f, 0.9f, 0.0005)
  {}

};

}