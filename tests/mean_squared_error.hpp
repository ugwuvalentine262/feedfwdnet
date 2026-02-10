#include <cmath>

#include "feedfwdnet/metric/loss/mean_squared_error.hpp"
#include "unit_test.hpp"

namespace nn {

/**
 * @brief our utility for testing the mean-squared-error loss function.
 */
class MSE_Test : public LossTest<MeanSquaredError> {

public:

  /**
   * @brief constructor.
   */
  MSE_Test(size_t samples, const char name[])
    : LossTest(name, samples, -1.0f, 1.0f, 0.0001)
  {}

};

}