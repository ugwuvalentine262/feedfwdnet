#include <cmath>

#include "feedfwdnet/metric/loss/bce_with_logits.hpp"
#include "unit_test.hpp"

namespace nn {

/**
 * @brief our utility for testing the mean-squared-error loss function.
 */
class BCEWithLogits_Test : public LossTest<BCEWithLogits> {

public:

  /**
   * @brief constructor.
   */
  BCEWithLogits_Test(size_t samples, const char name[])
    : LossTest(name, samples, -5.0f, 5.0f, 0.0005)
  {}

};

}