#include "unit_test.hpp"

#include "feedfwdnet/layer/tanh.hpp"
#include "feedfwdnet/metric/loss/mean_squared_error.hpp"

namespace nn {

/**
 * @brief this class implements a test utility for the tanh activation 
 * function, coupled with the mean-squared-error loss function.
 */
class TanH_Test : public ActivationTest<TanH, MSE> {

public:

  /**
   * @brief constructor
   */
  TanH_Test(size_t samples, const char name[]) 
    : ActivationTest(name, "MSE", samples, -6.0f, 6.0f, 0.0005f)
  {}

};

}