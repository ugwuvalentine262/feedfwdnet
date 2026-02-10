#include <cmath>
#include <cstdint>
#include <random>

#include "feedfwdnet/common/params.hpp"
#include "feedfwdnet/layer/dense.hpp"
#include "feedfwdnet/metric/loss/huber.hpp"
#include "unit_test.hpp"

namespace nn {

/**
 * @brief our utility for testing the dense layer.
 */
class Dense_Test : public UnitTest {

  std::uniform_int_distribution<size_t> gi_, go_;

  Huber loss_;

private:
  
  template<typename IndependetVariable>
  bool test_numerical(const Vector& analytic_grad, const Dense& dense, const Matrix& X, const Matrix& Y, IndependetVariable& var) const {

    for (auto i=0ull; i<var.size(); i++) {
      
      auto& v = var[i];
      auto ep = get_delta(v);

      v += ep;
      auto y_plus = loss_.magnitude(dense(X), Y);
      v -= ep * 2;
      auto y_minus = loss_.magnitude(dense(X), Y);
      v += ep;

      auto k = (y_plus - y_minus) / (2 * ep);
      
      if (!numerically_equal(analytic_grad[i], k)) {
        return false;
      }
    }
    return true;
  }

public:

  int operator()() override {

    auto success=0;

    std::cout << " Testing the Dense layer coupled with the Huber loss function\n on " 
              << samples_
              << " randomly generated samples using the central difference gradient check. "
              << "\n Samples will be randomly generated from the uniform distribution ["
              << g2_.min()
              << ", "
              << g2_.max() 
              << "].\n Samples will be initialized with random batch-sizes from the uniform distribution ["
              << g1_.min()
              << ", "
              << g1_.max() 
              << "].\n Relative error limit for the numerical gradient is "
              << err_limit_ 
              << "\n The weight matrices will be initialized with dimensions generated from a uniform distribution."
              << "\n The Huber loss will be differentiated with respect to 3 variables; weight, bias and input.\n";

    for (auto i=0ull; i < samples_; i++) {

      const auto input_dim = gi_(rand_);
      const auto output_dim = go_(rand_);
      const auto batch_size = g1_(rand_); 

      auto X = generate_x(batch_size, input_dim);
      auto Y = generate_y(batch_size, output_dim);

      Dense dense(input_dim, output_dim);
      Dense::Propagator prop(dense);
    
      auto& W = dense.W_.W_;
      auto& b = dense.b_;

      loss_.calculate(prop.forward(X), Y);

      const auto  dEdX = prop.backward(loss_.grad()).data();
      const auto& dEdW = Parameters::grad(W);
      const auto& dEdb = Parameters::grad(b);

      if (   test_numerical(dEdX, dense, X, Y, X) 
          && test_numerical(dEdW, dense, X, Y, W) 
          && test_numerical(dEdb, dense, X, Y, b)
        ) 
      {
        success++; 
      }
    }

    std::cout << " " 
              << success 
              << " out of " 
              << samples_
              << " test samples were passed successfully!\n\n";

    return success;
  }

  /**
   * @brief constructor.
   */
  Dense_Test(size_t samples, const char name[])
    : UnitTest(name, samples, -2.0f, 2.0f, 0.005f)
    , gi_(2, 20)
    , go_(1, 20)
  {}

};

}