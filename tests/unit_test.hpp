#pragma once

#include <random>
#include <iostream>
#include <cmath>
#include <string>

#include "feedfwdnet/common/matrix.hpp"

namespace nn {

/**
 * @brief this class implements the base class for all unit-tests.
 */
struct UnitTest {

protected:

  const std::string name_;
  const std::size_t samples_;
  const float err_limit_;

  std::random_device rd_;
  std::mt19937 rand_;
  std::uniform_int_distribution<size_t> g1_;
  std::uniform_real_distribution<float> g2_;

protected:

  virtual Matrix generate_x(size_t batch, size_t dim) {
    Matrix result(batch, dim);
    for (auto& r : result) {
      r=g2_(rand_);
    }
    return result;
  }

  virtual Matrix generate_y(size_t batch, size_t dim) {
    Matrix result(batch, dim);
    for (auto& r : result) {
      r=g2_(rand_);
    }
    return result;
  }

  virtual float get_delta(float p) const {
    return 5e-3 * std::max(1.0f, std::fabs(p));
  }

  virtual bool numerically_equal(float analytical_grad, float numerical_grad) const {
    auto rel_err = std::fabs(numerical_grad - analytical_grad) 
            / std::max(std::max(1.0f, std::fabs(numerical_grad)), std::fabs(analytical_grad));
    return rel_err<err_limit_;
  }

  virtual bool okay(float, float) const {
    return true;
  }

  virtual int operator()()=0;

  UnitTest(const char name[], size_t samples, float lo, float hi, float err_limit)
    : name_(name)
    , samples_(samples)
    , err_limit_(err_limit)
    , rand_(rd_())
    , g1_(1, 20)
    , g2_(lo, hi)
  {}

};

/**
 * @brief this class implements the base class of 
 * unit test for loss functions.
 */
template<class Loss>
class LossTest : public UnitTest {

  Loss loss_;

private:
  
  bool test_numerical(const Matrix& analytic_grad, Matrix& X, const Matrix& Y) const {

    for (auto i=0ull; i<X.size(); i++) {

      auto& x = X[i];

      if (!okay(Y[i], x)) { continue; }

      auto ep = get_delta(x);

      x += ep;
      auto y_plus = loss_.magnitude(X, Y);
      x -= ep * 2;
      auto y_minus = loss_.magnitude(X, Y);
      x += ep;

      auto k = (y_plus - y_minus) / (2 * ep);

      if (!numerically_equal(analytic_grad[i], k)) { 
        return false; 
      }
    }
    return true;
  }

public:

  int operator()() override {

    std::cout << " Testing the "
              << name_
              << " loss function on "
              << samples_
              << " randomly generated samples using central difference gradient check.\n"
              << " Samples will be randomly generated from the uniform distribution ["
              << g2_.min()
              << ", "
              << g2_.max() 
              << "].\n Samples will be initialized with random batch-size and dimension from the uniform distribution ["
              << g1_.min()
              << ", "
              << g1_.max() 
              << "].\n Relative error limit for the numerical gradient is "
              << err_limit_ 
              << "\n";

    auto success = 0;

    for (auto i=0ull; i < samples_; i++) {

      const auto batch_size = g1_(rand_);
      const auto dimension = g1_(rand_);

      auto Y = generate_y(batch_size, dimension);
      auto X = generate_x(batch_size, dimension);

      loss_.calculate(X, Y);

      const auto dEdX = loss_.grad();

      if (test_numerical(dEdX, X, Y)) 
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

  LossTest(const char name[]
      , size_t samples
      , float lo
      , float hi
      , float err_limit)
    : UnitTest(name, samples, lo, hi, err_limit)
  {}

};

/**
 * @brief this class implements the base class of 
 * unit test for activation functions.
 */
template<class ActivationFunction, class LossFunction>
class ActivationTest : public UnitTest {

  ActivationFunction af_;
  LossFunction lf_;
  typename ActivationFunction::Propagator afp_;
  const std::string loss_name_;

private:

  bool test_numerical(const Matrix& analytical_grad, Matrix& X, const Matrix& Y) const {

    for (auto i=0ull; i< X.size(); i++) {
      
      auto& x = X[i];

      if (!okay(Y[i], x)) { continue; }

      auto ep = get_delta(x);
      x += ep;
      auto y_plus = lf_.magnitude(af_(X), Y);
      x -= ep * 2;
      auto y_minus = lf_.magnitude(af_(X), Y);
      x += ep;

      auto k = (y_plus - y_minus) / (2 * ep);

      if (!numerically_equal(analytical_grad[i], k)) {
        return false;
      }
    }
    return true;
  }

public:

  int operator()() override {

    std::cout << " Testing the "
              << name_ 
              << " activation function coupled with the "
              << loss_name_
              << " loss function \n on "
              << samples_
              << " randomly generated samples using central difference gradient check.\n"
              << " Samples will be randomly generated from the uniform distribution ["
              << g2_.min()
              << ", "
              << g2_.max() 
              << "].\n Samples will be initialized with random batch-size and dimension from the uniform distribution ["
              << g1_.min()
              << ", "
              << g1_.max() 
              << "].\n Relative error limit for the numerical gradient is "
              << err_limit_ 
              << "\n";

    auto success=0;

    for (auto i=0ull; i < samples_; i++) {

      const auto batch_size = g1_(rand_);
      const auto dimension = g1_(rand_);

      auto Y = generate_y(batch_size, dimension);
      auto X = generate_x(batch_size, dimension);

      lf_.calculate(afp_.forward(X), Y);

      const auto dEdX = afp_.backward(lf_.grad());

      if (test_numerical(dEdX, X, Y)) {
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

  ActivationTest(const char name[]
    , const char loss_name[]
    , size_t samples
    , float lo
    , float hi
    , float err_limit)
    : UnitTest(name, samples, lo, hi, err_limit)
    , af_()
    , lf_()
    , afp_(af_)
    , loss_name_(loss_name)
  {}

};

} // namespace nn

