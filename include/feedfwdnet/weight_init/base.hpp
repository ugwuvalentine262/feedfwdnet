#pragma once

#include <random>

#include "feedfwdnet/common/vector.hpp"

namespace nn {

/**
 * @brief this is the base class for the weight initialization
 * algorithms implemented.
 */
class WeightInit {

protected:

  mutable std::random_device rd_;
  mutable std::mt19937 rand_;

  /**
   * @brief this member function is meant to yield 
   * a scalar value.
   */
  virtual float operator()() const =0;

public:

  /**
   * @brief this function is meant to initialize 
   * the random number generator with respect to the number 
   * of input neurons and output neurons.
   */
  virtual const WeightInit& operator()(int, int) const {
    return *this;
  }

  /**
   * @brief operator initializes the values of the vector with random
   * numbers sampled from an unknown distribution.
   */
  void operator()(Vector& vector) const {
    for (auto& v : vector) {
      v = this->operator()();
    }
  }

  /**
   * @brief the class constructor.
   */
  WeightInit() 
    : rand_(rd_())
  {}
  
};

} // namespace nn
