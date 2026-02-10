#pragma once

#include <simd>

#include "../base.hpp"

namespace nn {

/**
 * @brief this is the base class from which all loss functions
 * integrated with the feed-forward-network is derived from.
 */
struct Loss : public Metric {

  static constexpr float eps = 1E-8F;

protected:

  // the output of the neural network
  Matrix z_; 

  // this is the corresponding target 
  Matrix y_;  

public:

  /**
   * @brief this member function is meant to compute the 
   * gradient of the error with respect to the network output that
   * was used by the calculate member function.
   */
  virtual Matrix grad() const =0;

  /**
   * @brief this is meant to compute the error matrix of the prediction {z}
   * with respect to the target {y}.
   */
  virtual Matrix operator()(const Matrix& z, const Matrix& y) const =0;

  /** 
   * @brief computes and accumulates the loss of the prediction with
   * respect to the target. 
   * @return the magnitude of this error.
   * @note this function must be called at least once before calling the
   * average() or grad() member functions.
   */
  float calculate(const Matrix& z, const Matrix& y) override {

    z_=z, y_=y;
    return Metric::calculate(z_, y_);
  }

  /**
   * @brief this function gets the error of the 
   * prediction with respect to the target. 
   * @note this function does not store any info necessary 
   * for computing gradients wrt network output.
   */
  float magnitude(const Matrix& z, const Matrix& y) const override {

    auto err_matrix = this->operator()(z, y);
    auto result=0.0f;
    auto i=0ull;

  #if defined(USE_SIMD)
    simd_vector r = simd_setzero_ps();
    simd_for(i, z.size()) {
      simd_vector a = simd_load_ps(&err_matrix[i]);
      r = simd_add_ps(a, r);
    }
    result = simd_accumulate_ps(r);
  #endif 
    for (; i<z.size(); i++) {
      result += err_matrix[i];
    }
    return result/z.rows(); // average over batch-size
  }

};

} // namespace nn

