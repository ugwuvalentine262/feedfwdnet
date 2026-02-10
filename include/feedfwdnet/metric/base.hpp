#pragma once

#include <runtime_assert>
#include <cstdint>

#include "feedfwdnet/common/matrix.hpp"

namespace nn {

/**
 * @brief this abstract class implements our utility for evaluating
 * neural network models. it is the base class of all loss functions
 * and metrics.
 */
class Metric
{
  // accumulated number of samples.
  size_t samples_=0;  

  // accumulated error 
  float error_ =0.0f;

public:

  /** 
   * @brief computes and accumulates the loss of the prediction with
   * respect to the target.
   * @return the magnitude of this error.
   * @note this function must be called at least once before calling the
   * average() member function.
   */
  virtual float calculate(const Matrix& z, const Matrix& y) {

    RUNTIME_ASSERT(z.cols()==y.cols(), "DIMENSIONS MISMATCH.");
    RUNTIME_ASSERT(z.rows()==y.rows(), "DIMENSIONS MISMATCH.");

    auto error = magnitude(z, y); // compute error

    error_ += error * z.rows();
    samples_ += z.rows();

    return error;
  }

  /** 
   * @brief gets the accumulated loss.
   * @note calling this function without first calling
   * calculate(y_pred, y_true) will lead to division
   * by zero.
   */
  float average() const {
    return error_/samples_;
  }

  /** 
   * @brief resets the accumulated loss.
   * @note after calling this method, then calculate(y_pred, y_true)
   * must be called at least once before calling the average()
   * member function. otherwise this can lead to division-by-zero.
   */
  void reset() {
    error_=0.0, samples_=0;
  }

  /**
   * @brief this function is meant to get the error of the 
   * prediction with respect to the target. 
   */
  virtual float magnitude(const Matrix& z, const Matrix& y) const =0;

};

} // namespace nn



