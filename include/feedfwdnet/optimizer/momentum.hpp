#pragma once

#include "feedfwdnet/common/vector.hpp"
#include "base.hpp"

namespace nn {

/**
 * @brief the momentum optimization algorithm was invented to reduce the
 * high variance of the stochastic gradient-descent. this incorporates gradients from 
 * the previous update step to speed up learning.
 */
class Momentum : public Optimizer
{

private:

  // the velocity parameter; exponentially weighted
  // moving average of gradients.
  Vector velocity_;

  // the momentum hyper-parameter.
  const float mu_;

public:

  /** 
   * @brief loads the state of the optimization
   * algorithm from the specified input-file-stream.
   * @return true if the operation was successful, otherwise false.
   * @note file stream must be in binary mode.
   */
  bool load(std::ifstream& ifs) override;

  /** 
   * @brief saves the state of the optimization
   * algorithm to the specified output-file-stream.
   * @note file stream must be in binary mode.
   */
  void save(std::ofstream& ofs) const override;

  /**
   * @brief this is the update step of the momentum optimization algorithm.
   * the parameters are updated with respect to the gradients.
   */
  void step() override;

  /**
   * @brief constructor initializes the algorithm with the parameters
   * to be optimized, as well as the hyper-parameters of the
   * optimization algorithm.
   */
  Momentum(const Parameters& params, float alpha=0.01, float mu=0.9);

};

} // namespace nn
