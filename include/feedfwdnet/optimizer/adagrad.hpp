#pragma once

#include "feedfwdnet/common/vector.hpp"
#include "base.hpp"

namespace nn {

/**
 * @brief the adaptive-gradient optimization algorithm is an improvement
 * over the momentum optimizer, which varies the learning-rate based on
 * the sum of the squared gradients up to the current iteration.
 */
class AdaptiveGradient : public Optimizer
{

private:

  // the accumulated-gradient parameter of the
  // adaptive-gradient optimization algorithm.
  Vector accgrad_;

  // a very small positive real number
  // (ideally zero), which ensures numerical
  // stability.
  const float eps_;

public:

  /** 
   * @brief loads the state of the optimization
   * algorithm from the specified input-file-stream.
   * @return true if the operation was successful, otherwise false.
   * @note file stream must be in binary mode.
   */
  bool load(std::ifstream& ifs) override;

  /** 
   * @brief saves the state of the ADAGRAD optimization
   * algorithm to the specified output-file-stream.
   * @note file stream must be in binary mode.
   */
  void save(std::ofstream& ofs) const override;

  /**
   * @brief this is the update step of the ADAGRAD optimization algorithm.
   * the parameters are updated with respect to the gradients.
   */
  void step() override;

  /**
   * @brief constructor
   * @param {params} the tuneable parameters to be optimized.
   * @param {alpha} the learning-rate.
   * @param {eps} epsilon; ideally zero.
   */
  AdaptiveGradient(const Parameters& params, float alpha=0.01, float eps=1e-8);
  
};

using Adagrad = AdaptiveGradient;

} // namespace nn
