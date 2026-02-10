#pragma once

#include "feedfwdnet/common/vector.hpp"
#include "base.hpp"

namespace nn {

/**
 * @brief the adaptive moment estimation (adam) optimization 
 * algorithm is an optimizer that combines the power of the momentum and
 * the root-mean-square-propagation (RMSprop) optimizers.
 */
class AdaptiveMomentEstimation : public Optimizer {

private:

  // the decay-rate parameters of the
  // optimization algorithm.
  Vector momentum_, velocity_;

  // utilities for computing std::pow easily for
  // both gamma and beta.
  float beta_pow_, gamma_pow_;

  // the decay-rate hyper-parameters of the
  // Adam optimizer.
  const float beta_, gamma_;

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
   * @brief saves the state of the ADAM optimization
   * algorithm to the specified output-file-stream.
   * @note file stream must be in binary mode.
   */
  void save(std::ofstream& ofs) const override;

  /**
   * @brief this is the update step of the ADAM optimization algorithm.
   * the parameters are updated with respect to the gradients.
   */
  void step() override;

  /**
   * @brief constructor initializes the algorithm with the parameters
   * to be optimized, as well as the hyper-parameters of the
   * optimization algorithm.
   */
  AdaptiveMomentEstimation(const Parameters& params
                         , float alpha =0.001
                         , float decay1 =0.9
                         , float decay2 =0.999
                         , float eps =1E-8);

};

using Adam = AdaptiveMomentEstimation;

} // namespace nn
