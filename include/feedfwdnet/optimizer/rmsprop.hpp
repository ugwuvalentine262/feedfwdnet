#pragma once

#include "feedfwdnet/common/vector.hpp"
#include "base.hpp"

namespace nn {

/**
 * @brief the RMSprop speeds up the mini-batch learning by adapting the learning
 * rate based on the moving average of the magnitudes of the recent gradient.
 */
class RootMeanSquarePropagation : public Optimizer {

private:

  // this is the accumulated squared-gradient
  // parameter(s) of the optimization algorithm.
  Vector accgrad_;

  // the decay-rate hyper-parameter
  // of RMSprop.
  const float beta_;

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
   * @brief saves the state of the optimization
   * algorithm to the specified output-file-stream.
   * @note file stream must be in binary mode.
   */
  void save(std::ofstream& ofs) const override;

  /**
   * @brief this is the update step of the RMSprop optimization algorithm.
   * the parameters are updated with respect to the gradients.
   */
  void step() override;

  /**
   * @brief constructor initializes the algorithm with the parameters
   * to be optimized, as well as the hyper-parameters of the
   * optimization algorithm.
   */
  RootMeanSquarePropagation(const Parameters& params
                          , float alpha = 0.01
                          , float decay = 0.999
                          , float eps=1E-8);
};

using RMSprop = RootMeanSquarePropagation;

} // namespace nn

