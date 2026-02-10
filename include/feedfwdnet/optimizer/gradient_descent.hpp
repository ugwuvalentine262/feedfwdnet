#pragma once

#include "base.hpp"

namespace nn {

/**
 * @brief this class implements the gradient descent optimization
 * algorithm which updates parameters just with the learning-rate
 * and computed gradients.
 */
class GradientDescent : public Optimizer {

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
   * @brief this is the update step of the gradient
   * descent optimization algorithm. the parameters are updated 
   * with respect to the learning-rate and gradients only.
   */
  void step() override;

  /**
   * @brief constructor
   * @param {params} the tuneable parameters to be optimized.
   * @param {alpha} the learning-rate.
   */
  GradientDescent(const Parameters& params, float alpha=0.01);
  
};

} // namespace nn
