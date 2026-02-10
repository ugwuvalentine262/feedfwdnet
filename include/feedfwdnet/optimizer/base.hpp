#pragma once

#include "feedfwdnet/common/vector.hpp"
#include "feedfwdnet/common/params.hpp"

namespace nn {

/**
 * @brief this is the base class for the optimization algorithms
 * used for optimizing the parameters of the neural network.
 */
class Optimizer {

protected:

  // these are the parameters to
  // be optimized.
  Parameters::Elements params_;

public:

  // the total number of parameters 
  // to be optimized.
  const size_t count_;

  // the learning-rate parameter.
  const float alpha_;

public:

  /**
   * @brief this function is meant to load the training state 
   * of the optimization algorithm from the specified input-file-stream.
   * @return true if the operation was successful, otherwise false.
   * @note file stream must be in binary mode.
   */
  virtual bool load(std::ifstream&) =0;
  
  /**
   * @brief this function is meant to save the training state 
   * of the optimization algorithm to the specified output-file-stream.
   * @note file stream must be in binary mode.
   */
  virtual void save(std::ofstream&) const =0;

  /**
   * @brief this function is meant to updates the parameters
   * of the model with respect to the already computed gradients.
   */
  virtual void step() =0;

  /**
   * @brief this member function zeros all gradients.
   */
  void zero_grad()
  {
    for (auto& e : params_) {
      e.zero_grad();
    }
  }

  /**
   * @brief constructor initializes the optimization algorithm
   * with the tuneable parameters and the learning-rate.
   */
  Optimizer(const Parameters& params, float alpha)
    : params_(params.elements())
    , count_(params.count())
    , alpha_(alpha)
  {}

  /**
   * constructor must always be initialized with parameters.
   */
  Optimizer(const Optimizer&) =delete;

  /**
   * @brief constructor must always be initialized.
   */
  Optimizer() =delete;

};

} // namespace nn
