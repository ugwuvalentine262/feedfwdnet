#pragma once

#include "base.hpp"

namespace nn {

/**
 * @brief this class implements the leaky-ReLu activation function.
 */
struct LeakyReLU : public Layer {

  /**
   * @brief this class is responsible for performing forward and 
   *  backward propagation for training.
   */
  class Propagator : public Layer::Propagator {

    // a read-only reference to the leaky-ReLU layer
    // which will be performing the propagation.
    const LeakyReLU& relu_;

    // the output to the Leaky-ReLU function/layer.
    Matrix Y_;

  public:

    /**
     * @brief computes the gradient of the leaky-ReLU
     * function with respect to the input.
     */
    Matrix grad() const;
    
    /**
     * @brief member function performs backward-propagation through the 
     *  leaky-ReLU layer.
     * @param {dEdY} the upstream gradients.
     */
    Matrix backward(Matrix dEdY) override;

    /**
     * @brief member function performs forward-propagation through the 
     *  leaky-ReLU layer.
     * @param {X} the input to the function.
     */
    Matrix forward(Matrix X) override;

    /**
     * @brief constructor initializes the object with a read-only
     *  reference to a leaky-ReLU layer.
     */
    Propagator(const LeakyReLU& relu);

  };
  
  // the alpha parameter for controlling decay.
  const float alpha_;

public:

  /**
   * @brief gets a pointer to a propagator object referencing this object. this would
   * be used for performing the forward and backward passes during training.
   */
  std::unique_ptr<Layer::Propagator> propagator() const override;

  /**
   * @brief gets a duplicate of this Leaky-ReLU layer.
   */
  std::unique_ptr<Layer> duplicate() const override;
  
  /**
   * @brief forward inference through the leakyReLu function.
   * @param {X} the input to the function.
   */
  Matrix operator()(Matrix X) const override;

  /**
   * @brief constructor initializes the object with the alpha-parameter
   *  which controls decay.
   */
  LeakyReLU(float alpha=0.01);

};

} // namespace nn
