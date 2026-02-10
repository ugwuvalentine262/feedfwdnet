#pragma once

#include "base.hpp"

namespace nn {

/**
 * @brief the sigmoid activation function squashes it's input to the
 * range [0, 1]. it is also known as the logistic activation function, which is
 * known for it's s-shaped curve.
 */
struct Sigmoid : public Layer {

  /**
   * @brief this class is responsible for performing forward and 
   *  backward propagation for training.
   */
  class Propagator : public Layer::Propagator {

    // a read-only reference to the sigmoid layer
    // which will be performing the propagation.
    const Sigmoid& sigma_;

    // the output to the sigmoid function/layer.
    Matrix Y_;

  public:

    /**
     * @brief computes the gradient of the sigmoid
     * function with respect to the input.
     */
    Matrix grad() const;
    
    /**
     * @brief member function performs backward-propagation through
     *  the sigmoid layer.
     * @param {dEdY} the upstream gradients.
     */
    Matrix backward(Matrix dEdY) override;

    /**
     * @brief member function performs forward-propagation through 
     *  the sigmoid layer.
     * @param {X} the input to the function.
     */
    Matrix forward(Matrix X) override;

    /**
     * @brief constructor initializes the object with a read-only
     *  reference to a sigmoid layer.
     */
    Propagator(const Sigmoid& sigma);

  };

public:

  /**
   * @brief gets a pointer to a propagator object referencing this object. this would
   * be used for performing the forward and backward passes during training.
   */
  std::unique_ptr<Layer::Propagator> propagator() const override;

  /**
   * @brief gets a duplicate of this sigmoid layer.
   */
  std::unique_ptr<Layer> duplicate() const override;
  
  /**
   * @brief forward inference through the sigmoid function.
   * @param {X} the input to the function.
   */
  Matrix operator()(Matrix X) const override;

};

} // namespace nn
