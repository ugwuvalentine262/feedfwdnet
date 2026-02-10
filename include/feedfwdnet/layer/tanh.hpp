#pragma once

#include "base.hpp"

namespace nn {

/**
 * @brief the hyperbolic-tangent (tanh) activation function is similar to the logistic
 * function, but it is defined by the range [1, -1]. ths function also suffers
 * from the vanishing gradient problem just like the sigmoid function.  
 */ 
struct TanH : public Layer {

  /**
   * @brief this class is responsible for performing forward and 
   *  backward propagation for training.
   */
  class Propagator : public Layer::Propagator {

    // a read-only reference to the hyperbolic tangent layer
    // which will be performing the propagation.
    const TanH& tanh_;

    // the output to the hyperbolic tangent function/layer.
    Matrix Y_;

  public:

    /**
     * @brief computes the gradient of the hyperbolic tangent
     * function with respect to the input.
     */
    Matrix grad() const;

    /**
     * @brief member function performs backward-propagation through
     *  the hyperbolic tangent layer.
     * @param {dEdY} the upstream gradients.
     */
    Matrix backward(Matrix dEdY) override;

    /**
     * @brief member function performs forward-propagation through 
     *  the hyperbolic tangent layer.
     * @param {X} the input to the function.
     */
    Matrix forward(Matrix X) override;

    /**
     * @brief constructor initializes the object with a read-only
     *  reference to a hyperbolic tangent layer.
     */
    Propagator(const TanH& _tanh);

  };

public:

  /**
   * @brief gets a pointer to a propagator object referencing this object. this would
   * be used for performing the forward and backward passes during training.
   */
  std::unique_ptr<Layer::Propagator> propagator() const override;

  /**
   * @brief gets a duplicate of this hyperbolic tangent layer.
   */
  std::unique_ptr<Layer> duplicate() const override;
  
  /**
   * @brief forward inference through the hyperbolic tangent function.
   * @param {X} the input to the function.
   */
  Matrix operator()(Matrix input) const override;

};

} // namespace nn
