#pragma once


#include "base.hpp"

namespace nn {

/**
 * @brief this class implements the ReLu activation function.
 */
struct ReLU : public Layer {

  /**
   * @brief this class is responsible for performing forward and 
   *  backward propagation for training.
   */
  class Propagator : public Layer::Propagator {

    // a read-only reference to the Relu layer
    // which will be performing the propagation.
    const ReLU& relu_;

    // the output to the ReLu function/layer.
    Matrix Y_;

  public:

    /**
     * @brief computes the gradient of the ReLU
     * function with respect to the input.
     */
    Matrix grad() const;
    
    /**
     * @brief member function performs backward-propagation through
     *  the Relu layer.
     * @param {dEdY} the upstream gradients.
     */
    Matrix backward(Matrix dEdY) override;

    /**
     * @brief member function performs forward-propagation through 
     *  the Relu layer.
     * @param {X} the input to the function.
     */
    Matrix forward(Matrix X) override;

    /**
     * @brief constructor initializes the object with a read-only
     *  reference to a Relu layer.
     */
    Propagator(const ReLU& relu);

  };

public:

  /**
   * @brief gets a pointer to a propagator object referencing this object. this would
   * be used for performing the forward and backward passes during training.
   */
  std::unique_ptr<Layer::Propagator> propagator() const override;

  /**
   * @brief gets a duplicate of this ReLU layer.
   */
  std::unique_ptr<Layer> duplicate() const override;
  
  /**
   * @brief forward inference through the ReLU function.
   * @param {X} the input to the function.
   */
  Matrix operator()(Matrix X) const override;
  
};

} // namespace nn
