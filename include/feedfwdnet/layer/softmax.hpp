#pragma once

#include "base.hpp"

namespace nn {

/**
 * @brief the softmax activation is a special type of fuction which is used
 * in the output of neural-networks. the function outputs a normalized version
 * of it's input such that their sum equals one.
 */
struct Softmax : public Layer {

  /**
   * @brief this class is responsible for performing forward and 
   *  backward propagation for training.
   */
  class Propagator : public Layer::Propagator {

    // a read-only reference to the softmax layer
    // which will be performing the propagation.
    const Softmax& softmax_;

    // the output to the softmax function/layer.
    Matrix Y_;

  public:

    /**
     * @brief member function performs backward-propagation through
     *  the softmax layer.
     * @param {dEdY} the upstream gradients.
     */
    Matrix backward(Matrix dEdY) override;

    /**
     * @brief member function performs forward-propagation through 
     *  the softmax layer.
     * @param {X} the input to the function.
     */
    Matrix forward(Matrix X) override;

    /**
     * @brief constructor initializes the object with a read-only
     *  reference to a softmax layer.
     */
    Propagator(const Softmax& softmax);

  };

public:

  /**
   * @brief gets a pointer to a propagator object referencing this object. this would
   * be used for performing the forward and backward passes during training.
   */
  std::unique_ptr<Layer::Propagator> propagator() const override;

  /**
   * @brief gets a duplicate of this softmax layer.
   */
  std::unique_ptr<Layer> duplicate() const override;
  
  /**
   * @brief forward inference through the softmax function.
   * @param {X} the input to the function.
   */
  Matrix operator()(Matrix X) const override;

};

} // namespace nn

