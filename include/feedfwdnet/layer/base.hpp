#pragma once

#include <cstdint>
#include <memory>
#include <runtime_assert>

#include "feedfwdnet/common/matrix.hpp"

namespace nn {

struct Layer
{
  /**
   * @brief an abstract class which is used by layers for performing 
   *  forward and backward propagation during training.
   */
  struct Propagator {

    /**
     * @brief member function is meant to perform backward propagation.
     * @param {dEdY} the upstream gradients.
     */
    virtual Matrix backward(Matrix dEdY) =0;

    /**
     * @brief member function is meant to perform forward propagation during training.
     * @param {X} the input to the function.
     */
    virtual Matrix forward(Matrix X) =0;

  };

  struct Linear;

public:

  /**
   * @brief virtual destructor for runtime polymorphism.
   */
  virtual ~Layer() 
  {
  }

  /**
   * @brief this is meant to get a pointer to a propagator object 
   * referencing this layer.
   */
  virtual std::unique_ptr<Layer::Propagator> propagator() const=0;

  /**
   * @brief this member function is meant to get a duplicate of the layer.
   */
  virtual std::unique_ptr<Layer> duplicate() const =0;
  
  /**
   * @brief member function is meant to perform forward inference through the layer.
   * @param {X} the input to the function.
   */
  virtual Matrix operator()(Matrix X) const =0;

};

class Parameters;

/**
 * @brief this class implements the fully-connected layer of the 
 *  multi-layer-perceptron. it consists mainly of the weight matrix and 
 * the bias vector.
 */
struct Layer::Linear : public Layer {

  // the number of output neurons
  const size_t output_neurons_;

  // the number of input neurons
  const size_t input_neurons_;

public:

  /**
   * @brief member function loads the values of the parameters of the 
   * layer from the specified file.
   * @param {ifs} a reference to an input file stream where the values
   * of the parameters will be loaded from.
   * @note file stream must be in binary mode.
   */
  virtual bool load(std::ifstream& ifs)=0;

  /**
   * @brief member function saves the parameters of the linear layer
   * to the specified output file.
   * @param {ofs} the output file stream that the values of the 
   * parameters will be written to.
   * @note file stream must be in binary mode.
   */
  virtual void save(std::ofstream& ofs) const =0;
  
  /**
   * @brief gets the weights and biases of the linear layer.
   * this will be used by the optimizers for the parameters update.
   */
  virtual Parameters parameters() const=0;

  /**
   * @brief constructor sets the input and output dimension of 
   *  the linear layer.
   */
  Linear(size_t input_neurons, size_t output_neurons)
    : output_neurons_(output_neurons)
    , input_neurons_(input_neurons)
  {
    RUNTIME_ASSERT(output_neurons!=0, "OUTPUT-NEURONS OF LAYER MUST BE NON-ZERO");
    RUNTIME_ASSERT(input_neurons >=2, "INPUT-NEURONS OF LAYER MUST BE GREATER THAN ONE");
  }

  /**
   * @brief the copy constructor.
   */
  Linear(const Linear& linear)
    : output_neurons_(linear.output_neurons_)
    , input_neurons_(linear.input_neurons_)
  {}

};

} // namespace nn

