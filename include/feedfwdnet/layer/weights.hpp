#pragma once

#include "base.hpp"
#include "feedfwdnet/weight_init/base.hpp"

namespace nn {
  
/**
 * @brief this class implements the weights matrix of the
 * fully-connected/dense layer of the MLP.
 */
struct Weights : public Layer::Linear {

  /**
   * @brief this class is responsible for performing forward and 
   *  backward propagation for training.
   */
  class Propagator : public Layer::Propagator {
    // a read-only reference to the weight matrix which
    // would be performing the propagation.
    const Weights& weights_;

    // the input matrix.
    Matrix X_;

    // the transpose of the weight matrix.
    Vector WT_;

  public:
    /**
     * @brief member function performs backward-propagation through 
     *  the weight matrix.
     * @param {dEdY} the upstream gradients.
     */
    Matrix backward(Matrix dEdY) override;

    /**
     * @brief member function performs forward-propagation through
     *  the weight matrix.
     * @param {X} the input to the function.
     */
    Matrix forward(Matrix X) override;

    /**
     * @brief constructor initializes the object with a read-only
     * reference to the weight matrix.
     */
    Propagator(const Weights& weights);

  };

  friend class Dense_Test;
private:

  // the weight matrix; a vector expressed
  // in column-major order.
  Vector& W_;

public:

  /**
   * @brief gets a read-only reference to the vector 
   * representing the weight matrix.
   */
  const Vector& data() const;

  /**
   * @brief gets a pointer to a propagator object referencing this object. this would
   * be used for performing the forward and backward passes during training.
   */
  std::unique_ptr<Layer::Propagator> propagator() const override;

  /**
   * @brief gets a duplicate of this weight matrix.
   */
  std::unique_ptr<Layer> duplicate() const override;
  
  /**
   * @brief forward inference through the weight matrix.
   * @param {X} the input to the function.
   */
  Matrix operator()(Matrix X) const override;

  /**
   * @brief member function loads the values of the parameters of the 
   * layer from the specified file.
   * @param {ifs} a reference to an input file stream where the values
   * of the parameters will be loaded from.
   * @note file stream must be in binary mode.
   */
  bool load(std::ifstream& ifs) override;

  /**
   * @brief member function saves the parameters of the linear layer
   * to the specified output file.
   * @param {ofs} the output file stream that the values of the 
   * parameters will be written to.
   * @note file stream must be in binary mode.
   */
  void save(std::ofstream& ofs) const override;
  
  /**
   * @brief gets the weights and biases of the linear layer.
   * this will be used by the optimizers for the parameters update.
   */
  Parameters parameters() const override;

  /**
   * @brief class destructor.
   */
  ~Weights();

  /**
   * @brief constructor initializes the dense layer with the 
   * number of input and output neurons respectively.
   */
  Weights(std::size_t input_neurons, std::size_t output_neurons);

  /**
   * @brief constructor initializes the dense layer with the 
   * number of input and output neurons respectively. as well as 
   * the weight initializer to be used for initializing the weight matrix.
   */
  Weights(std::size_t input_neurons, std::size_t output_neurons, const WeightInit& wi);

  /**
   * @brief copy constructor.
   */
  Weights(const Weights& weights);

};

}