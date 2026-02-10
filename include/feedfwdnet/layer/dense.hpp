#pragma once

#include "feedfwdnet/weight_init/base.hpp"
#include "base.hpp"
#include "weights.hpp"

namespace nn {
  
/**
 * @brief this layer merges both the weight matrix
 * and the bias vector to form a single unit.
 */
struct Dense : public Layer::Linear {

  /**
   * @brief our utility for performing forward and backward 
   * propagation during training.
   */
  class Propagator : public Layer::Propagator {
    const Dense& dense_;
    Weights::Propagator Wp_;
  public:
    /**
     * @brief performs backward propagation through the dense layer.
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
    Propagator(const Dense& dense);
    
  };
  
  friend class Dense_Test;
private:
  Weights W_; // the weight matrix
  Vector& b_; // the bias vector

private:
  /**
   * @brief this member function adds the bias vector to the 
   * given input matrix.
   */
  Matrix add_bias(Matrix Wx) const;

public:
  
  /**
   * @brief gets a pointer to a propagator object referencing this object. this would
   * be used for performing the forward and backward passes during training.
   */
  std::unique_ptr<Layer::Propagator> propagator() const override;

  /**
   * @brief gets a duplicate of this dense layer.
   */
  std::unique_ptr<Layer> duplicate() const override;
  
  /**
   * @brief forward inference through the dense layer.
   * @param {X} the input to the function.
   */
  Matrix operator()(Matrix X) const override;

  /**
   * @brief member function loads the values of the parameters of the 
   * layer from the specified file.
   * @param {ifs} a reference to an input file stream where the values
   * of the parameters will be loaded from.
   */
  bool load(std::ifstream& ifs) override;

  /**
   * @brief member function saves the parameters of the linear layer
   * to the specified output file.
   * @param {ofs} the output file stream that the values of the 
   * parameters will be written to.
   */
  void save(std::ofstream& ofs) const override;
  
  /**
   * @brief gets a read-only reference to the weight
   * matrix of the dense layer.
   */
  const Vector& weights() const;

  /**
   * @brief gets a read-only reference to the bias
   * vector of the dense layer.
   */
  const Vector& biases() const;

  /**
   * @brief gets the weights and biases of the linear layer.
   * this will be used by the optimizers for the parameters update.
   */
  Parameters parameters() const override;

  /**
   * @brief class destructor.
   */
  ~Dense();

  /**
   * @brief copy constructor.
   */
  Dense(const Dense& dense);

  /**
   * @brief constructor initializes the dense layer with the 
   * number of input and output neurons respectively.
   */
  Dense(size_t input_neurons, size_t output_neurons);

  /**
   * @brief constructor initializes the dense layer with the 
   * number of input and output neurons respectively. as well as 
   * the weight initializer to be used for initializing the weight matrix.
   */
  Dense(size_t input_neurons, size_t output_neurons, const WeightInit& wi);

};

}