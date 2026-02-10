#pragma once

#include <fstream>
#include <stack> 
#include <runtime_assert>
#include <memory>
#include <cstdint>

#include "feedfwdnet/layer/base.hpp"
 
namespace nn {

class Parameters;

/**
 * @brief the multi-layer-perceptron is defined by a collection
 * of layers which are connected in series.
 */
struct MLP
{
  /**
   * @brief this class is responsible for performing forward and 
   *  backward propagation for training.
   */
  struct Propagator {

    // stack keeps track of the forward propagation path. this 
    // will be used for performing backward propagation.
    std::stack<std::unique_ptr<Layer::Propagator>> stack_;

    // a read-only reference to the multi-layer-perceptron 
    // performing the propagation.
    const MLP& mlp_;

  public:

    /**
     * @brief member function performs backward-propagation through the 
     *  multi-layer-perceptron. parameter gradients are computed as a result.
     * @param {dEdY} the upstream gradients.
     */
    Matrix backward(Matrix dEdY);

    /**
     * @brief member function performs forward-propagation through the 
     *  multi-layer-perceptron.
     * @param {X} the input to the forward propagation algorithm.
     */
    Matrix forward(Matrix X);

    /**
     * @brief constructor initializes the object with a read-only
     * reference to a multi-layer-perceptron.
     */
    Propagator(const MLP& mlp);

  };

private:

  // an array of pointers to all the layers.
  std::vector<std::unique_ptr<Layer>> layers_;

  // an array of pointers to all the linear layers.
  std::vector<Layer::Layer::Linear*> linear_;

public:

  /**
   * @brief the forward inference procedure through the multi-
   * layer-perceptron.
   * @param {X} the input to the forward inference algorithm.
   */
  Matrix operator()(Matrix X) const;

  /**
   * @brief saves the weights and biases of all the feed-forward
   * layers which make up the MLP to the specified file stream {ofs}.
   * @note file stream must be in binary mode.
   */
  void save(std::ofstream& ofs) const;

  /**
   * @brief loads the weights and biases of all the feed-forward
   * layers which make up the MLP from the specified file stream {ifs}.
   * @return true if the parameters where saved successfully, otherwise false.
   * @note file stream must be in binary mode.
   */
  bool load(std::ifstream& ifs);

  /**
   * @brief gets the number of input neurons of the neural-network.
   */
  size_t input_neurons() const;

  /**
   * @brief gets the number of output neurons of the neural-network.
   */
  size_t output_neurons() const;

  /**
   * @brief gets tha all trainable parameters of the 
   * neural-network. this is used by the optimization algorithms
   * for tuning the weights of the network model.
   */
  Parameters parameters() const;

  /**
   * @brief the copy assignment operator.
   */
  MLP& operator=(const MLP& mlp);

  /**
   * @brief inhibit the move assignment operation.
   */
  MLP& operator=(MLP&&) =delete;

  /**
   * @brief constructor initializes the neural-network with 
   * raw pointers to layers which will define the architecture
   * of the model.
   */
  template<class ...OtherLayers>
  MLP(Layer *first, OtherLayers&& ...rest)
   : layers_{}
   , linear_{}
  {
    for (auto& layer : std::vector<Layer*>{first, rest...}) {
      layers_.emplace_back(layer);
      Layer::Linear *linear = dynamic_cast<Layer::Linear*>(layer);
      if (linear!=nullptr) {
        RUNTIME_ASSERT(linear_.empty()||(linear_.back()->output_neurons_==linear->input_neurons_)
          , "ADJACENT FULLY-CONNECTED LAYERS OF THE MLP NOT ALIGNED");
        linear_.emplace_back(linear);
      }
    }
    RUNTIME_ASSERT(!linear_.empty(), "MLP MUST HAVE AT LEAST ONE FULLY-CONNECTED LAYER");
  }

  /**
   * @brief the copy constructor.
   */
  MLP(const MLP& mlp);

  /**
   * @brief inhibit the move constructor.
   */
  MLP(MLP&&) =delete;

};

} // namespace nn 