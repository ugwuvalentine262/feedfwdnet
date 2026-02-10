#include "feedfwdnet/layer/base.hpp"
#include "feedfwdnet/mlp.hpp"
#include "feedfwdnet/common/params.hpp"

namespace nn {

  /**
   * @brief member function performs backward-propagation through the 
   *  multi-layer-perceptron.
   * @param {dEdY} the upstream gradients.
   */
  Matrix MLP::Propagator::backward(Matrix dEdY) {

    while (!stack_.empty()) {
      dEdY = stack_.top()->backward(dEdY), stack_.pop();
    }
    return dEdY;
  }

  /**
   * @brief member function performs forward-propagation through the 
   *  multi-layer-perceptron.
   * @param {X} the input to the forward propagation algorithm.
   */
  Matrix MLP::Propagator::forward(Matrix X) {

    auto Y = std::move(X);

    for (const auto& layer : mlp_.layers_) {
      
      stack_.emplace(layer->propagator());
      Y = stack_.top()->forward(Y);
    }
    return Y;
  }

  /**
   * @brief constructor initializes the object with a read-only
   * reference to a multi-layer-perceptron.
   */
  MLP::Propagator::Propagator(const MLP& mlp) 
    : mlp_(mlp)
  {}

  /**
   * @brief the forward inference procedure through the multi-
   * layer-perceptron.
   * @param {X} the input to the forward inference algorithm.
   */
  Matrix MLP::operator()(Matrix X) const {

    auto Y = std::move(X);
    for (const auto& layer : layers_) {
      Y = layer->operator()(Y);
    }
    return Y;
  }

  /**
   * @brief saves the weights and biases of all the feed-forward
   * layers which make up the MLP to the specified file stream {ofs}.
   * @note file stream must be in binary mode.
   */
  void MLP::save(std::ofstream& ofs) const {

    for (const auto& linear : linear_) {
      linear->save(ofs);
    }
  }

  /**
   * @brief loads the weights and biases of all the feed-forward
   * layers which make up the MLP from the specified file stream {ifs}.
   * @return true if the parameters where saved successfully, otherwise false.
   * @note file stream must be in binary mode.
   */
  bool MLP::load(std::ifstream& ifs) {

    for (const auto& linear : linear_) {
      if (!linear->load(ifs)) {
        return false;
      }
    }
    return true;
  }

  /**
   * @brief gets the number of input neurons of the neural-network.
   */
  size_t MLP::input_neurons() const {
    return linear_.front()->input_neurons_;
  }

  /**
   * @brief gets the number of output neurons of the neural-network.
   */
  size_t MLP::output_neurons() const {
    return linear_.back()->output_neurons_;
  }

  /**
   * @brief gets tha all trainable parameters of the 
   * neural-network. this is used by the optimization algorithms
   * for tuning the weights of the network model.
   */
  Parameters MLP::parameters() const {
    Parameters p;
    for (const auto& linear : linear_) {
      p.add(linear->parameters());
    }
    return p;
  }

  /**
   * @brief the copy assignment operator.
   */
  MLP& MLP::operator=(const MLP& mlp) {

    linear_.clear(), layers_.clear();

    for (const auto& layer : mlp.layers_) {

      layers_.emplace_back(layer->duplicate());
      Layer::Linear *linear = dynamic_cast<Layer::Linear*>(&*layers_.back());

      if (linear!=nullptr) {
        linear_.emplace_back(linear);
      }
    }
    return *this;
  }

  /**
   * @brief the copy constructor.
   */
  MLP::MLP(const MLP& mlp)
    : layers_ {}
    , linear_ {}
  {
    for (const auto& layer : mlp.layers_) {

      layers_.emplace_back(layer->duplicate());
      Layer::Linear *linear = dynamic_cast<Layer::Linear*>(&*layer);

      if (linear!=nullptr) {
        linear_.emplace_back(linear);
      }
    }
  }

} // namespace nn
