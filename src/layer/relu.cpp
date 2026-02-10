#include <simd>

#include "feedfwdnet/layer/relu.hpp"
#include "feedfwdnet/common/matrix_ops.hpp"

namespace nn {

  /**
   * @brief computes the gradient of the ReLU
   * function with respect to the input.
   */
  Matrix ReLU::Propagator::grad() const {

    Matrix gradient(Y_);
    for (auto& g : gradient) {
      g = g > 0.0f ? 1.0 : 0.0;
    }
    return gradient;
  }

  /**
   * @brief member function performs backward-propagation through
   *  the Relu layer.
   * @param {dEdY} the upstream gradients.
   */
  Matrix ReLU::Propagator::backward(Matrix dEdY) {

    return elementwise_mult(dEdY, grad());
  }

  /**
   * @brief member function performs forward-propagation through 
   *  the Relu layer.
   * @param {X} the input to the function.
   */
  Matrix ReLU::Propagator::forward(Matrix X) {
    Propagator::Y_ = Propagator::relu_(std::move(X));
    return Propagator::Y_;
  }

  /**
   * @brief constructor initializes the object with a read-only
   *  reference to a Relu layer.
   */
  ReLU::Propagator::Propagator(const ReLU& relu) 
   : relu_(relu)
  {}  

  /**
   * @brief gets a pointer to a propagator object referencing this object. this would
   * be used for performing the forward and backward passes during training.
   */
  std::unique_ptr<Layer::Propagator> ReLU::propagator() const {
    return std::make_unique<ReLU::Propagator>(*this);
  }

  /**
   * @brief gets a duplicate of this ReLU layer.
   */
  std::unique_ptr<Layer> ReLU::duplicate() const {
    return std::make_unique<ReLU>();
  }
  
  /**
   * @brief forward inference through the ReLU function.
   * @param {X} the input to the function.
   */
  Matrix ReLU::operator()(Matrix X) const {

    Matrix Y(std::move(X));
    auto i=0ull;

  #if defined(USE_SIMD)
    simd_vector z = simd_setzero_ps();
    simd_for(i, Y.size()) {
      simd_vector v = simd_load_ps(&Y[i]);
      simd_store_ps(&Y[i], simd_max_ps(v, z));
    }
  #endif
    for (;i<Y.size(); i++) {
      Y[i] = std::max(0.0f, Y[i]);
    }
    return Y;
  }

} // namespace nn
