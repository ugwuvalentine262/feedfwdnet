#include <simd>

#include "feedfwdnet/layer/leaky_relu.hpp"
#include "feedfwdnet/common/matrix_ops.hpp"

namespace nn {
 
  /**
   * @brief computes the gradient of the leaky-ReLU
   * function with respect to the input.
   */
  Matrix LeakyReLU::Propagator::grad() const {

    Matrix gradient(Y_);

    for (auto& g : gradient) {
      g = g > 0.0f ? 1.0f : relu_.alpha_;
    }
    return gradient;
  }

  /**
   * @brief member function performs backward-propagation through the 
   *  leaky-ReLU layer.
   * @param {dEdY} the upstream gradients.
   */
  Matrix LeakyReLU::Propagator::backward(Matrix dEdY) {

    return elementwise_mult(dEdY, grad()); 
  }

  /**
   * @brief member function performs forward-propagation through the 
   *  leaky-ReLU layer.
   * @param {X} the input to the function.
   */
  Matrix LeakyReLU::Propagator::forward(Matrix X) {
    Propagator::Y_ = Propagator::relu_(std::move(X));
    return Propagator::Y_;
  }

  /**
   * @brief constructor initializes the object with a read-only
   *  reference to a leaky-ReLU layer.
   */
  LeakyReLU::Propagator::Propagator(const LeakyReLU& relu) 
   : relu_(relu)
  {}

  /**
   * @brief gets a pointer to a propagator object referencing to object. this would
   * be used for performing the forward and backward passes during training.
   */
  std::unique_ptr<Layer::Propagator> LeakyReLU::propagator() const {
    return std::make_unique<LeakyReLU::Propagator>(*this);
  }

  /**
   * @brief gets a duplicate of this Leaky-ReLU layer.
   */
  std::unique_ptr<Layer> LeakyReLU::duplicate() const {
    return std::make_unique<LeakyReLU>(alpha_);
  }
  
  /**
   * @brief forward inference through the LeakyReLU function.
   * @param {X} the input to the function.
   */
  Matrix LeakyReLU::operator()(Matrix X) const {

    Matrix Y(std::move(X));
    auto i=0ull;
  #if defined(USE_SIMD)
    simd_vector a = simd_set1_ps(alpha_);
    simd_for(i, Y.size()) {
      simd_vector x = simd_load_ps(&Y[i]);
      simd_vector ax = simd_mul_ps(a, x);
      simd_store_ps(&Y[i], simd_max_ps(x, ax));
    }
  #endif
    for (; i<Y.size(); i++) {
      Y[i] = Y[i]>0?Y[i]:Y[i]*alpha_;
    }
    return Y;
  }

  /**
   * @brief constructor initializes the object with the alpha-parameter
   *  which controls decay.
   */
  LeakyReLU::LeakyReLU(float alpha)
   : alpha_(alpha)
  {}

} // namespace nn
