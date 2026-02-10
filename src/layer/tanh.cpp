#include <cmath>
#include <simd>

#include "feedfwdnet/common/matrix_ops.hpp"
#include "feedfwdnet/layer/tanh.hpp"

namespace nn {

  /**
   * @brief computes the gradient of the hyperbolic tangent
   * function with respect to the input.
   */
  Matrix TanH::Propagator::grad() const {

    Matrix gradient(Y_);
    auto i=0ull;

  #if defined(USE_SIMD)
    simd_vector ones = simd_set1_ps(1.0f);
    simd_for(i, gradient.size()) {
      simd_vector v = simd_load_ps(&gradient[i]);
      simd_store_ps(&gradient[i], simd_sub_ps(ones, simd_mul_ps(v, v)));
    }
  #endif
    for (;i<gradient.size();i++) {
      gradient[i] = 1.0f - std::pow(gradient[i], 2);
    }
    return gradient;
  }

  /**
   * @brief member function performs backward-propagation through
   *  the hyperbolic tangent layer.
   * @param {dEdY} the upstream gradients.
   */
  Matrix TanH::Propagator::backward(Matrix dEdY) {

    return elementwise_mult(dEdY, grad()); 
  }

  /**
   * @brief member function performs forward-propagation through 
   *  the hyperbolic tangent layer.
   * @param {X} the input to the function.
   */
  Matrix TanH::Propagator::forward(Matrix X) {
    Propagator::Y_ = Propagator::tanh_(std::move(X));
    return Propagator::Y_;
  }

  /**
   * @brief constructor initializes the object with a read-only
   *  reference to a hyperbolic tangent layer.
   */
  TanH::Propagator::Propagator(const TanH& _tanh)
   : tanh_(_tanh) 
  {}

  /**
   * @brief gets a pointer to a propagator object referencing this object. this would
   * be used for performing the forward and backward passes during training.
   */
  std::unique_ptr<Layer::Propagator> TanH::propagator() const {
    return std::make_unique<TanH::Propagator>(*this);
  }

  /**
   * @brief gets a duplicate of this hyperbolic tangent layer.
   */
  std::unique_ptr<Layer> TanH::duplicate() const {
    return std::make_unique<TanH>();
  }
  
  /**
   * @brief forward inference through the hyperbolic tangent function.
   * @param {X} the input to the function.
   */
  Matrix TanH::operator()(Matrix X) const {

    Matrix Y(std::move(X));

    for (auto& y : Y) {
      y = std::tanh(y);
    }
    return Y;
  }

} // namespace nn
