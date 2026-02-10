#include <cmath>
#include <simd>

#include "feedfwdnet/common/matrix_ops.hpp"
#include "feedfwdnet/layer/sigmoid.hpp"

namespace nn {

  /**
   * @brief computes the gradient of the sigmoid
   * function with respect to the input.
   */
  Matrix Sigmoid::Propagator::grad() const {

    Matrix gradient(Y_);
    auto i=0ull;

  #if defined(USE_SIMD)
    simd_vector ones = simd_set1_ps(1.0f);
    simd_for(i, gradient.size()) {
      simd_vector v = simd_load_ps(&gradient[i]);
      simd_store_ps(&gradient[i], simd_mul_ps(v, simd_sub_ps(ones, v)));
    }
  #endif 
    for (;i<gradient.size();i++) {
      gradient[i] = gradient[i] * (1.0f - gradient[i]);
    }
    return gradient;
  }

  /**
   * @brief member function performs backward-propagation through
   *  the sigmoid layer.
   * @param {dEdY} the upstream gradients.
   */
  Matrix Sigmoid::Propagator::backward(Matrix dEdY) {

    return elementwise_mult(dEdY, grad()); 
  }

  /**
   * @brief member function performs forward-propagation through 
   *  the sigmoid layer.
   * @param {X} the input to the function.
   */
  Matrix Sigmoid::Propagator::forward(Matrix X) {
    Propagator::Y_ = Propagator::sigma_(std::move(X));
    return Propagator::Y_;
  }

  /**
   * @brief constructor initializes the object with a read-only
   *  reference to a sigmoid layer.
   */
  Sigmoid::Propagator::Propagator(const Sigmoid& sigma)
   : sigma_(sigma)
  {}

  /**
   * @brief gets a pointer to a propagator object referencing this object. this would
   * be used for performing the forward and backward passes during training.
   */
  std::unique_ptr<Layer::Propagator> Sigmoid::propagator() const {
    return std::make_unique<Sigmoid::Propagator>(*this);
  }

  /**
   * @brief gets a duplicate of this sigmoid layer.
   */
  std::unique_ptr<Layer> Sigmoid::duplicate() const {
    return std::make_unique<Sigmoid>();
  }
  
  /**
   * @brief forward inference through the sigmoid function.
   * @param {X} the input to the function.
   */
  Matrix Sigmoid::operator()(Matrix X) const {

    Matrix Y(std::move(X));

    for (auto& y : Y) {
      y = 1.0f / (1 + std::exp(-y));
    }
    return Y;
  }

} // namespace nn
