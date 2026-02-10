#include <cmath>
#include <simd>

#include "feedfwdnet/common/matrix_ops.hpp"
#include "feedfwdnet/layer/softmax.hpp"

namespace nn {

  /**
   * @brief member function performs backward-propagation through
   *  the softmax layer.
   * @param {dEdY} the upstream gradients.
   */
  Matrix Softmax::Propagator::backward(Matrix dEdY) {

    auto batch = dEdY.rows();
    auto dim = dEdY.cols();

    Matrix dEdX = elementwise_mult(Y_, dEdY);
    Vector temp(batch, .0f);

    // output . dEdY (dot-product)
    for (auto i=0ull; i<batch; i++) {
      auto j=0ull;
      auto s=0.0f;
      const auto o = &Y_(i, 0);
      const auto d = &dEdY(i, 0);
    #if defined(USE_SIMD)
      simd_vector r = simd_set1_ps(0.0f);
      simd_for(j, dim) {
        simd_vector a = simd_load_ps(o + j);
        simd_vector b = simd_load_ps(d + j);
        r = simd_fmadd_ps(a, b, r);
      }
      s = simd_accumulate_ps(r);
    #endif
      for (; j<dim; j++) {
        s += o[j] * d[j];
      }
      temp[i]=s;
    }

    // (scalar)temp * (vector)output
    for (auto i=0ull; i<batch; i++) {
      auto j=0ull;
      const auto r = &dEdX(i, 0);
      const auto o = &Y_(i, 0);
    #if defined(USE_SIMD)
      simd_vector t = simd_set1_ps(temp[i]);
      simd_for(j, dim) {
        simd_vector a = simd_load_ps(r + j);
        simd_vector b = simd_load_ps(o + j);
        simd_store_ps(r+j, simd_sub_ps(a, simd_mul_ps(t, b)));
      }
    #endif
      for (; j<dim; j++) {
        r[j] -= temp[i] * o[j];
      }
    }
    return dEdX;
  }

  /**
   * @brief member function performs forward-propagation through 
   *  the softmax layer.
   * @param {X} the input to the function.
   */
  Matrix Softmax::Propagator::forward(Matrix X) {
    Propagator::Y_ = Propagator::softmax_(std::move(X));
    return Propagator::Y_;
  }

  /**
   * @brief constructor initializes the object with a read-only
   *  reference to a softmax layer.
   */
  Softmax::Propagator::Propagator(const Softmax& softmax)
   : softmax_(softmax)
  {}

  /**
   * @brief gets a pointer to a propagator object referencing this object. this would
   * be used for performing the forward and backward passes during training.
   */
  std::unique_ptr<Layer::Propagator> Softmax::propagator() const {
    return std::make_unique<Softmax::Propagator>(*this);
  }

  /**
   * @brief gets a duplicate of this softmax layer.
   */
  std::unique_ptr<Layer> Softmax::duplicate() const {
    return std::make_unique<Softmax>();
  }
  
  /**
   * @brief forward inference through the softmax function.
   * @param {X} the input to the function.
   */
  Matrix Softmax::operator()(Matrix X) const {

    const auto batch = X.rows();
    const auto dim  = X.cols();

    Matrix Y(std::move(X));

    Vector maximums(batch, -1E-11F);
    Vector sums(batch, .0f);

    for (auto i =0ull; i < batch; i++) {
      for (auto j=0ull; j < dim; j++) {
        maximums[i] = std::max(maximums[i], Y(i, j));
      }
    }

    // shift the input for numerical stability.
    for (auto i= 0ull; i < batch; i++) {
      for (auto j =0ull; j < dim; j++) {

        auto& f = Y(i, j);
        f = std::exp(f - maximums[i]);
        sums[i] += f;
      }
    }

    for (auto i =0ull; i < batch; i++) {
      auto j=0ull;
      auto r = &Y(i, 0);
    #if defined(USE_SIMD)
      simd_vector v = simd_set1_ps(sums[i]);
      simd_for(j, dim) {
        simd_vector x = simd_load_ps(r + j);
        simd_store_ps(r + j, simd_div_ps(x, v));
      }
    #endif
      for (; j < dim; j++) {
        r[j] /= sums[i];
      }
    }
    return Y;
  }

} // namespace nn
