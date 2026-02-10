#include <io>
#include <simd>

#include "feedfwdnet/optimizer/gradient_descent.hpp"

namespace nn {

  /** 
   * @brief loads the state of the optimization
   * algorithm from the specified input-file-stream.
   * @return true if the operation was successful, otherwise false.
   * @note file stream must be in binary mode.
   */
  bool GradientDescent::load(std::ifstream& ifs) {
    return read<size_t>(ifs) == Optimizer::count_;
  }

  /** 
   * @brief saves the state of the optimization
   * algorithm to the specified output-file-stream.
   * @note file stream must be in binary mode.
   */
  void GradientDescent::save(std::ofstream& ofs) const {
    return write<size_t>(ofs, Optimizer::count_);
  }

  /**
   * @brief this is the update step of the gradient
   * descent optimization algorithm. the parameters are updated 
   * with respect to the learning-rate and gradients only.
   */
  void GradientDescent::step() {

  #if defined(USE_SIMD)
    const simd_vector a = simd_set1_ps(alpha_);
  #endif
    for (auto& p : params_) {
      auto i=0ull;
    #if defined(USE_SIMD)
      simd_for(i, p.value.size()) {
        simd_vector v = simd_load_ps(&p.value[i]);
        simd_vector g = simd_load_ps(&p.grad[i]);
        g = simd_mul_ps(a, g);
        simd_store_ps(&p.value[i], simd_sub_ps(v, g));
      }
    #endif
      for (; i<p.value.size(); i++) {
        p.value[i] -= alpha_ * p.grad[i];
      }
    }
  }

  /**
   * @brief constructor
   * @param {params} the tuneable parameters to be optimized.
   * @param {alpha} the learning-rate.
   */
  GradientDescent::GradientDescent(const Parameters& params, float alpha)
    : Optimizer(params, alpha)
  {}

} // namespace nn
