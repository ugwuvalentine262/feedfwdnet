#include <cmath>
#include <io>
#include <simd>

#include "feedfwdnet/optimizer/adagrad.hpp"

namespace nn {
 
  /** 
   * @brief loads the state of the optimization
   * algorithm from the specified input-file-stream.
   * @return true if the operation was successful, otherwise false.
   * @note file stream must be in binary mode.
   */
  bool AdaptiveGradient::load(std::ifstream& ifs) {
    return Load(ifs, accgrad_) && read<size_t>(ifs) == Optimizer::count_;
  }

  /**
   * @brief saves the state of the ADAGRAD optimization
   * algorithm to the specified output-file-stream.
   * @note file stream must be in binary mode.
   */
  void AdaptiveGradient::save(std::ofstream& ofs) const {
    return Save(ofs, accgrad_), write<size_t>(ofs, Optimizer::count_);
  }

  /**
   * @brief this is the update step of the ADAGRAD optimization algorithm.
   * the parameters are updated with respect to the gradients.
   */
  void AdaptiveGradient::step() {

    auto i=0ull;

    #if defined(USE_SIMD)
      const simd_vector e = simd_set1_ps(eps_);
      const simd_vector a = simd_set1_ps(alpha_);
    #endif

    for (auto& p : params_) {
      auto k=0ull;
    #if defined(USE_SIMD)
      simd_for(k, p.value.size()) {
        simd_vector x = simd_load_ps(&accgrad_[i]);
        simd_vector v = simd_load_ps(&p.value[k]);
        simd_vector g = simd_load_ps(&p.grad[k]);
        x = simd_fmadd_ps(g, g, x);
        simd_store_ps(&accgrad_[i], x);
        x = simd_mul_ps(g, simd_div_ps(a, simd_add_ps(e, simd_sqrt_ps(x))));
        simd_store_ps(&p.value[k], simd_sub_ps(v, x));
        i += SIMD_WIDTH;
      }
    #endif 
      for (; k < p.value.size(); k++, i++) {
        auto& accgrad = accgrad_[i];
        accgrad += p.grad[k] * p.grad[k];
        p.value[k] -= p.grad[k] * alpha_ / (std::sqrt(accgrad) + eps_);
      }
    }
  }

  /**
   * @brief constructor
   * @param {params} the tuneable parameters to be optimized.
   * @param {alpha} the learning-rate.
   * @param {eps} epsilon; ideally zero.
   */
  AdaptiveGradient::AdaptiveGradient(const Parameters& params, float alpha, float eps)
    : Optimizer(params, alpha)
    , accgrad_(params.count(), .0f)
    , eps_(eps)
  {}


} // namespace nn
