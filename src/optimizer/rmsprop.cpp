#include <cmath>
#include <io>
#include <simd>

#include "feedfwdnet/optimizer/rmsprop.hpp"

namespace nn {

  /** 
   * @brief loads the state of the optimization
   * algorithm from the specified input-file-stream.
   * @return true if the operation was successful, otherwise false.
   * @note file stream must be in binary mode.
   */
  bool RMSprop::load(std::ifstream& ifs) {
    return Load(ifs, accgrad_) && read<size_t>(ifs)==Optimizer::count_;
  }

  /** 
   * @brief saves the state of the optimization
   * algorithm to the specified output-file-stream.
   * @note file stream must be in binary mode.
   */
  void RMSprop::save(std::ofstream& ofs) const {
    Save(ofs, accgrad_), write<size_t>(ofs, Optimizer::count_);
  }

  /**
   * @brief this is the update step of the RMSprop optimization algorithm.
   * the parameters are updated with respect to the gradients.
   */
  void RMSprop::step() {

    #if defined(USE_SIMD)
      const simd_vector b = simd_set1_ps(beta_);
      const simd_vector e = simd_set1_ps(eps_);
      const simd_vector a = simd_set1_ps(alpha_);
      const simd_vector o = simd_set1_ps(1.0f);
    #endif

    auto i=0ull;
    for (auto& p : params_)
    {
      auto k=0ull;
    #if defined(USE_SIMD)
      simd_for(k, p.value.size()) {
        simd_vector v = simd_load_ps(&p.value[k]);
        simd_vector g = simd_load_ps(&p.grad[k]);
        simd_vector u = simd_load_ps(&accgrad_[i]);
        simd_vector h = simd_mul_ps(simd_sub_ps(o, b), simd_mul_ps(g, g));
        u = simd_fmadd_ps(b, u, h);
        simd_store_ps(&accgrad_[i], u);
        g = simd_mul_ps(a, simd_div_ps(g, simd_add_ps(e, simd_sqrt_ps(u))));
        simd_store_ps(&p.value[k], simd_sub_ps(v, g));
        i += SIMD_WIDTH;
      }
    #endif
      for (; k<p.value.size(); k++, i++) {
        auto& accgrad = accgrad_[i];
        accgrad = beta_ * accgrad + (1 - beta_) * p.grad[k]*p.grad[k];
        p.value[k] -= alpha_ * p.grad[k] / (std::sqrt(accgrad) + eps_);
      }
    }
  }

  /**
   * @brief constructor initializes the algorithm with the parameters
   * to be optimized, as well as the hyper-parameters of the
   * optimization algorithm.
   */
  RootMeanSquarePropagation
    ::RootMeanSquarePropagation(const Parameters& params
                  , float alpha
                  , float decay
                  , float eps)
    : Optimizer(params, alpha)
    , accgrad_(params.count(), .0f)
    , beta_(decay)
    , eps_(eps)

  {}

} // namespace nn
