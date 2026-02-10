#include <cmath>
#include <io>
#include <simd>

#include "feedfwdnet/optimizer/adam.hpp"

namespace nn {

  /** 
   * @brief loads the state of the optimization
   * algorithm from the specified input-file-stream.
   * @return true if the operation was successful, otherwise false.
   * @note file stream must be in binary mode.
   */
  bool AdaptiveMomentEstimation::load(std::ifstream& ifs) {
    return Load(ifs, momentum_) && Load(ifs, velocity_) && read<size_t>(ifs) == Optimizer::count_;
  }

  /** 
   * @brief saves the state of the ADAM optimization
   * algorithm to the specified output-file-stream.
   * @note file stream must be in binary mode.
   */
  void AdaptiveMomentEstimation::save(std::ofstream& ofs) const {
    Save(ofs, momentum_), Save(ofs, velocity_), write<size_t>(ofs, Optimizer::count_);
  }

  /**
   * @brief this is the update step of the ADAM optimization algorithm.
   * the parameters are updated with respect to the gradients.
   */
  void AdaptiveMomentEstimation::step() {

    #if defined(USE_SIMD)
      const simd_vector b = simd_set1_ps(beta_);
      const simd_vector e = simd_set1_ps(eps_);
      const simd_vector a = simd_set1_ps(alpha_);
      const simd_vector c = simd_set1_ps(gamma_);
      const simd_vector o = simd_set1_ps(1.0f);
      const simd_vector bp = simd_set1_ps(1 - beta_pow_);
      const simd_vector cp = simd_set1_ps(1 - gamma_pow_);
    #endif

    auto i=0ull;
    for (auto& p : params_)
    {
      auto k=0ull;
    #if defined(USE_SIMD)
      simd_for(k, p.value.size()) {
        simd_vector v = simd_load_ps(&p.value[k]);
        simd_vector g = simd_load_ps(&p.grad[k]);
        simd_vector m = simd_load_ps(&momentum_[i]);
        simd_vector u = simd_load_ps(&velocity_[i]);
        simd_vector _f = simd_mul_ps(g, simd_sub_ps(o, b));
        simd_vector _i = simd_mul_ps(simd_sub_ps(o, c), simd_mul_ps(g, g));
        m = simd_fmadd_ps(b, m, _f);
        u = simd_fmadd_ps(c, u, _i);
        simd_store_ps(&momentum_[i], m);
        simd_store_ps(&velocity_[i], u);
        m = simd_div_ps(m, bp);
        u = simd_div_ps(u, cp);
        g = simd_mul_ps(a, simd_div_ps(m, simd_add_ps(e, simd_sqrt_ps(u))));
        simd_store_ps(&p.value[k], simd_sub_ps(v, g));
        i += SIMD_WIDTH;
      }
    #endif
      for ( ; k<p.value.size(); k++, i++) {
        auto& m = momentum_[i];
        auto& v = velocity_[i];
        m = beta_ * m + (1 - beta_) * p.grad[k];
        v = gamma_ * v + (1 - gamma_) * p.grad[k] * p.grad[k];
        float m_hat = m / (1 - beta_pow_);
        float v_hat = v / (1 - gamma_pow_);
        p.value[k] -= alpha_ * m_hat / (sqrt(v_hat) + eps_);
      }
    }
    gamma_pow_*=gamma_;
    beta_pow_*=beta_;
  }

  /**
   * @brief constructor initializes the algorithm with the parameters
   * to be optimized, as well as the hyper-parameters of the
   * optimization algorithm.
   */
  AdaptiveMomentEstimation::AdaptiveMomentEstimation(const Parameters& params
                         , float alpha
                         , float decay1
                         , float decay2
                         , float eps)
    : Optimizer(params, alpha)
    , momentum_(params.count(), .0f)
    , velocity_(params.count(), .0f)
    , beta_pow_(decay1)
    , gamma_pow_(decay2)
    , beta_(decay1)
    , gamma_(decay2)
    , eps_(eps)
  {}

} // namespace nn
