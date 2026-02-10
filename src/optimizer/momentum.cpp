#include <cmath>
#include <io>
#include <simd>

#include "feedfwdnet/optimizer/momentum.hpp"

namespace nn {

  /** 
   * @brief loads the state of the optimization
   * algorithm from the specified input-file-stream.
   * @return true if the operation was successful, otherwise false.
   * @note file stream must be in binary mode.
   */
  bool Momentum::load(std::ifstream& ifs) {
    return Load(ifs, velocity_) && read<size_t>(ifs) == Optimizer::count_;
  }

  /** 
   * @brief saves the state of the optimization
   * algorithm to the specified output-file-stream.
   * @note file stream must be in binary mode.
   */
  void Momentum::save(std::ofstream& ofs) const {
    return Save(ofs, velocity_), write<size_t>(ofs, Optimizer::count_);
  }

  /**
   * @brief this is the update step of the momentum optimization algorithm.
   * the parameters are updated with respect to the gradients.
   */
  void Momentum::step() {

    #if defined(USE_SIMD)
      const simd_vector m = simd_set1_ps(mu_);
      const simd_vector a = simd_set1_ps(alpha_);
    #endif
    auto i=0ull;
    for (auto& p : params_) {
      auto k=0ull;
    #if defined(USE_SIMD)
      simd_for(k, p.value.size()) {
        simd_vector v = simd_load_ps(&p.value[k]);
        simd_vector g = simd_load_ps(&p.grad[k]);
        simd_vector u = simd_load_ps(&velocity_[i]);
        u = simd_fmadd_ps(m, u, g);
        simd_store_ps(&velocity_[i], u);
        simd_store_ps(&p.value[k], simd_sub_ps(v, simd_mul_ps(u, a)));
        i += SIMD_WIDTH;
      }
    #endif
      for (; k<p.value.size(); k++, i++) {
        auto& velocity = velocity_[i];
        velocity = mu_ * velocity + p.grad[k];
        p.value[k] -= alpha_ * velocity;
      }
    }
  }

  /**
   * @brief constructor initializes the algorithm with the parameters
   * to be optimized, as well as the hyper-parameters of the
   * optimization algorithm.
   */
  Momentum::Momentum(const Parameters& params, float alpha, float mu)
    : Optimizer(params, alpha)
    , velocity_(params.count(), .0f)
    , mu_(mu)
  {}
   
} // namespace nn
