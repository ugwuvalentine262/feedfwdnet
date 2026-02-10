#include "feedfwdnet/metric/categorical_accuracy.hpp"

namespace nn {

  /**
   * @brief this function gets the accuracy of the 
   * prediction with respect to the target. 
   * @note this function does not test if the target or prediction
   * are actually softmax outputs. 
   */
  float CategoricalAccuracy::magnitude(const Matrix& z, const Matrix& y) const {

    auto correct = 0.0f;

    std::vector<float> max_z_(z.rows(), -1E20F);
    std::vector<float> max_y_(z.rows(), -1E20F);

    std::vector<size_t> ArgMax_z_(z.rows(), 0);
    std::vector<size_t> ArgMax_y_(z.rows(), 0);

    for (auto i = 0ull; i < z.cols(); i++) {
      for (auto j = 0ull; j < z.rows(); j++) {
        if (z(j, i) > max_z_[j]) {
          max_z_[j] = z(j, i), ArgMax_z_[j] = i;
        }
        if (y(j, i) > max_y_[j]) {
          max_y_[j] = y(j, i), ArgMax_y_[j] = i;
        }
      }
    }

    for (auto i = 0ull; i < z.rows(); i++) {
      if (ArgMax_z_[i] == ArgMax_y_[i]) {
        correct++;
      }
    }
    return correct / z.rows();
  }

} // namespace nn
