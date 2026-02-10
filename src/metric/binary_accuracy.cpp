#include "feedfwdnet/metric/binary_accuracy.hpp"

namespace nn {

  /**
   * @brief this function gets the accuracy of the 
   * prediction with respect to the target. 
   * @note this function does not store any info necessary 
   * for computing gradients wrt network output.
   */
  float BinaryAccuracy::magnitude(const Matrix& z, const Matrix& y) const {

    auto v = 0.0f;

    for (auto i = 0ull; i < z.size(); i++)
    {
      if (   ((z[i] >= 0.5) && (y[i] >= 0.5))
          || ((z[i] < 0.5) && (y[i] < 0.5)))
      {
        v++;
      }
    }
    return v / z.size();
  }

} // namespace nn
