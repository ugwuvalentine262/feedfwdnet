#include <runtime_assert>
#include <mutex>
#include <unordered_map>
#include <atomic>
#include <string.h>
#include <simd>

#include "feedfwdnet/common/params.hpp"

namespace nn {

  // a database which stores gradients for ALL trainable
  // parameters of ALL neural network models.
  std::unordered_map<const Vector*, Vector> grad_db_;

  // a mutex for protecting access to this database.
  std::mutex grad_mtx_;

  /**
   * @brief gets the gradient array referenced by the 
   * specified parameter.
   */
  Vector& Parameters::grad(const Vector& theta) {
    std::lock_guard<std::mutex> lk(grad_mtx_);
    auto it = grad_db_.find(&theta);
    if (it!=grad_db_.end()) { // gradients already exists?
      RUNTIME_ASSERT(it->second.size()==theta.size(), "DIMENSIONS MISMATCH");
      return it->second;
    }
    auto& g = grad_db_[&theta];
    g = Vector(theta.size(), 0.0f);
    return g;
  }

  /**
   * @brief deletes the gradient of the specified 
   * parameter from the database.
   */
  void Parameters::free_grad(const Vector& theta) {
    std::lock_guard<std::mutex> lk(grad_mtx_);
    grad_db_.erase(&theta);
  }

  /**
   * @brief constructor initializes the value and
   * gradient of the element.
   */
  Parameters::Element::Element(Vector& _value) 
    : value(_value) 
    , grad(Parameters::grad(_value))
  {}

  /**
   * @brief sets the gradients to zero.
   */
  void Parameters::Element::zero_grad() {
    std::memset(static_cast<void*>(grad.data()), 0, sizeof(float)*grad.size());
  }

  /**
   * @brief gets a read-only reference to all elements that 
   * make up the parameters.
   */
  const Parameters::Elements& Parameters::elements() const {
    return data_;
  }

  /**
   * @brief member function gets the number of parameters.
   */
  std::size_t Parameters::count() const {
    auto result=0ull;
    for (const auto& e : data_) {
      result += e.value.size();
    }
    return result;
  }

  /**
   * @brief merges this parameters object with the
   * specified one.
   */
  void Parameters::add(const Parameters& p) {
    
    for (const auto& e : p.elements()) {
      data_.emplace_back(e);
    }
  }

  /**
   * @brief merges this parameters object with the
   * specified one.
   */
  void Parameters::add(Vector& p) {
    data_.emplace_back(p);
  }

  /**
   * @brief the default constructor.
   */
  Parameters::Parameters()
    : data_{}
  {}

  /**
   * @brief the move constructor.
   */
  Parameters::Parameters(Parameters&& p)
    : data_(std::move(p.data_))
  {}

} // namespace nn