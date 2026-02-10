#pragma once 

#include <mutex>
#include <map>
#include <cstdint>
#include <fstream>
#include <vector>

#include "vector.hpp"

namespace nn {

/**
 * @brief this class implements a utility for storing all the 
 * parameters (weights and biases) of a neural-network, together with
 * their gradients. this makes it easy to update the parameters 
 * with respect to those gradients.
 */
struct Parameters {

  /**
   * @brief this class models a {value, gradient} pair.
   */
  struct Element {
    Vector& value;
    Vector& grad;
  public:
    /**
     * @brief sets the gradients to zero.
     */
    void zero_grad();
    /**
     * @brief constructor initializes the value and
     * gradient of the element.
     */
    Element(Vector& _value);
  };

  friend class Optimizer;
  using Elements = std::vector<Element>;

private:
  // a database for storing trainable parameters.
  template<typename T>
  static inline std::map<const T*, Vector> db_;

  // a mutex for protecting access to the database.
  template<typename T>
  static inline std::mutex mtx_;

  Elements data_;

private:

  /**
   * @brief deletes the gradient of the specified 
   * parameter from the database.
   */
  static void free_grad(const Vector& theta);

public:

  /**
   * @brief a mechanism for storing (trainable) parameters
   * in a database.
   */
  template<typename T>
  static Vector& theta(const T *t, size_t dim_=0) {
    std::lock_guard<std::mutex> lck(mtx_<T>);
    if (db_<T>.count(t)) { return db_<T>[t]; }
    auto& W = db_<T>[t];
    W = Vector(dim_, 0.0f);
    return W;
  }

  /**
   * @brief deletes the trainable parameters from the 
   * database. this must be called when the parameter goes out
   * of scope.
   */
  template<typename T>
  static void free(const T *t) {
    std::lock_guard<std::mutex> lck(mtx_<T>);
    free_grad(db_<T>[t]), db_<T>.erase(t);
  }

  /**
   * @brief gets the gradient array referenced by the 
   * specified parameter.
   */
  static Vector& grad(const Vector& theta);
  /**
   * @brief gets a read-only reference to all elements that 
   * make up the parameters.
   */
  const Elements& elements() const;

  /**
   * @brief member function gets the number of parameters.
   */
  std::size_t count() const;

  /**
   * @brief merges this parameters object with the
   * specified one.
   */
  void add(const Parameters& p);

  /**
   * @brief merges this parameters object with the
   * specified one.
   */
  void add(Vector& p);

  /**
   * @brief constructor initializes a the parameters object by merging the 
   * specified parameters. 
   */
  template<class ...Params>
  Parameters(const Parameters& first, Params&& ...rest)
   : data_{}
  {
    std::initializer_list<Parameters> params {std::forward<Params>(rest)...};

    Parameters::add(first);
    for (const auto& p : params) {
      Parameters::add(p);
    }
  }

  /**
   * @brief the default constructor.
   */
  Parameters();

  /**
   * @brief the move constructor.
   */
  Parameters(Parameters&& p);

};


} // namespace nn