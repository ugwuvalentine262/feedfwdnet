#pragma once

#include <cstdint>

#include "vector.hpp"

namespace nn {

/**
 * @brief this class implements the datatype which can be processed
 * by the feed-forward network.
 * @note this is a custom implementation of std::vector<float>
 */
struct Matrix {

private:

  // 1D vector representation 
  // of the row-ordered matrix.
  Vector data_;

  size_t rows_; // number of rows
  size_t cols_; // number of columns

public:

  /**
   * @brief converts the vector of vectors (matrix) to a single 
   * vector, expressed in row-major order.
   */
  static Vector flatten(const Batch& batch);
  
  /**
  * @brief gets a read-only reference to the number at the index 
  * defined by the specified row and column.
  */
  const float& operator()(size_t row, size_t col) const {
    return data_.at(row * cols_ + col);
  }

  /**
  * @brief gets a read-only reference to the number at the index 
  * defined by the specified row and column.
  */
  float& operator()(size_t row, size_t col) {
    return data_.at(row * cols_ + col);
  }

  /**
  * @brief gets a read-only reference to the number 
  * referenced by the specified index {idx}.
  */
  const float& operator[](size_t idx) const {
    return data_.at(idx);
  }

  /**
  * @brief gets a read-only reference to the number 
  * referenced by the specified index {idx}.
  */
  float& operator[](size_t idx) {
    return data_.at(idx);
  }

  /**
   * @brief gets a read-only reference to the vector
   * which encodes the matrix.
   */
  const Vector& data() const {
    return data_;
  }

  /**
  * @brief this function gets the number 
  * of rows of the matrix.
  */
  size_t rows() const {
    return rows_;
  }

  /**
  * @brief this function gets the number 
  * of columns of the matrix.
  */
  size_t cols() const {
    return cols_;
  }

  /**
   * @brief get the number of elements 
   * in the matrix.
   */
  size_t size() const {
    return rows_*cols_;
  }

  /**
   * @brief returns an iterator to the beginning
   * of the matrix (vector).
   */
  Vector::iterator begin() {
    return data_.begin();
  }

  /**
   * @brief returns an iterator to the end
   * of the matrix (vector).
   */
  Vector::iterator end() {
    return data_.end();
  }

  /**
   * @brief returns an read-only iterator to the 
   * beginning of the matrix (vector).
   */
  Vector::const_iterator begin() const {
    return data_.begin();
  }

  /**
   * @brief returns an read-only iterator to the 
   * end of the matrix (vector).
   */
  Vector::const_iterator end() const {
    return data_.end();
  }

  /**
   * @brief assignment operator.
   */
  Matrix& operator=(const Matrix& mat);

  /**
   * @brief the move assignment operator.
   */
  Matrix& operator=(Matrix&& mat);

  /**
   * @brief gets a vectors of vector representation
   * of the matrix.
   */
  Batch batch() const;

  /**
   * @brief constructor initializes the matrix object
   * with a vector of vectors (batch).
   */
  Matrix(const Batch& batch);

  /**
   * @brief constructor initializes the row-major
   * matrix with a row-vector.
   */
  Matrix(const Vector& data);

  /**
   * @brief the default constructor.
   */
  Matrix();

  /**
   * @brief the copy constructor.
   */
  Matrix(const Matrix& mat);

  /**
   * @brief move constructor
   */
  Matrix(Matrix&& mat);

  /**
   * @brief the default initializes the matrix with the 
   * number of rows, and the number of columns.
   */
  Matrix(size_t _rows, size_t _cols);
  
  /**
   * @brief constructor initializes the matrix with it's 1D array 
   * representation and the number of rows of the matrix.
   */
  Matrix(Vector data, size_t rows);

};

} // namespace nn