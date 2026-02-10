#include <runtime_assert>

#include "feedfwdnet/common/matrix.hpp"

namespace nn {

  /**
   * @brief converts the vector of vectors (matrix) to a single 
   * vector, expressed in row-major order.
   */
  Vector Matrix::flatten(const Batch& batch) {

    size_t N = batch.empty() ? 0 : batch[0].size();
    Vector result(batch.size() * N);

    for (auto i =0ull; i < batch.size(); i++) {
      RUNTIME_ASSERT(batch[i].size() == N, "DIMENSIONS MISMATCH.");
      for (auto j = 0ull; j < batch[i].size(); j++) {
        result[i*N+j] = batch[i][j];
      }
    }
    return result;
  }

  /**
   * @brief assignment operator.
   */
  Matrix& Matrix::operator=(const Matrix& mat) {

    Matrix::data_ = mat.data_;
    Matrix::rows_ = mat.rows_;
    Matrix::cols_ = mat.cols_;

    return *this;
  }

  /**
   * @brief the move assignment operator.
   */
  Matrix& Matrix::operator=(Matrix&& mat) {

    Matrix::data_ = std::move(mat.data_);
    Matrix::rows_ = mat.rows_;
    Matrix::cols_ = mat.cols_;

    mat.rows_=mat.cols_=0;

    return *this;
  }

  /**
   * @brief gets a vectors of vector representation
   * of the matrix.
   */
  Batch Matrix::batch() const {
    
    Batch result(Matrix::rows_, Vector(Matrix::cols_));

    for (auto i = 0ull; i < Matrix::rows_; i++) {
      for (auto j = 0ull; j < Matrix::cols_; j++) {
        result[i][j] = Matrix::data_[j+i*Matrix::cols_];
      }
    }
    return result;
  }

  /**
   * @brief constructor initializes the matrix object
   * with a vector of vectors (batch).
   */
  Matrix::Matrix(const Batch& batch)
    : Matrix(flatten(batch), batch.size())
  {}

  /**
   * @brief the default initializes the matrix with the 
   * number of rows, and the number of columns.
   */
  Matrix::Matrix(size_t _rows, size_t _cols)
   : Matrix(Vector(_rows*_cols, .0f), _rows)
  {}
  
  /**
   * @brief constructor initializes the row-major
   * matrix with a row-vector.
   */
  Matrix::Matrix(const Vector& data)
   : data_(std::move(data))
   , rows_(!!data_.size())
   , cols_(data_.size())
  {}

  /**
   * @brief the default constructor.
   */
  Matrix::Matrix()
    : Matrix(0, 0) 
  {}

  /**
   * @brief the copy constructor.
   */
  Matrix::Matrix(const Matrix& mat)
   : data_(mat.data_), rows_(mat.rows_), cols_(mat.cols_)
  {}

  /**
   * @brief move constructor
   */
  Matrix::Matrix(Matrix&& mat)
    : data_(std::move(mat.data_))
    , rows_(mat.rows_)
    , cols_(mat.cols_)
  {
    mat.rows_=mat.cols_=0;
  }

  /**
   * @brief constructor initializes the matrix with it's 1D array 
   * representation and the number of rows of the matrix.
   */
  Matrix::Matrix(Vector data, size_t rows)
   : data_(std::move(data))
   , rows_(data_.size()?rows:0)
   , cols_(rows_?data_.size()/rows_:0)
  {}

} // namespace nn