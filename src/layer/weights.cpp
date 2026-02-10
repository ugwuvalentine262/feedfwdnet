#include <runtime_assert>
#include <simd>

#include "feedfwdnet/common/matrix_ops.hpp"
#include "feedfwdnet/weight_init/uniform_random.hpp"
#include "feedfwdnet/common/params.hpp"
#include "feedfwdnet/layer/weights.hpp"

namespace nn {
 
  /**
   * @brief matrix multiplication algorithm computes the result of multiplying
   * matrix {A} by matrix {B}.
   * @param {A} a row-ordered matrix.
   * @param {B} a column-ordered matrix.
   * @return a row-ordered matrix.
   */
  inline Matrix operator*(const Matrix& A, const Vector& B)
  {
    RUNTIME_ASSERT(B.size()%A.cols()==0, "DIMENSIONS MISMATCH!");

    const auto common = A.cols();
    const auto new_rows = A.rows();
    const auto new_cols = B.size()/A.cols(); // B.columns

    Matrix result(new_rows, new_cols);

    for (auto i=0ull; i < new_rows; i++) {
      const auto h=&A(i, 0);
      for (auto j=0ull; j < new_cols; j++) {
      auto s=0.0f;
      auto k=0ull;
      const auto g=&B[j*common];
      #if defined(USE_SIMD)
        simd_vector r = simd_set1_ps(0.0f);
        simd_for(k, common) {
          simd_vector a = simd_load_ps(h + k);
          simd_vector b = simd_load_ps(g + k); 
          r = simd_fmadd_ps(a, b, r);
        }
        s = simd_accumulate_ps(r);
      #endif
        for (; k < common; ++k) { s += h[k] * g[k]; }
        result(i, j) = s;
      }
    }
    return result;
  }

  /**
   * @brief member function performs backward-propagation through 
   *  the weight matrix.
   * @param {dEdY} the upstream gradients.
   */
  Matrix Weights::Propagator::backward(Matrix dEdY) {
    RUNTIME_ASSERT(X_.rows()==dEdY.rows(), "DIMENSIONS MISMATCH");

    Vector dEdW(X_.cols()*dEdY.cols(), 0.0f); // XT * dEdY

    for (auto i=0ull; i<dEdY.rows(); i++) {
        auto x=&X_(i,0);
      for(auto j=0ull; j<dEdY.cols(); j++) {
        auto k=0ull;
        auto d=dEdY(i, j);
        auto g=&dEdW[j*X_.cols()];
      #if defined(USE_SIMD)
        simd_vector v = simd_set1_ps(d);
        simd_for(k, X_.cols()) {
          simd_vector a = simd_load_ps(x + k);
          simd_vector b = simd_load_ps(g + k);
          simd_store_ps(g + k, simd_fmadd_ps(a, v, b));
        }
      #endif
        for (;k<X_.cols();k++) { g[k]+=x[k]*d; }
      }
    }
    Parameters::grad(weights_.W_) += dEdW;
    return dEdY * WT_;
  }

  /**
   * @brief member function performs forward-propagation through
   *  the weight matrix.
   * @param {X} the input to the function.
   */
  Matrix Weights::Propagator::forward(Matrix X) {
    Propagator::X_ = X;
    for (auto r=0ull; r <weights_.input_neurons_; r++) {
      for (auto c=0ull; c <weights_.output_neurons_; c++) {
        WT_[c+r*weights_.output_neurons_] = weights_.W_[r+c*weights_.input_neurons_];
      }
    }
    return Propagator::weights_(std::move(X));
  }

  /**
   * @brief constructor initializes the object with a read-only
   * reference to the weight matrix.
   */
  Weights::Propagator::Propagator(const Weights& weights)
   : weights_(weights)
   , X_()
   , WT_(weights.W_.size(), 0.0f)
  {}

  /**
   * @brief gets a read-only reference to the vector 
   * representing the weight matrix.
   */
  const Vector& Weights::data() const {
    return W_;
  }

  /**
   * @brief gets a pointer to a propagator object referencing this object. this would
   * be used for performing the forward and backward passes during training.
   */
  std::unique_ptr<Layer::Propagator> Weights::propagator() const {
    return std::make_unique<Weights::Propagator>(*this);
  }

  /**
   * @brief gets a duplicate of this weight matrix.
   */
  std::unique_ptr<Layer> Weights::duplicate() const {
    return std::make_unique<Weights>(*this);
  }
  
  /**
   * @brief forward inference through the weight matrix.
   * @param {X} the input to the function.
   */
  Matrix Weights::operator()(Matrix X) const {
    return X * W_;
  }

  /**
   * @brief member function loads the values of the parameters of the 
   * layer from the specified file.
   * @param {ifs} a reference to an input file stream where the values
   * of the parameters will be loaded from.
   * @note file stream must be in binary mode.
   */
  bool Weights::load(std::ifstream& ifs) {
    return Load(ifs, W_);
  }

  /**
   * @brief member function saves the parameters of the linear layer
   * to the specified output file.
   * @param {ofs} the output file stream that the values of the 
   * parameters will be written to.
   * @note file stream must be in binary mode.
   */
  void Weights::save(std::ofstream& ofs) const {
    return Save(ofs, W_);
  }
  
  /**
   * @brief gets the weights and biases of the linear layer.
   * this will be used by the optimizers for the parameters update.
   */
  Parameters Weights::parameters() const {
    Parameters p;
    p.add(Parameters::theta(this));
    return p;
  }

  /**
   * @brief class destructor.
   */
  Weights::~Weights() {
    Parameters::free(this);
  }

  /**
   * @brief constructor initializes the dense layer with the 
   * number of input and output neurons respectively.
   */
  Weights::Weights(size_t input_neurons, size_t output_neurons)
    : Weights(input_neurons, output_neurons, UniformRandom())
  {}

  /**
   * @brief constructor initializes the dense layer with the 
   * number of input and output neurons respectively. as well as 
   * the weight initializer to be used for initializing the weight matrix.
   */
  Weights::Weights(std::size_t input_neurons, std::size_t output_neurons, const WeightInit& wi)
    : Layer::Linear(input_neurons, output_neurons)
    , W_(Parameters::theta(this, input_neurons*output_neurons))
  {
    wi(input_neurons, output_neurons)(W_);
  }

  /**
   * @brief copy constructor.
   */
  Weights::Weights(const Weights& weights)
    : Layer::Linear(weights)
    , W_(Parameters::theta(this, input_neurons_*output_neurons_))
  {
    W_=weights.W_;
  }
    
}