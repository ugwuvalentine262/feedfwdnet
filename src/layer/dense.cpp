#include <simd>

#include "feedfwdnet/common/matrix_ops.hpp"
#include "feedfwdnet/common/params.hpp"
#include "feedfwdnet/weight_init/uniform_random.hpp"
#include "feedfwdnet/layer/dense.hpp"

namespace nn {
  
  /**
   * @brief performs backward propagation through the dense layer.
   * @param {dEdY} the upstream gradients.
   */
  Matrix Dense::Propagator::backward(Matrix dEdY) {
    Vector dEdb(dEdY.cols(), 0.0f);
    for (auto i=0ull; i<dEdY.rows(); i++) {
      const auto D = &dEdY(i, 0);
      auto j=0ull;
    #if defined(USE_SIMD)
      simd_for(j, dEdY.cols()) {
        simd_vector a = simd_load_ps(&dEdb[j]);
        simd_vector b = simd_load_ps(D+j);
        simd_store_ps(&dEdb[j], simd_add_ps(a, b));
      }
    #endif
      for (; j<dEdY.cols(); j++) {
        dEdb[j] += D[j];
      }
    }
    Parameters::grad(dense_.b_) += dEdb;
    return Wp_.backward(std::move(dEdY));
  }

  /**
   * @brief member function performs forward-propagation through
   *  the weight matrix.
   * @param {X} the input to the function.
   */
  Matrix Dense::Propagator::forward(Matrix X) {
    return dense_.add_bias(Wp_.forward(std::move(X)));
  }

  /**
   * @brief constructor initializes the object with a read-only
   * reference to the weight matrix.
   */
  Dense::Propagator::Propagator(const Dense& dense) 
    : dense_(dense)
    , Wp_(dense.W_)
  {}
    
  /**
   * @brief this member function adds the bias vector to the 
   * given input matrix.
   */
  Matrix Dense::add_bias(Matrix Wx) const {
    for (auto i=0ull; i< Wx.rows(); i++) {
      auto j=0ull;
      auto y=&Wx(i, 0);
    #if defined(USE_SIMD)
      simd_for(j, output_neurons_) {
        simd_vector a = simd_load_ps(&b_[j]);
        simd_vector b = simd_load_ps(&y[j]);
        simd_vector c = simd_add_ps(a, b);
        simd_store_ps(y+j, c);
      }
    #endif
      for (;j<output_neurons_;j++) { y[j]+=b_[j]; }
    }
    return Wx;
  }

  /**
   * @brief gets a pointer to a propagator object referencing this object. this would
   * be used for performing the forward and backward passes during training.
   */
  std::unique_ptr<Layer::Propagator> Dense::propagator() const {
    return std::make_unique<Dense::Propagator>(*this);
  }

  /**
   * @brief gets a duplicate of this dense layer.
   */
  std::unique_ptr<Layer> Dense::duplicate() const {
    return std::make_unique<Dense>(*this);
  }
  
  /**
   * @brief forward inference through the dense layer.
   * @param {X} the input to the function.
   */
  Matrix Dense::operator()(Matrix X) const {
    return Dense::add_bias(W_(std::move(X)));
  }

  /**
   * @brief member function loads the values of the parameters of the 
   * layer from the specified file.
   * @param {ifs} a reference to an input file stream where the values
   * of the parameters will be loaded from.
   * @note file stream must be in binary mode.
   */
  bool Dense::load(std::ifstream& ifs) {
    return W_.load(ifs) && Load(ifs, b_);
  }

  /**
   * @brief member function saves the parameters of the linear layer
   * to the specified output file.
   * @param {ofs} the output file stream that the values of the 
   * parameters will be written to.
   * @note file stream must be in binary mode.
   */
  void Dense::save(std::ofstream& ofs) const {
    return W_.save(ofs), Save(ofs, b_);
  }
  
  /**
   * @brief gets a read-only reference to the weight
   * matrix of the dense layer.
   */
  const Vector& Dense::weights() const {
    return W_.data();
  }

  /**
   * @brief gets a read-only reference to the bias
   * vector of the dense layer.
   */
  const Vector& Dense::biases() const {
    return b_;
  }

  /**
   * @brief gets the weights and biases of the linear layer.
   * this will be used by the optimizers for the parameters update.
   */
  Parameters Dense::parameters() const {
    Parameters p;
    p.add(W_.parameters());
    p.add(Parameters::theta(this));
    return p;
  }

  /**
   * @brief class destructor.
   */
  Dense::~Dense() {
    Parameters::free(this);
  }

  /**
   * @brief copy constructor.
   */
  Dense::Dense(const Dense& dense)
    : Layer::Linear(dense)
    , W_(dense.W_)
    , b_(Parameters::theta(this, output_neurons_))
  {
    b_=dense.b_;
  }

  /**
   * @brief constructor initializes the dense layer with the 
   * number of input and output neurons respectively.
   */
  Dense::Dense(size_t input_neurons, size_t output_neurons)
    : Dense(input_neurons, output_neurons, UniformRandom())
  {}

  /**
   * @brief constructor initializes the dense layer with the 
   * number of input and output neurons respectively. as well as 
   * the weight initializer to be used for initializing the weight matrix.
   */
  Dense::Dense(size_t input_neurons, size_t output_neurons, const WeightInit& wi)
    : Layer::Linear(input_neurons, output_neurons)
    , W_(input_neurons, output_neurons, wi)
    , b_(Parameters::theta(this, output_neurons))
  {}

}