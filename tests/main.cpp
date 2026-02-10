#include <iostream>

#include "cce_with_logits.hpp"
#include "bce_with_logits.hpp"
#include "binary_cross_entropy.hpp"
#include "huber.hpp"
#include "mean_squared_error.hpp"
#include "mean_absolute_error.hpp"
#include "sigmoid.hpp"
#include "tanh.hpp"
#include "relu.hpp"
#include "leaky_relu.hpp"
#include "softmax.hpp"
#include "dense.hpp"

int main(int argc, char *argv[])
{
  auto samples = 1000;

  if (argc>1) {
    try {
      samples = std::max(10, std::min(100000, std::stoi(argv[0]))); 
    }
    catch (const std::exception&) {}
  }

  nn::BCEWithLogits_Test  bcewithlogits_test (samples, "BCE-With-Logits"     );
  nn::BCE_Test            bce_test           (samples, "Binary-Cross-Entropy");
  nn::CCEWithLogits_Test  ccewithlogits_test (samples, "CCE-With-Logits"     );
  nn::Huber_Test          huber_test         (samples, "Huber"               );
  nn::MSE_Test            mse_test           (samples, "Mean-Squared-Error"  );
  nn::MAE_Test            mae_test           (samples, "Mean-Absolute-Error" );
  nn::Sigmoid_Test        sigmoid_test       (samples, "Sigmoid"             );
  nn::TanH_Test           tanh_test          (samples, "TanH"                );
  nn::ReLU_Test           relu_test          (samples, "ReLU"                );
  nn::LeakyReLU_Test      leakyrelu_test     (samples, "Leaky-ReLU"          );
  nn::Softmax_Test        softmax_test       (samples, "Softmax"             );
  nn::Dense_Test          dense_test         (samples, "Dense"               );

  std::cerr << "Running Tests...\n" << std::endl;

  auto success = bcewithlogits_test()
               + bce_test()
               + ccewithlogits_test()
               + mse_test()
               + mae_test()
               + huber_test()
               + sigmoid_test()
               + tanh_test()
               + relu_test()
               + leakyrelu_test()
               + softmax_test()
               + dense_test();

  std::cout << "AGGREGATE: " << success << " out " << samples * 12 << " were passed.\n\n";
  std::cerr << "All Tests Finished!" << std::endl;

  if (argc==1) {
    std::cerr << "Press 'ENTER' key to exit...\n"; getchar(); 
  }
}