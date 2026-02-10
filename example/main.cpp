#include <iostream>
#include <fstream>
#include <feedfwdnet.hpp>

const nn::Batch x { {0, 1}, {0, 0} , {1, 1} , {1, 0} };
const nn::Batch y { {1}   , {0}    , {0}    , {1}    };

int main()
{
  /* define the model */
  nn::MLP mlp(
    new nn::Dense(2, 4, nn::UniformHE())
  , new nn::LeakyReLU()
  , new nn::Dense(4, 1, nn::UniformXavier())
  , new nn::Sigmoid()
  );

  nn::MLP::Propagator prop(mlp);               /* forward and backward propagator */
  nn::Adam optimizer(mlp.parameters(), 0.01);  /* optimization algorithm */
  nn::BinaryAccuracy metric;                   /* metric for evaluating model */
  nn::BCE loss;                                /* loss function */

  for (auto epoch=0; epoch<1000; epoch++)
  {
    // metric and loss must be reset at the
    // beginning of each epoch, otherwise their
    // average values will accumulate across epochs.
    metric.reset(), loss.reset();

    // training forward propagation
    auto y_hat = prop.forward(x); 

    loss.calculate(y_hat, y);    /* calculate error */
    metric.calculate(y_hat, y);  /* calculate accuracy */
    prop.backward(loss.grad());  /* compute gradients */
    optimizer.step();            /* update gradients */
    optimizer.zero_grad();       /* zero gradients */

    std::cout << "epoch: " 
              << epoch 
              << " accuracy: " 
              << metric.average() 
              << " bce: " 
              << loss.average() 
              << std::endl;
  }

  /* optionally save parameters to file */
  {
    std::ofstream ofs("nnfile", std::ios::binary);
    mlp.save(ofs), optimizer.save(ofs);
  }

  /* optionally load parameters from file */
  {
    std::ifstream ifs("nnfile", std::ios::binary);

    if (!mlp.load(ifs) || !optimizer.load(ifs)) {
      std::cerr << "\nUnable to load neural network parameters and optimizer state." << std::endl;
    }
  }

  std::cerr << "\nPress 'ENTER' key to exit...\n"; getchar();

}