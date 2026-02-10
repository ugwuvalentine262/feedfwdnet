# FEEDFWDNET

  Copyright (c) 2026 Ugwu Valentine Nnannaya. All rights reserved.

  This project is licensed under the **MIT License**. See LICENSE.txt file for more details.

## Overview

  feedfwdnet is a feed forward neural network library implemented in C++.
  This project is for C++ programmers who still want to dive into the fascinating world 
  of neural-networks. Since there aren't much machine learning libraries implemented for
  C++ users, this can be a stepping stone into understanding how the back-propagation algorithm 
  has made it possible for dumb machines to understand the world in a way similar to humans.

## Core Features

  ### Layers:

    This is the smallest unit which makes up the multi-layer-perceptron (MLP).

    - Dense (fully-connected-layer)
    - Weights (Dense without bias)
    - LeakyReLU
    - ReLU
    - Sigmoid
    - Softmax
    - TanH

  ### Metrics:

    This is our utility for computing errors, and evaluating the feed-forward
    neural networks. This utility is still sub-divided into 2; the non-differentiable
    functions which are only used for evaluating models, and then differentiable
    functions (loss-functions) which are used for computing error gradients that
    are propagated backward through the layers of the network during training.
    note that the loss functions can also be used in both cases; for evaluating
    models, and also for computing error gradients. 

    Non-Differentiable:
      - Binary Accuracy
      - Categorical Accuracy
      - Root Mean Squared Error (RMSE)

    Differentiable:
      - Binary Cross-Entropy (BCE)
      - Categorical Cross-Entropy (CCE)
      - Mean Absolute Error (MAE)
      - Mean Squared Error (MSE)
      - Huber Loss
      - BCE With Logits
      - CCE With Logits

  ### Optimization Algorithms:

    A mechanism for updating the parameters (weights + biases) of the feed-forward models.
    The internal state (not hyper-parameters) of these optimizers can also be saved. This makes
    it possible continue a terminated training session without loosing data.
    The optimizers implemented by the library are listed below:

    - Adaptive Gradient (Adagrad)
    - Adaptive Moment Estimation (Adam)
    - Vanilla Gradient-Descent
    - Momentum
    - Root Mean Square Propagation (RMSprop)

  ### Weight Initialization:

    A utility for initializing the weights (not biases) of the fully-connected layers 
    of the neural network. The biases are always zero-initialized. Weight initializers
    should be carefully selected with respect to the activation functions used, to 
    enable faster convergence of the error function to the minimum. 

    - Uniform Random
    - Uniform Xavier (Glorot)
    - Uniform HE
    - Normal Random
    - Normal Xavier (Glorot)
    - Normal HE

  ### The Multi-Layer-Pereceptron:

    The MLP which is the heart of the feed-forward network architecture is a 
    class, which consists of layers (fully-connected or activation) stacked upon each other.
    It is a single unit which unifies all the above listed features to form a functional
    feed-forward network model. This model can initialized with a sequence of layers and 
    weight initializers, gradients computed with the backpropagation algorithm 
    with respect a loss function, parameters updated using the optimization algorithm,
    and the model evaluated with the metrics. 

## Building

  You can easily run the build script within the scripts folder at
  the project root.

  ```bash
  # Clone the project
  $ git clone https://github.com/ugwuvalentine262/feedfwdnet.git

  # Navigate to the project root
  $ cd feedfwdnet

  # Generate build files
  $ cmake -S . -B build -DCMAKE_BUILD_TYPE=Release

  # Build the library with the underlying build system
  $ cmake --build build --config Release
  ```

## CMAKE VARIABLES AND THEIR DEFAULT VALUES

  FFN_BUILD_EXAMPLE=ON
  FFN_BUILD_TESTS=ON
  FFN_USE_SSE=OFF
  FFN_USE_AVX=OFF
  FFN_USE_AVX512=OFF
  
## Examples

  I have implemented a very minimal use case of the library by using it
  to solve the xor problem. This example can be found within the example folder
  in the project root.

  I also implemented a more concrete example by implementing the MNIST image 
  classifier using the library.

  https://github.com/ugwuvalentine262/mnist-classifier

  NOTE: You must first build this library independently before 
  building the MNIST image classifier.
  