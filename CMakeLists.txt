cmake_minimum_required(VERSION 4.1.2)

project(FeedFwdNet)

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}/bin)
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}/lib)

option(FFN_BUILD_EXAMPLE "Build example implementing the xor problem" ON)
option(FFN_BUILD_TESTS "Build tests" ON)
option(FFN_USE_SSE "Use SSE instruction set" OFF)
option(FFN_USE_AVX "Use AVX instruction set" OFF)
option(FFN_USE_AVX512 "Use AVX512F instruction set" OFF)

message(STATUS "FFN_BUILD_EXAMPLE = ${FFN_BUILD_EXAMPLE}")
message(STATUS "FFN_BUILD_TESTS = ${FFN_BUILD_TESTS}")
message(STATUS "FFN_USE_SSE = ${FFN_USE_SSE}")
message(STATUS "FFN_USE_AVX = ${FFN_USE_AVX}")
message(STATUS "FFN_USE_AVX512 = ${FFN_USE_AVX512}")

set(FFN_COMPILER_FLAGS
  -std=c++23
  -Wall
  -Wextra
  -O2
  -O3
)

add_library(feedfwdnet

  src/layer/leaky_relu.cpp 
  src/layer/dense.cpp
  src/layer/weights.cpp
  src/layer/relu.cpp 
  src/layer/sigmoid.cpp
  src/layer/softmax.cpp 
  src/layer/tanh.cpp

  src/metric/binary_accuracy.cpp
  src/metric/categorical_accuracy.cpp
  src/metric/root_mean_squared_error.cpp
  src/metric/loss/binary_cross_entropy.cpp
  src/metric/loss/categorical_cross_entropy.cpp
  src/metric/loss/mean_absolute_error.cpp
  src/metric/loss/mean_squared_error.cpp
  src/metric/loss/bce_with_logits.cpp
  src/metric/loss/cce_with_logits.cpp
  src/metric/loss/huber.cpp

  src/common/matrix.cpp 
  src/common/params.cpp
  
  src/optimizer/adagrad.cpp
  src/optimizer/adam.cpp
  src/optimizer/gradient_descent.cpp
  src/optimizer/momentum.cpp
  src/optimizer/rmsprop.cpp

  src/weight_init/normal_he.cpp
  src/weight_init/normal_random.cpp
  src/weight_init/normal_xavier.cpp
  src/weight_init/uniform_he.cpp
  src/weight_init/uniform_random.cpp
  src/weight_init/uniform_xavier.cpp

  src/mlp.cpp

)

if (FFN_USE_AVX512)
  if (CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    list(APPEND FFN_COMPILER_FLAGS -mavx512f -mavx512dq -mfma -DUSE_SIMD=1 -DUSE_AVX512=1)
  else()
    message(WARNING "SIMD intrinsic is only supported for GNU and Clang")
  endif()
elseif(FFN_USE_AVX)
  if (CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    list(APPEND FFN_COMPILER_FLAGS -mavx -mfma -DUSE_SIMD=1 -DUSE_AVX=1)
  else()
    message(WARNING "SIMD intrinsic is only supported for GNU and Clang")
  endif()
elseif(FFN_USE_SSE)
  if (CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    list(APPEND FFN_COMPILER_FLAGS -msse -mfma -DUSE_SIMD=1 -DUSE_SSE=1)
  else()
    message(WARNING "SIMD intrinsic is only supported for GNU and Clang")
  endif()
endif()

target_compile_options(feedfwdnet PUBLIC ${FFN_COMPILER_FLAGS})

target_include_directories(feedfwdnet
  PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/utils
)

if (FFN_BUILD_EXAMPLE) 
  add_executable(xor_problem example/main.cpp)
  target_link_libraries(xor_problem feedfwdnet)
endif()

if (FFN_BUILD_TESTS)
  add_executable(unit_tests tests/main.cpp)
  target_link_libraries(unit_tests feedfwdnet)
endif()

export(
  TARGETS feedfwdnet
  FILE "${CMAKE_CURRENT_BINARY_DIR}/FeedFwdNetTargets.cmake"
  NAMESPACE FeedFwdNet::
)

configure_file(
  "${CMAKE_CURRENT_SOURCE_DIR}/cmake/FeedFwdNetConfig.cmake.in"
  "${CMAKE_CURRENT_BINARY_DIR}/FeedFwdNetConfig.cmake"
  @ONLY
)