#!/bin/sh

set -e 

# Go to the folder where the script is located
cd "$(dirname "$0")"

# Go to the folder where CmakeLists.txt is located
cd ..

# Create a folder for build files if it doesn't exist
mkdir -p build 

# Run CMake to configure the project
cmake -S . -B build -DFFN_BUILD_EXAMPLE=ON -DFFN_BUILD_TESTS=ON -DFFN_USE_SSE=OFF -DFFN_USE_AVX=OFF -DFFN_USE_AVX512=OFF -DCMAKE_BUILD_TYPE=Release

# Build the project 
cmake --build build --config Release

echo "Finished building FeedFwdNet!"