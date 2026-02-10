@echo off 

REM Go to the folder where this script is located
cd /d "%~dp0"

REM Go to the folder where CmakeLists.txt is located
cd ..

REM Create a folder for build files if it doesn't exist
if not exist build mkdir build

REM Run CMake to configure the project
cmake -S . -B build -DFFN_BUILD_EXAMPLE=ON -DFFN_BUILD_TESTS=ON -DFFN_USE_SSE=OFF -DFFN_USE_AVX=OFF -DFFN_USE_AVX512=OFF -DCMAKE_BUILD_TYPE=Release || exit /b

REM Build the project 
cmake --build build --config Release || exit /b

echo Finished building FeedFwdNet!