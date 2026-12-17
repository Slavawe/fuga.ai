cmake_minimum_required(VERSION 3.20)
project(fuga_cuda LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_ARCHITECTURES 75)  # GTX 1660 Ti: Turing sm_75

add_library(fuga_cuda SHARED fuga_cuda.cu mamba_scan.cu mamba_scan_backward.cu mamba_scan_sel.cu
            hourglass_block.cu)
target_include_directories(fuga_cuda PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
find_library(CUBLAS_LIB cublas REQUIRED)
find_library(CUDART_LIB cudart REQUIRED)
target_link_libraries(fuga_cuda PRIVATE ${CUBLAS_LIB} ${CUDART_LIB})
