cmake_minimum_required(VERSION 3.16)
project(aether_ctrl_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_executable(bench_controller bench_controller.cpp)
target_compile_options(bench_controller PRIVATE -O3)

add_executable(bench_slab_os_kernel bench_slab_os_kernel.cpp)
target_compile_options(bench_slab_os_kernel PRIVATE -O3)
