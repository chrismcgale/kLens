cmake_minimum_required(VERSION 3.25)
project(kLens LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
option(KLENS_CUDA "Build the GPU kernels if a CUDA compiler is found" ON)

find_package(OpenMP REQUIRED COMPONENTS CXX)

# CUDA must be enabled before the first target, or the target gets no architecture.
if(KLENS_CUDA)
  include(CheckLanguage)
  check_language(CUDA)
endif()
if(KLENS_CUDA AND CMAKE_CUDA_COMPILER)
  if(NOT CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES native)  # build for the GPU in this machine
  endif()
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
  set(CMAKE_CUDA_STANDARD 20)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  set(have_cuda TRUE)
else()
  set(have_cuda FALSE)
  message(STATUS "Building the CPU version only")
endif()

add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-Wall> $<$<COMPILE_LANGUAGE:CXX>:-Wextra>)

add_library(klens STATIC src/inputs.cpp src/cpu.cpp src/cpu_reference.cpp src/scenes.cpp)
target_include_directories(klens PUBLIC src)
target_link_libraries(klens PUBLIC OpenMP::OpenMP_CXX)
# Only the timed CPU baseline gets relaxed maths, so GCC can vectorise sin and cos.
set_source_files_properties(src/cpu.cpp PROPERTIES
  COMPILE_OPTIONS "-O3;-march=native;-ffast-math")
if(have_cuda)
  target_sources(klens PRIVATE src/kernel.cu)
  target_compile_definitions(klens PUBLIC KLENS_HAVE_CUDA)
  target_link_libraries(klens PUBLIC CUDA::cudart)
  add_library(klens_nufft STATIC src/nufft.cu src/normal_op.cu src/cg.cu
              src/realtime.cu)
  target_include_directories(klens_nufft PUBLIC src)
  target_compile_options(klens_nufft PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>)
  target_link_libraries(klens_nufft PUBLIC CUDA::cudart CUDA::cufft)
endif()

add_executable(klens_run apps/klens_run.cpp)
target_link_libraries(klens_run PRIVATE klens)

add_executable(bench_sum bench/bench_sum.cpp)
target_link_libraries(bench_sum PRIVATE klens)
if(have_cuda)
  add_executable(bench_fft bench/bench_fft.cpp)
  target_link_libraries(bench_fft PRIVATE klens CUDA::cufft)
endif()

# The comparison with other libraries. Not built by default:
#   -DKLENS_FINUFFT_PREFIX=<installed FINUFFT with CUDA>  -DKLENS_VKFFT=<VkFFT source>
set(KLENS_FINUFFT_PREFIX "" CACHE PATH "Installed FINUFFT and cuFINUFFT for bench_recon")
set(KLENS_VKFFT "" CACHE PATH "VkFFT source directory for bench_recon")
if(have_cuda AND KLENS_FINUFFT_PREFIX AND KLENS_VKFFT)
  find_package(finufft CONFIG REQUIRED PATHS ${KLENS_FINUFFT_PREFIX} NO_DEFAULT_PATH)
  add_executable(bench_recon bench/recon/bench_recon.cpp bench/recon/baselines.cu
                 bench/recon/vkfft.cpp)
  target_include_directories(bench_recon SYSTEM PRIVATE ${KLENS_VKFFT}/vkFFT
                             ${KLENS_FINUFFT_PREFIX}/include)
  target_link_libraries(bench_recon PRIVATE klens_nufft finufft::finufft finufft::cufinufft
                        OpenMP::OpenMP_CXX CUDA::cufft CUDA::nvrtc CUDA::cuda_driver)
  add_executable(bench_stream bench/recon/bench_stream.cpp bench/recon/stream.cu)
  target_include_directories(bench_stream SYSTEM PRIVATE ${KLENS_FINUFFT_PREFIX}/include)
  target_link_libraries(bench_stream PRIVATE klens_nufft finufft::finufft finufft::cufinufft
                        OpenMP::OpenMP_CXX CUDA::cufft)
endif()

include(CTest)
if(BUILD_TESTING)
  find_package(Catch2 3 REQUIRED)
  include(Catch)
  add_executable(test_klens tests/test_klens.cpp)
  target_link_libraries(test_klens PRIVATE klens Catch2::Catch2WithMain)
  if(have_cuda)
    target_link_libraries(test_klens PRIVATE CUDA::cufft)
  endif()
  catch_discover_tests(test_klens)
  if(have_cuda)
    add_executable(test_nufft tests/test_nufft.cpp)
    target_link_libraries(test_nufft PRIVATE klens_nufft Catch2::Catch2WithMain OpenMP::OpenMP_CXX)
    catch_discover_tests(test_nufft)
  endif()
endif()
