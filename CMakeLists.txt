cmake_minimum_required(VERSION 3.18)
project(ddz_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(Python3_FIND_VIRTUALENV FIRST)
find_package(Python3 REQUIRED COMPONENTS Interpreter Development.Module)
execute_process(
  COMMAND "${Python3_EXECUTABLE}" -m pybind11 --cmakedir
  OUTPUT_VARIABLE pybind11_DIR
  OUTPUT_STRIP_TRAILING_WHITESPACE
  RESULT_VARIABLE pybind11_rc
)
if(NOT pybind11_rc EQUAL 0)
  message(FATAL_ERROR "Failed to locate pybind11 CMake directory via ${Python3_EXECUTABLE}")
endif()
find_package(pybind11 CONFIG REQUIRED)

find_package(Threads REQUIRED)

if(MSVC)
  set(DDZ_COMPILE_OPTIONS /O2 /W3 /utf-8 /EHsc /bigobj)
  set(DDZ_COMPILE_DEFINITIONS NOMINMAX _CRT_SECURE_NO_WARNINGS)
else()
  set(DDZ_COMPILE_OPTIONS -O3 -Wall -Wextra -Wno-unused-parameter -march=native)
  set(DDZ_COMPILE_DEFINITIONS "")
endif()

function(ddz_configure_module target_name)
  target_link_libraries(${target_name} PRIVATE Threads::Threads)
  target_include_directories(${target_name} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/cpp")
  target_compile_options(${target_name} PRIVATE ${DDZ_COMPILE_OPTIONS})
  if(DDZ_COMPILE_DEFINITIONS)
    target_compile_definitions(${target_name} PRIVATE ${DDZ_COMPILE_DEFINITIONS})
  endif()
  set_target_properties(${target_name} PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/ddz"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/ddz"
  )
  foreach(cfg DEBUG RELEASE RELWITHDEBINFO MINSIZEREL)
    set_target_properties(${target_name} PROPERTIES
      LIBRARY_OUTPUT_DIRECTORY_${cfg} "${CMAKE_CURRENT_SOURCE_DIR}/ddz"
      RUNTIME_OUTPUT_DIRECTORY_${cfg} "${CMAKE_CURRENT_SOURCE_DIR}/ddz"
    )
  endforeach()
endfunction()

pybind11_add_module(_ddz_cpp MODULE
  cpp/cards.cc
  cpp/moves.cc
  cpp/auction.cc
  cpp/score.cc
  cpp/table.cc
  cpp/env_pool.cc
  cpp/bindings.cc
)
ddz_configure_module(_ddz_cpp)

pybind11_add_module(_ddz_search_cpp MODULE
  cpp/cards.cc
  cpp/moves.cc
  cpp/auction.cc
  cpp/score.cc
  cpp/table.cc
  cpp/belief_dp.cc
  cpp/alphabeta.cc
  cpp/hand_plan.cc
  cpp/closing.cc
  cpp/batched_rollout.cc
  cpp/search_bindings.cc
)
ddz_configure_module(_ddz_search_cpp)
