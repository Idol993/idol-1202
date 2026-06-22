cmake_minimum_required(VERSION 3.18)
project(MultiPhysicsCoupling VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(ENABLE_MPI "Enable MPI parallelization" ON)
option(ENABLE_PARMETIS "Enable ParMETIS for load balancing" ON)
option(ENABLE_TESTS "Enable tests" ON)
option(BUILD_EXAMPLES "Build example simulations" ON)

if(ENABLE_MPI)
    find_package(MPI REQUIRED)
    add_definitions(-DENABLE_MPI)
endif()

find_package(Eigen3 3.3 QUIET)
if(NOT Eigen3_FOUND)
    include(FetchContent)
    FetchContent_Declare(
        eigen
        GIT_REPOSITORY https://gitlab.com/libeigen/eigen.git
        GIT_TAG 3.4.0
    )
    FetchContent_MakeAvailable(eigen)
endif()

set(MPC_INCLUDE_DIRS
    ${CMAKE_SOURCE_DIR}/src
    ${CMAKE_SOURCE_DIR}/src/common
    ${CMAKE_SOURCE_DIR}/src/amr
    ${CMAKE_SOURCE_DIR}/src/solvers
    ${CMAKE_SOURCE_DIR}/src/coupling
    ${CMAKE_SOURCE_DIR}/src/load_balancer
    ${CMAKE_SOURCE_DIR}/src/parallel
)

add_subdirectory(src)

add_executable(mpc_solver src/main.cpp)
target_link_libraries(mpc_solver PRIVATE mpc_common)
target_include_directories(mpc_solver PRIVATE ${MPC_INCLUDE_DIRS})

if(ENABLE_MPI AND MPI_FOUND)
    target_link_libraries(mpc_solver PRIVATE MPI::MPI_CXX)
endif()

if(ENABLE_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()

if(BUILD_EXAMPLES)
    add_subdirectory(examples)
endif()
