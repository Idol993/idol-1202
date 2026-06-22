add_library(mpc_common INTERFACE)
target_include_directories(mpc_common INTERFACE
    ${CMAKE_SOURCE_DIR}/src
    ${CMAKE_SOURCE_DIR}/src/common
    ${CMAKE_SOURCE_DIR}/src/amr
    ${CMAKE_SOURCE_DIR}/src/solvers
    ${CMAKE_SOURCE_DIR}/src/solvers/fluid
    ${CMAKE_SOURCE_DIR}/src/solvers/structural
    ${CMAKE_SOURCE_DIR}/src/solvers/thermal
    ${CMAKE_SOURCE_DIR}/src/coupling
    ${CMAKE_SOURCE_DIR}/src/load_balancer
    ${CMAKE_SOURCE_DIR}/src/parallel
)

if(MPI_FOUND)
    target_link_libraries(mpc_common INTERFACE MPI::MPI_CXX)
endif()

if(TARGET Eigen3::Eigen)
    target_link_libraries(mpc_common INTERFACE Eigen3::Eigen)
endif()

target_compile_features(mpc_common INTERFACE cxx_std_17)
