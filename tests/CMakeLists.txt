add_executable(test_mpc test_main.cpp)
target_link_libraries(test_mpc PRIVATE mpc_common)

if(MPI_FOUND)
    target_link_libraries(test_mpc PRIVATE MPI::MPI_CXX)
endif()

add_test(NAME test_mpc COMMAND test_mpc)
