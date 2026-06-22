add_executable(fsi_thermal fsi_thermal.cpp)
target_link_libraries(fsi_thermal PRIVATE mpc_common)

if(MPI_FOUND)
    target_link_libraries(fsi_thermal PRIVATE MPI::MPI_CXX)
endif()
