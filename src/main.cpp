#include "types.h"
#include "mesh.h"
#include "fields.h"
#include "parallel_manager.h"
#include "amr_engine.h"
#include "fluid_solver.h"
#include "structural_solver.h"
#include "thermal_solver.h"
#include "conservative_interpolator.h"
#include "load_balancer.h"
#include "coupled_solver.h"
#include <iostream>
#include <string>
#include <memory>

using namespace mpc;

void printUsage(const char* prog) {
    std::cout << "Usage: " << prog << " [options]\n"
              << "Options:\n"
              << "  -nx N       Grid cells in X (default: 8)\n"
              << "  -ny N       Grid cells in Y (default: 8)\n"
              << "  -nz N       Grid cells in Z (default: 8)\n"
              << "  -t_end T    Simulation end time (default: 0.1)\n"
              << "  -dt DT      Time step (default: 1e-3)\n"
              << "  -amr N      AMR interval steps (default: 100)\n"
              << "  -lb N       Load balance interval (default: 100)\n"
              << "  -no-amr     Disable adaptive mesh refinement\n"
              << "  -no-lb      Disable dynamic load balancing\n"
              << "  -o DIR      Output directory (default: output)\n"
              << "  -h          Show this help\n";
}

int main(int argc, char* argv[]) {
    int nx = 8, ny = 8, nz = 8;
    double t_end = 0.1;
    double dt = 1e-3;
    int amr_int = 100;
    int lb_int = 100;
    bool enable_amr = true;
    bool enable_lb = true;
    std::string outdir = "output";

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "-h" || arg == "--help") {
            printUsage(argv[0]);
            return 0;
        } else if (arg == "-nx" && i + 1 < argc) nx = std::atoi(argv[++i]);
        else if (arg == "-ny" && i + 1 < argc) ny = std::atoi(argv[++i]);
        else if (arg == "-nz" && i + 1 < argc) nz = std::atoi(argv[++i]);
        else if (arg == "-t_end" && i + 1 < argc) t_end = std::atof(argv[++i]);
        else if (arg == "-dt" && i + 1 < argc) dt = std::atof(argv[++i]);
        else if (arg == "-amr" && i + 1 < argc) amr_int = std::atoi(argv[++i]);
        else if (arg == "-lb" && i + 1 < argc) lb_int = std::atoi(argv[++i]);
        else if (arg == "-no-amr") enable_amr = false;
        else if (arg == "-no-lb") enable_lb = false;
        else if (arg == "-o" && i + 1 < argc) outdir = argv[++i];
    }

    CoupledSolver solver;
    solver.initialize(&argc, &argv);

    solver.sim_config.time_end = t_end;
    solver.sim_config.dt = dt;
    solver.sim_config.amr_interval = amr_int;
    solver.sim_config.load_balance_interval = lb_int;
    solver.sim_config.enable_amr = enable_amr;
    solver.sim_config.enable_load_balancing = enable_lb;
    solver.sim_config.output_dir = outdir;
    solver.sim_config.coupling = CouplingStrategy::STRONG;
    solver.sim_config.max_coupling_iters = 3;
    solver.sim_config.output_interval = 10;
    solver.sim_config.max_timesteps = 5000;

    solver.amr.config.max_refinement_level = 4;
    solver.amr.config.refine_tolerance = 5e-3;
    solver.amr.config.coarsen_tolerance = 5e-5;

    int rank = solver.parallel.mpi.rank;
    if (rank == 0) {
        std::cout << "========================================\n"
                  << "  Multi-Physics Coupling Simulator\n"
                  << "  Fluid-Structure-Thermal Interaction\n"
                  << "========================================\n"
                  << "Grid:       " << nx << "x" << ny << "x" << nz << "\n"
                  << "End time:   " << t_end << "\n"
                  << "Time step:  " << dt << "\n"
                  << "AMR:        " << (enable_amr ? "ON" : "OFF")
                  << " (every " << amr_int << " steps)\n"
                  << "Load Bal:   " << (enable_lb ? "ON" : "OFF")
                  << " (every " << lb_int << " steps)\n"
                  << "MPI ranks:  " << solver.parallel.mpi.size << "\n"
                  << "========================================\n\n";
    }

    solver.setupDefaultMesh(nx, ny, nz, 1.0, 1.0, 1.0);

    auto temp = solver.fields.getField<ScalarField>("temperature");
    if (temp) {
        for (Index i = 0; i < static_cast<Index>(solver.mesh.elements.size()); ++i) {
            const auto& elem = solver.mesh.elements[i];
            if (elem.domain == PhysicsDomain::STRUCTURAL) {
                (*temp)[i] = 350.0;
            } else if (elem.centroid[1] < 0.2) {
                (*temp)[i] = 320.0;
            } else {
                (*temp)[i] = 298.0;
            }
        }
    }

    auto heat_src = solver.fields.getField<ScalarField>("heat_source");
    if (heat_src) {
        for (Index i = 0; i < static_cast<Index>(solver.mesh.elements.size()); ++i) {
            const auto& elem = solver.mesh.elements[i];
            if (elem.centroid[0] > 0.4 && elem.centroid[0] < 0.6 &&
                elem.centroid[1] > 0.4 && elem.centroid[1] < 0.6 &&
                elem.domain == PhysicsDomain::FLUID) {
                (*heat_src)[i] = 1e6;
            }
        }
    }

    if (rank == 0) {
        std::cout << "Starting simulation..." << std::endl;
    }

    solver.run();

    if (rank == 0) {
        std::cout << "\nSimulation complete." << std::endl;
    }

    return 0;
}
