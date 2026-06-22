#include "coupled_solver.h"
#include <iostream>

using namespace mpc;

int main(int argc, char* argv[]) {
    CoupledSolver solver;
    solver.initialize(&argc, &argv);

    solver.sim_config.time_end = 0.05;
    solver.sim_config.dt = 1e-3;
    solver.sim_config.amr_interval = 20;
    solver.sim_config.load_balance_interval = 50;
    solver.sim_config.output_interval = 5;
    solver.sim_config.enable_amr = true;
    solver.sim_config.enable_load_balancing = true;
    solver.sim_config.coupling = CouplingStrategy::STRONG;
    solver.sim_config.max_coupling_iters = 2;

    solver.amr.config.max_refinement_level = 3;
    solver.amr.config.refine_tolerance = 1e-2;
    solver.load_balancer.config.repartition_threshold = 0.15;

    solver.setupDefaultMesh(6, 6, 8, 1.0, 1.0, 1.5);

    auto temp = solver.fields.getField<ScalarField>("temperature");
    if (temp) {
        for (Index i = 0; i < static_cast<Index>(solver.mesh.elements.size()); ++i) {
            const auto& elem = solver.mesh.elements[i];
            if (elem.centroid[2] > 1.0) {
                (*temp)[i] = 373.0;
            } else if (elem.centroid[0] > 0.45 && elem.centroid[0] < 0.55 &&
                       elem.centroid[2] > 0.5 && elem.centroid[2] < 0.8) {
                (*temp)[i] = 350.0;
            } else {
                (*temp)[i] = 298.0;
            }
        }
    }

    auto velocity = solver.fields.getField<VectorField>("velocity");
    if (velocity) {
        for (Index i = 0; i < static_cast<Index>(solver.mesh.elements.size()); ++i) {
            const auto& elem = solver.mesh.elements[i];
            if (elem.domain == PhysicsDomain::FLUID || elem.domain == PhysicsDomain::COUPLING_INTERFACE) {
                Real vy = 0.5 * std::sin(M_PI * elem.centroid[0]);
                (*velocity)[i] = Vec3{0.0, vy, 0.0};
            }
        }
    }

    auto heat_src = solver.fields.getField<ScalarField>("heat_source");
    if (heat_src) {
        for (Index i = 0; i < static_cast<Index>(solver.mesh.elements.size()); ++i) {
            const auto& elem = solver.mesh.elements[i];
            if (elem.centroid[0] > 0.4 && elem.centroid[0] < 0.6 &&
                elem.centroid[1] > 0.4 && elem.centroid[1] < 0.6 &&
                elem.centroid[2] > 0.2 && elem.centroid[2] < 0.5 &&
                elem.domain == PhysicsDomain::FLUID) {
                (*heat_src)[i] = 5e5;
            }
        }
    }

    if (solver.parallel.mpi.rank == 0) {
        std::cout << "=== Example: FSI with Thermal Coupling ===" << std::endl;
        std::cout << "Model: Heated flexible plate in cross-flow" << std::endl;
    }

    solver.run();
    return 0;
}
