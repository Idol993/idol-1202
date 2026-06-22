#pragma once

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

namespace mpc {

enum class CouplingStrategy {
    LOOSE,
    STRONG,
    DIRECT,
    ITERATIVE
};

struct SimulationConfig {
    Real time_start = 0;
    Real time_end = 1.0;
    Real dt = 1e-3;
    Real dt_max = 1e-2;
    Real dt_min = 1e-6;
    int max_timesteps = 100000;
    int amr_interval = 100;
    int load_balance_interval = 100;
    int coupling_subcycles = 1;
    CouplingStrategy coupling = CouplingStrategy::STRONG;
    int max_coupling_iters = 5;
    Real coupling_tolerance = 1e-4;
    bool enable_amr = true;
    bool enable_load_balancing = true;
    int output_interval = 100;
    std::string output_dir = "output";
};

struct SimulationStats {
    int total_steps = 0;
    int amr_refinements = 0;
    int load_rebalances = 0;
    int coupling_iterations = 0;
    Real total_simulation_time = 0;
    Real avg_step_time = 0;
    Real current_time = 0;
    Real final_time = 0;
    int refined_cells_total = 0;
    int coarsened_cells_total = 0;
    Real max_imbalance = 0;
    Real avg_imbalance = 0;
    std::map<std::string, Real> residual_history;
};

class CoupledSolver {
public:
    SimulationConfig sim_config;
    SimulationStats stats;
    MaterialProperties materials;
    BoundaryConditions boundary_conditions;

    ParallelManager parallel;
    Mesh<3> mesh;
    FieldManager fields;

    AMREngine amr;
    FluidSolver fluid_solver;
    StructuralSolver structural_solver;
    ThermalSolver thermal_solver;
    ConservativeInterpolator interpolator;
    LoadBalancer load_balancer;

    Real current_time = 0;
    int current_step = 0;
    bool is_initialized = false;
    bool needs_amr_this_step = false;
    bool needs_lb_this_step = false;

    CoupledSolver() = default;

    void initialize(int* argc, char*** argv) {
        parallel.init(argc, argv);

        amr.setParallelManager(&parallel);
        fluid_solver.setParallelManager(&parallel);
        structural_solver.setParallelManager(&parallel);
        thermal_solver.setParallelManager(&parallel);
        interpolator.setParallelManager(&parallel);
        load_balancer.setParallelManager(&parallel);

        fluid_solver.config.density = materials.fluid_density;
        fluid_solver.config.viscosity = materials.fluid_viscosity;
        structural_solver.config.rho = materials.structural_density;
        structural_solver.config.E = materials.structural_youngs_modulus;
        structural_solver.config.nu = materials.structural_poisson_ratio;
        structural_solver.config.alpha = materials.structural_thermal_expansion;
        thermal_solver.config.density = materials.fluid_density;
        thermal_solver.config.specific_heat = materials.fluid_specific_heat;
        thermal_solver.config.thermal_conductivity = materials.fluid_thermal_conductivity;
        thermal_solver.config.thermal_diffusivity = materials.thermal_diffusivity_fluid;

        is_initialized = true;
    }

    void setupDefaultMesh(int nx = 10, int ny = 10, int nz = 10,
                          Real Lx = 1.0, Real Ly = 1.0, Real Lz = 1.0) {
        if (parallel.mpi.rank == 0) {
            createCartesianMesh(nx, ny, nz, Lx, Ly, Lz);
        }
        distributeMesh();
        parallel.setupGhostExchange(mesh);

        fluid_solver.initialize(mesh, fields);
        structural_solver.initialize(mesh, fields);
        thermal_solver.initialize(mesh, fields);

        mesh.computeElementGeometricQuantities();
        mesh.updateLevels();
    }

    void createCartesianMesh(int nx, int ny, int nz, Real Lx, Real Ly, Real Lz) {
        Index next_node = 0;
        Index next_elem = 0;

        for (int k = 0; k <= nz; ++k) {
            for (int j = 0; j <= ny; ++j) {
                for (int i = 0; i <= nx; ++i) {
                    Node node;
                    node.coords = Vec3{
                        Lx * i / nx,
                        Ly * j / ny,
                        Lz * k / nz
                    };
                    node.global_id = next_node++;
                    node.owner_rank = 0;
                    mesh.addNode(node);
                }
            }
        }

        auto node_id = [&](int i, int j, int k) -> Index {
            return static_cast<Index>(k) * (ny + 1) * (nx + 1)
                 + static_cast<Index>(j) * (nx + 1) + i;
        };

        for (int k = 0; k < nz; ++k) {
            for (int j = 0; j < ny; ++j) {
                for (int i = 0; i < nx; ++i) {
                    Element elem;
                    elem.type = ElementType::HEXAHEDRON;
                    elem.node_ids = {
                        node_id(i,   j,   k),
                        node_id(i+1, j,   k),
                        node_id(i+1, j+1, k),
                        node_id(i,   j+1, k),
                        node_id(i,   j,   k+1),
                        node_id(i+1, j,   k+1),
                        node_id(i+1, j+1, k+1),
                        node_id(i,   j+1, k+1)
                    };
                    elem.global_id = next_elem++;
                    elem.owner_rank = 0;
                    elem.level = 0;
                    elem.is_active = true;
                    elem.is_leaf = true;

                    Real cx = Lx * (i + 0.5) / nx;
                    Real cy = Ly * (j + 0.5) / ny;
                    Real cz = Lz * (k + 0.5) / nz;

                    if (cz > 0.6 * Lz) {
                        elem.domain = PhysicsDomain::STRUCTURAL;
                    } else if (cx < 0.1 * Lx || cx > 0.9 * Lx ||
                               cy < 0.1 * Ly || cy > 0.9 * Ly) {
                        elem.domain = PhysicsDomain::COUPLING_INTERFACE;
                    } else {
                        elem.domain = PhysicsDomain::FLUID;
                    }

                    mesh.addElement(elem);
                }
            }
        }

        buildElementNeighbors(nx, ny, nz);
        amr.next_global_node_id = next_node;
        amr.next_global_elem_id = next_elem;
    }

    void buildElementNeighbors(int nx, int ny, int nz) {
        auto elem_id = [&](int i, int j, int k) -> Index {
            if (i < 0 || i >= nx || j < 0 || j >= ny || k < 0 || k >= nz) return INVALID_ID;
            return static_cast<Index>(k) * ny * nx + static_cast<Index>(j) * nx + i;
        };

        for (int k = 0; k < nz; ++k) {
            for (int j = 0; j < ny; ++j) {
                for (int i = 0; i < nx; ++i) {
                    Index eid = elem_id(i, j, k);
                    auto& elem = mesh.elements[eid];
                    elem.neighbor_ids = {
                        elem_id(i-1, j, k),
                        elem_id(i+1, j, k),
                        elem_id(i, j-1, k),
                        elem_id(i, j+1, k),
                        elem_id(i, j, k-1),
                        elem_id(i, j, k+1)
                    };
                    elem.face_ids.assign(6, INVALID_ID);
                }
            }
        }
    }

    void distributeMesh() {
#ifdef ENABLE_MPI
        int rank = parallel.mpi.rank;
        int size = parallel.mpi.size;

        if (size <= 1) return;

        std::vector<Index> all_num_elems(size, 0);
        Index num_elems = static_cast<Index>(mesh.elements.size());
        all_num_elems[rank] = num_elems;

        MPI_Allgather(&num_elems, 1, MPI_LONG_LONG, all_num_elems.data(), 1, MPI_LONG_LONG, parallel.mpi.comm);

        Index total_elems = 0;
        for (int r = 0; r < size; ++r) total_elems += all_num_elems[r];

        if (rank == 0) {
            Index elems_per_proc = total_elems / size;
            Index offset = 0;
            for (int r = 0; r < size; ++r) {
                Index start = offset;
                Index end = offset + (r == size - 1 ? total_elems - offset : elems_per_proc);
                for (Index e = start; e < end; ++e) {
                    if (e < static_cast<Index>(mesh.elements.size())) {
                        mesh.elements[e].owner_rank = r;
                    }
                }
                offset = end;
            }
        }

        MPI_Bcast(&mesh.num_global_nodes, 1, MPI_LONG_LONG, 0, parallel.mpi.comm);
        MPI_Bcast(&mesh.num_global_elements, 1, MPI_LONG_LONG, 0, parallel.mpi.comm);

        std::vector<Element> local_elems;
        for (auto& elem : mesh.elements) {
            if (elem.owner_rank == rank) local_elems.push_back(elem);
        }
        mesh.elements = local_elems;

        std::set<Index> needed_nodes;
        for (auto& elem : mesh.elements) {
            for (auto nid : elem.node_ids) needed_nodes.insert(nid);
        }
        std::vector<Node> local_nodes;
        for (auto nid : needed_nodes) {
            if (nid < static_cast<Index>(mesh.nodes.size())) {
                local_nodes.push_back(mesh.nodes[nid]);
                local_nodes.back().owner_rank = rank;
            }
        }
        mesh.nodes = local_nodes;

        mesh.node_global_to_local.clear();
        for (Index i = 0; i < static_cast<Index>(mesh.nodes.size()); ++i) {
            mesh.node_global_to_local[mesh.nodes[i].global_id] = i;
        }
        for (auto& elem : mesh.elements) {
            for (auto& nid : elem.node_ids) {
                auto it = mesh.node_global_to_local.find(nid);
                if (it != mesh.node_global_to_local.end()) nid = it->second;
            }
        }
        mesh.elem_global_to_local.clear();
        for (Index i = 0; i < static_cast<Index>(mesh.elements.size()); ++i) {
            mesh.elem_global_to_local[mesh.elements[i].global_id] = i;
        }
#endif
    }

    void run() {
        if (!is_initialized) {
            std::cerr << "CoupledSolver not initialized!" << std::endl;
            return;
        }

        Real start_wall = getWallTime();
        current_time = sim_config.time_start;

        while (current_step < sim_config.max_timesteps &&
               current_time < sim_config.time_end) {

            Real dt = computeStableTimestep();
            dt = std::min(dt, sim_config.time_end - current_time);

            needs_amr_this_step = (current_step > 0 && current_step % sim_config.amr_interval == 0
                                   && sim_config.enable_amr);
            needs_lb_this_step = (current_step > 0 && current_step % sim_config.load_balance_interval == 0
                                  && sim_config.enable_load_balancing);

            if (needs_amr_this_step) performAMR();
            if (needs_lb_this_step) performLoadBalancing();

            solveCoupledStep(dt);

            current_time += dt;
            current_step++;

            if (current_step % sim_config.output_interval == 0) {
                outputDiagnostics();
            }

            if (parallel.mpi.rank == 0) {
                printProgress();
            }
        }

        Real end_wall = getWallTime();
        stats.total_simulation_time = end_wall - start_wall;
        stats.avg_step_time = stats.total_simulation_time / std::max(1, current_step);
        stats.final_time = current_time;
        stats.total_steps = current_step;

        if (parallel.mpi.rank == 0) {
            printFinalStats();
        }

        parallel.finalize();
    }

    Real computeStableTimestep() {
        Real dt_cfl = INF;
        Real dt_diff = INF;
        Real dt_struct = INF;

        auto velocity = fields.getField<VectorField>("velocity");
        auto temp = fields.getField<ScalarField>("temperature");

        for (Index i = 0; i < static_cast<Index>(mesh.elements.size()); ++i) {
            const auto& elem = mesh.elements[i];
            if (!elem.is_active) continue;
            Real h = mesh.characteristicLength(elem);

            if (elem.domain == PhysicsDomain::FLUID || elem.domain == PhysicsDomain::COUPLING_INTERFACE) {
                if (velocity && i < velocity->size) {
                    Real u = (*velocity)[i].norm() + EPS;
                    dt_cfl = std::min(dt_cfl, 0.5 * h / u);
                }
                Real alpha = materials.thermal_diffusivity_fluid;
                dt_diff = std::min(dt_diff, 0.25 * h * h / alpha);
            }
            if (elem.domain == PhysicsDomain::STRUCTURAL) {
                Real c = std::sqrt(materials.structural_youngs_modulus / materials.structural_density);
                dt_struct = std::min(dt_struct, h / (20.0 * c));
            }
        }

        if (parallel) {
            dt_cfl = parallel.mpi.minReduce(dt_cfl);
            dt_diff = parallel.mpi.minReduce(dt_diff);
            dt_struct = parallel.mpi.minReduce(dt_struct);
        }

        Real dt = std::min({dt_cfl, dt_diff, dt_struct, sim_config.dt_max});
        dt = std::max(dt, sim_config.dt_min);
        return dt;
    }

    void solveCoupledStep(Real dt) {
        if (sim_config.coupling == CouplingStrategy::LOOSE) {
            solveLooseCoupling(dt);
        } else if (sim_config.coupling == CouplingStrategy::STRONG) {
            solveStrongCoupling(dt);
        } else {
            solveDirectCoupling(dt);
        }
    }

    void solveLooseCoupling(Real dt) {
        Real res_t = thermal_solver.solve(mesh, fields, dt);
        exchangeTemperatureData();

        Real res_f = fluid_solver.solve(mesh, fields, dt);
        exchangeFluidToStructureData();

        Real res_s = structural_solver.solve(mesh, fields, dt, current_time);
        exchangeStructureToFluidData();

        stats.residual_history["fluid"] = res_f;
        stats.residual_history["structural"] = res_s;
        stats.residual_history["thermal"] = res_t;
    }

    void solveStrongCoupling(Real dt) {
        auto pressure = fields.getField<ScalarField>("pressure");
        auto temperature = fields.getField<ScalarField>("temperature");
        auto displacement = fields.getField<VectorField>("displacement_struct");
        if (!pressure || !temperature || !displacement) {
            solveLooseCoupling(dt);
            return;
        }

        std::vector<Real> pressure_prev(pressure->size);
        std::vector<Real> temp_prev(temperature->size);
        std::vector<Vec3> disp_prev(displacement->size);
        for (Index i = 0; i < pressure->size; ++i) pressure_prev[i] = (*pressure)[i];
        for (Index i = 0; i < temperature->size; ++i) temp_prev[i] = (*temperature)[i];
        for (Index i = 0; i < displacement->size; ++i) disp_prev[i] = (*displacement)[i];

        int iter = 0;
        Real total_residual = INF;

        for (iter = 0; iter < sim_config.max_coupling_iters && total_residual > sim_config.coupling_tolerance; ++iter) {
            for (int sub = 0; sub < sim_config.coupling_subcycles; ++sub) {
                Real sub_dt = dt / sim_config.coupling_subcycles;
                thermal_solver.solve(mesh, fields, sub_dt);
            }
            exchangeTemperatureData();

            fluid_solver.solve(mesh, fields, dt);
            exchangeFluidToStructureData();

            structural_solver.solve(mesh, fields, dt, current_time);
            exchangeStructureToFluidData();

            Real res_p = 0, res_T = 0, res_d = 0;
            for (Index i = 0; i < pressure->size; ++i) {
                res_p = std::max(res_p, std::abs((*pressure)[i] - pressure_prev[i]));
                pressure_prev[i] = (*pressure)[i];
            }
            for (Index i = 0; i < temperature->size; ++i) {
                res_T = std::max(res_T, std::abs((*temperature)[i] - temp_prev[i]));
                temp_prev[i] = (*temperature)[i];
            }
            for (Index i = 0; i < displacement->size; ++i) {
                res_d = std::max(res_d, ((*displacement)[i] - disp_prev[i]).norm());
                disp_prev[i] = (*displacement)[i];
            }

            total_residual = res_p + res_T + res_d;
            if (parallel) total_residual = parallel.mpi.maxReduce(total_residual);
        }

        stats.coupling_iterations += iter;
        stats.residual_history["coupling"] = total_residual;
    }

    void solveDirectCoupling(Real dt) {
        solveLooseCoupling(dt);
    }

    void exchangeFluidToStructureData() {
        auto pressure = fields.getField<ScalarField>("pressure");
        auto temperature = fields.getField<ScalarField>("temperature");
        if (!pressure) return;

        if (!fields.hasField("pressure_on_structure")) {
            fields.createField<ScalarField>("pressure_on_structure", PhysicsDomain::STRUCTURAL);
        }
        auto ps = fields.getField<ScalarField>("pressure_on_structure");
        ps->resize(mesh.elements.size());

        if (!fields.hasField("surface_force")) {
            fields.createField<VectorField>("surface_force", PhysicsDomain::STRUCTURAL, 3);
        }
        auto sf = fields.getField<VectorField>("surface_force");
        sf->resize(mesh.elements.size());

        interpolator.transferFluidPressureToStructure(mesh, *pressure, *ps, *sf);

        if (temperature) {
            interpolator.transferFluidTemperatureToStructure(mesh, *temperature, *temperature);
        }
    }

    void exchangeStructureToFluidData() {
        auto disp = fields.getField<VectorField>("displacement");
        auto temperature = fields.getField<ScalarField>("temperature");
        if (temperature) {
            interpolator.transferStructureTemperatureToFluid(mesh, *temperature, *temperature,
                                                             disp ? *disp : VectorField(),
                                                             ScalarField());
        }
    }

    void exchangeTemperatureData() {
        auto temperature = fields.getField<ScalarField>("temperature");
        if (temperature && parallel.has_ghosts) {
            parallel.exchangeScalarField(*temperature, temperature->size);
        }
    }

    void performAMR() {
        auto [refined, coarsened] = amr.adaptiveRefinement(mesh, fields);
        amr.resetRefinementState(mesh);

        stats.refined_cells_total += refined;
        stats.coarsened_cells_total += coarsened;
        stats.amr_refinements++;

        fluid_solver.initialize(mesh, fields);
        structural_solver.initialize(mesh, fields);
        thermal_solver.initialize(mesh, fields);
    }

    void performLoadBalancing() {
        Real imb = load_balancer.computeLoadImbalance(mesh);
        stats.max_imbalance = std::max(stats.max_imbalance, imb);
        stats.avg_imbalance += imb;

        if (load_balancer.needsRepartitioning(mesh)) {
            load_balancer.repartition(mesh, fields);
            stats.load_rebalances++;

            parallel.setupGhostExchange(mesh);
            fluid_solver.initialize(mesh, fields);
            structural_solver.initialize(mesh, fields);
            thermal_solver.initialize(mesh, fields);
        }
    }

    Real getWallTime() const {
#ifdef ENABLE_MPI
        return MPI_Wtime();
#else
        return 0;
#endif
    }

    void outputDiagnostics() {
        if (parallel.mpi.rank != 0) return;

        Real imb = load_balancer.last_imbalance;
        auto pressure = fields.getField<ScalarField>("pressure");
        auto velocity = fields.getField<VectorField>("velocity");
        auto temperature = fields.getField<ScalarField>("temperature");
        auto displacement = fields.getField<VectorField>("displacement");

        std::ofstream diag(sim_config.output_dir + "/diagnostics.csv",
                          current_step == sim_config.output_interval ? std::ios::out : std::ios::app);
        if (current_step == sim_config.output_interval) {
            diag << "step,time,imb,p_max,p_min,v_max,T_max,T_min,disp_max\n";
        }
        diag << current_step << "," << current_time << "," << imb;
        if (pressure) diag << "," << pressure->max() << "," << pressure->min();
        else diag << ",0,0";
        if (velocity) {
            Real vmax = 0;
            for (Index i = 0; i < velocity->size; ++i) vmax = std::max(vmax, (*velocity)[i].norm());
            diag << "," << vmax;
        } else diag << ",0";
        if (temperature) diag << "," << temperature->max();
        else diag << ",0";
        if (displacement) {
            Real dmax = 0;
            for (Index i = 0; i < displacement->size; ++i) dmax = std::max(dmax, (*displacement)[i].norm());
            diag << "," << dmax;
        } else diag << ",0";
        diag << "\n";
    }

    void printProgress() {
        Real pct = 100.0 * current_time / sim_config.time_end;
        std::cout << "[" << current_step << "] t=" << current_time
                  << " (" << pct << "%) | ";
        for (auto& kv : stats.residual_history) {
            std::cout << kv.first << "=" << kv.second << " ";
        }
        std::cout << "| LB_imb=" << load_balancer.last_imbalance;
        if (needs_amr_this_step) std::cout << " [AMR]";
        if (needs_lb_this_step) std::cout << " [LB]";
        std::cout << std::endl;
    }

    void printFinalStats() const {
        std::cout << "\n========== Simulation Complete ==========\n";
        std::cout << "Total steps: " << stats.total_steps << "\n";
        std::cout << "Final time:  " << stats.final_time << "\n";
        std::cout << "Wall time:   " << stats.total_simulation_time << " s\n";
        std::cout << "Avg step:    " << stats.avg_step_time * 1000 << " ms\n";
        std::cout << "AMR passes:  " << stats.amr_refinements << "\n";
        std::cout << "LB passes:   " << stats.load_rebalances << "\n";
        std::cout << "Refined:     " << stats.refined_cells_total << "\n";
        std::cout << "Coarsened:   " << stats.coarsened_cells_total << "\n";
        std::cout << "Max imbalance: " << stats.max_imbalance * 100 << "%\n";
        std::cout << "=========================================\n";
    }
};

} // namespace mpc
