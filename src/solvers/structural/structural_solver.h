#pragma once

#include "types.h"
#include "mesh.h"
#include "fields.h"
#include "parallel_manager.h"

namespace mpc {

struct StructuralSolverConfig {
    Real rho = 7800.0;
    Real E = 2.1e11;
    Real nu = 0.3;
    Real alpha = 1.2e-5;
    bool enable_geometric_nonlinearity = false;
    bool enable_thermal_strain = true;
    Real newmark_beta = 0.25;
    Real newmark_gamma = 0.5;
    Real damping_alpha = 0.01;
    Real damping_beta = 0.001;
    Real linear_solver_tolerance = 1e-8;
    int max_newton_iterations = 30;
    Real newton_tolerance = 1e-6;
    Real gravity = 9.81;
};

class FEMSystem {
public:
    std::vector<Real> K;
    std::vector<Real> M;
    std::vector<Real> C;
    std::vector<Real> F_ext;
    std::vector<Real> F_int;
    std::vector<Real> rhs;
    Index n_dofs = 0;
    int nnz_per_row = 27;
    std::vector<std::vector<std::pair<Index, Real>>> K_triplets;

    void resize(Index n) {
        n_dofs = n;
        K.assign(n * n, 0);
        M.assign(n * n, 0);
        C.assign(n * n, 0);
        F_ext.assign(n, 0);
        F_int.assign(n, 0);
        rhs.assign(n, 0);
        K_triplets.assign(n, std::vector<std::pair<Index, Real>>());
    }

    void clear() {
        for (auto& row : K_triplets) row.clear();
        std::fill(F_ext.begin(), F_ext.end(), 0);
    }

    void addToMatrix(Index i, Index j, Real val) {
        if (i < n_dofs && j < n_dofs) K[i * n_dofs + j] += val;
    }
};

class StructuralSolver {
public:
    StructuralSolverConfig config;
    ParallelManager* parallel = nullptr;
    FEMSystem system;

    StructuralSolver() = default;

    void setParallelManager(ParallelManager* p) { parallel = p; }

    void initialize(Mesh<3>& mesh, FieldManager& fields) {
        Index n_nodes = static_cast<Index>(mesh.nodes.size());
        Index n_dofs = n_nodes * 3;

        fields.createField<VectorField>("displacement", PhysicsDomain::STRUCTURAL, 3);
        fields.createField<VectorField>("velocity_struct", PhysicsDomain::STRUCTURAL, 3);
        fields.createField<VectorField>("acceleration_struct", PhysicsDomain::STRUCTURAL, 3);
        fields.createField<TensorField>("stress", PhysicsDomain::STRUCTURAL);
        fields.createField<TensorField>("strain", PhysicsDomain::STRUCTURAL);

        auto disp = fields.getField<VectorField>("displacement");
        auto vel = fields.getField<VectorField>("velocity_struct");
        auto acc = fields.getField<VectorField>("acceleration_struct");
        auto stress = fields.getField<TensorField>("stress");
        auto strain = fields.getField<TensorField>("strain");

        disp->resize(n_nodes);
        vel->resize(n_nodes);
        acc->resize(n_nodes);
        stress->resize(mesh.elements.size());
        strain->resize(mesh.elements.size());

        system.resize(n_dofs);
    }

    Real solve(Mesh<3>& mesh, FieldManager& fields, Real dt, Real current_time) {
        assembleSystem(mesh, fields, current_time);
        applyBoundaryConditions(mesh, fields);
        return solveNewmark(mesh, fields, dt);
    }

    Real solveNewmark(Mesh<3>& mesh, FieldManager& fields, Real dt) {
        auto disp = fields.getField<VectorField>("displacement");
        auto vel = fields.getField<VectorField>("velocity_struct");
        auto acc = fields.getField<VectorField>("acceleration_struct");

        Real beta = config.newmark_beta;
        Real gamma = config.newmark_gamma;
        Index n_nodes = static_cast<Index>(mesh.nodes.size());

        std::vector<Real> a0(n_nodes * 3), v0(n_nodes * 3), d0(n_nodes * 3);
        for (Index i = 0; i < n_nodes; ++i) {
            for (int d = 0; d < 3; ++d) {
                a0[i*3+d] = (*acc)[i][d];
                v0[i*3+d] = (*vel)[i][d];
                d0[i*3+d] = (*disp)[i][d];
            }
        }

        std::vector<Real> eff_K(system.n_dofs * system.n_dofs);
        for (Index i = 0; i < system.n_dofs; ++i) {
            for (Index j = 0; j < system.n_dofs; ++j) {
                eff_K[i * system.n_dofs + j] = system.K[i * system.n_dofs + j]
                    + gamma / (beta * dt) * system.C[i * system.n_dofs + j]
                    + 1.0 / (beta * dt * dt) * system.M[i * system.n_dofs + j];
            }
        }

        std::vector<Real> eff_F(system.n_dofs);
        for (Index i = 0; i < system.n_dofs; ++i) {
            eff_F[i] = system.rhs[i]
                + system.M[i * system.n_dofs + i] * (1.0 / (beta * dt * dt) * d0[i]
                    + 1.0 / (beta * dt) * v0[i] + (0.5 / beta - 1.0) * a0[i])
                + system.C[i * system.n_dofs + i] * (gamma / (beta * dt) * d0[i]
                    + (gamma / beta - 1.0) * v0[i]
                    + (gamma / (2.0 * beta) - 1.0) * dt * a0[i]);
        }

        std::vector<Real> d_new = solveConjugateGradient(eff_K, eff_F);

        for (Index i = 0; i < n_nodes; ++i) {
            for (int d = 0; d < 3; ++d) {
                (*disp)[i][d] = d_new[i*3+d];
            }
        }

        for (Index i = 0; i < n_nodes; ++i) {
            for (int d = 0; d < 3; ++d) {
                Index idx = i * 3 + d;
                (*acc)[i][d] = 1.0 / (beta * dt * dt) * (d_new[idx] - d0[idx])
                    - 1.0 / (beta * dt) * v0[idx] - (0.5 / beta - 1.0) * a0[idx];

                (*vel)[i][d] = v0[idx] + dt * ((1.0 - gamma) * a0[idx]
                    + gamma * (*acc)[i][d]);
            }
        }

        computeStressAndStrain(mesh, fields);

        Real residual = 0;
        for (Index i = 0; i < system.n_dofs; ++i) {
            Real r = 0;
            for (Index j = 0; j < system.n_dofs; ++j) {
                r += eff_K[i * system.n_dofs + j] * d_new[j];
            }
            r = std::abs(r - eff_F[i]);
            residual = std::max(residual, r);
        }
        return residual;
    }

    void assembleSystem(Mesh<3>& mesh, FieldManager& fields, Real current_time) {
        system.clear();

        auto disp = fields.getField<VectorField>("displacement");
        auto temp = fields.getField<ScalarField>("temperature");

        for (Index eid = 0; eid < static_cast<Index>(mesh.elements.size()); ++eid) {
            const Element& elem = mesh.elements[eid];
            if (!elem.is_active) continue;
            if (elem.domain != PhysicsDomain::STRUCTURAL && elem.domain != PhysicsDomain::COUPLING_INTERFACE) continue;

            int nn = static_cast<int>(elem.node_ids.size());
            if (nn != 8 && nn != 4) continue;

            std::vector<Vec3> coords(nn);
            for (int i = 0; i < nn; ++i) {
                coords[i] = mesh.nodes[elem.node_ids[i]].coords;
            }

            Real E = config.E, nu = config.nu;
            Real lambda = E * nu / ((1 + nu) * (1 - 2 * nu));
            Real mu = E / (2 * (1 + nu));

            Real rho = config.rho;
            Real vol = elem.volume;

            int n_dofs_elem = nn * 3;

            std::vector<Real> Ke(n_dofs_elem * n_dofs_elem, 0);
            std::vector<Real> Me(n_dofs_elem * n_dofs_elem, 0);

            int n_gauss = (elem.type == ElementType::HEXAHEDRON) ? 8 : 4;
            for (int g = 0; g < n_gauss; ++g) {
                std::vector<Real> N(nn);
                std::vector<Vec3> dNdx(nn);
                computeShapeFunctions(elem.type, g, coords, N, dNdx);

                Real detJ = computeJacobianDeterminant(coords, dNdx);
                if (detJ < EPS) continue;
                Real w = detJ * (elem.type == ElementType::HEXAHEDRON ? 1.0 : 1.0 / 6.0);

                for (int i = 0; i < nn; ++i) {
                    for (int j = 0; j < nn; ++j) {
                        SmallMatrix<6> Bij, Bj;
                        computeBMatrix(dNdx, i, Bij);
                        computeBMatrix(dNdx, j, Bj);

                        SmallMatrix<6> D = computeConstitutiveMatrix(lambda, mu);
                        Real kij = 0;
                        for (int a = 0; a < 6; ++a) {
                            for (int b = 0; b < 6; ++b) {
                                kij += Bij.data[0][a] * D[a][b] * Bj.data[0][b];
                            }
                        }

                        for (int di = 0; di < 3; ++di) {
                            for (int dj = 0; dj < 3; ++dj) {
                                if (di == dj) Ke[(i*3+di)*n_dofs_elem + (j*3+dj)] += w * kij;
                            }
                        }

                        for (int di = 0; di < 3; ++di) {
                            Me[(i*3+di)*n_dofs_elem + (j*3+dj)] += w * rho * N[i] * N[j] * (di == dj ? 1 : 0);
                        }
                    }
                }
            }

            for (int i = 0; i < nn; ++i) {
                Index ni = elem.node_ids[i];
                for (int di = 0; di < 3; ++di) {
                    Index gi = ni * 3 + di;
                    if (gi >= system.n_dofs) continue;

                    for (int j = 0; j < nn; ++j) {
                        Index nj = elem.node_ids[j];
                        for (int dj = 0; dj < 3; ++dj) {
                            Index gj = nj * 3 + dj;
                            if (gj >= system.n_dofs) continue;
                            system.K[gi * system.n_dofs + gj] += Ke[(i*3+di)*n_dofs_elem + (j*3+dj)];
                            system.M[gi * system.n_dofs + gj] += Me[(i*3+di)*n_dofs_elem + (j*3+dj)];
                        }
                    }

                    system.C[gi * system.n_dofs + gi] = config.damping_alpha * system.M[gi * system.n_dofs + gi]
                        + config.damping_beta * system.K[gi * system.n_dofs + gi];

                    if (di == 1) {
                        system.F_ext[gi] += rho * vol / nn * (-config.gravity);
                    }
                }
            }

            if (config.enable_thermal_strain && temp) {
                Real delta_T = 0;
                for (int i = 0; i < nn; ++i) {
                    Index ni = elem.node_ids[i];
                    if (ni < temp->size) delta_T += (*temp)[ni];
                }
                delta_T /= nn;
                delta_T -= 298.0;

                Real factor = config.alpha * (3 * lambda + 2 * mu) * delta_T * vol / nn;
                for (int i = 0; i < nn; ++i) {
                    for (int d = 0; d < 3; ++d) {
                        Index gi = elem.node_ids[i] * 3 + d;
                        if (gi < system.n_dofs) {
                            system.F_ext[gi] -= factor;
                        }
                    }
                }
            }
        }
    }

    SmallMatrix<6> computeConstitutiveMatrix(Real lambda, Real mu) {
        SmallMatrix<6> D;
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                D[i][j] = lambda;
            }
            D[i][i] += 2 * mu;
        }
        D[3][3] = mu;
        D[4][4] = mu;
        D[5][5] = mu;
        return D;
    }

    void computeBMatrix(const std::vector<Vec3>& dNdx, int node, SmallMatrix<6>& B) {
        B.data[0][0] = dNdx[node][0];
        B.data[1][1] = dNdx[node][1];
        B.data[2][2] = dNdx[node][2];
        B.data[3][0] = dNdx[node][1];
        B.data[3][1] = dNdx[node][0];
        B.data[4][1] = dNdx[node][2];
        B.data[4][2] = dNdx[node][1];
        B.data[5][0] = dNdx[node][2];
        B.data[5][2] = dNdx[node][0];
    }

    void computeShapeFunctions(ElementType type, int gauss, const std::vector<Vec3>& coords,
                                std::vector<Real>& N, std::vector<Vec3>& dNdx) {
        int nn = static_cast<int>(N.size());

        std::vector<Vec3> xi_points;
        if (type == ElementType::HEXAHEDRON) {
            Real s = 1.0 / std::sqrt(3.0);
            xi_points = {
                Vec3{-s, -s, -s}, Vec3{ s, -s, -s},
                Vec3{ s,  s, -s}, Vec3{-s,  s, -s},
                Vec3{-s, -s,  s}, Vec3{ s, -s,  s},
                Vec3{ s,  s,  s}, Vec3{-s,  s,  s}
            };
        } else if (type == ElementType::TETRAHEDRON) {
            xi_points = {
                Vec3{0.138, 0.138, 0.138}, Vec3{0.585, 0.138, 0.138},
                Vec3{0.138, 0.585, 0.138}, Vec3{0.138, 0.138, 0.585}
            };
        }
        if (gauss >= static_cast<int>(xi_points.size())) return;
        Vec3 xi = xi_points[gauss];

        if (type == ElementType::HEXAHEDRON) {
            for (int i = 0; i < 8; ++i) {
                Real xi_i = (i & 1) ? 1 : -1;
                Real eta_i = (i & 2) ? 1 : -1;
                Real zeta_i = (i & 4) ? 1 : -1;
                N[i] = 0.125 * (1 + xi_i * xi[0]) * (1 + eta_i * xi[1]) * (1 + zeta_i * xi[2]);

                dNdx[i][0] = 0.125 * xi_i * (1 + eta_i * xi[1]) * (1 + zeta_i * xi[2]);
                dNdx[i][1] = 0.125 * eta_i * (1 + xi_i * xi[0]) * (1 + zeta_i * xi[2]);
                dNdx[i][2] = 0.125 * zeta_i * (1 + xi_i * xi[0]) * (1 + eta_i * xi[1]);
            }
        }

        std::array<std::array<Real, 3>, 3> J = {};
        for (int i = 0; i < nn; ++i) {
            for (int a = 0; a < 3; ++a) {
                for (int b = 0; b < 3; ++b) {
                    J[a][b] += dNdx[i][a] * coords[i][b];
                }
            }
        }

        Real detJ = J[0][0] * (J[1][1]*J[2][2] - J[1][2]*J[2][1])
                  - J[0][1] * (J[1][0]*J[2][2] - J[1][2]*J[2][0])
                  + J[0][2] * (J[1][0]*J[2][1] - J[1][1]*J[2][0]);

        if (std::abs(detJ) < EPS) return;

        std::array<std::array<Real, 3>, 3> invJ = {};
        invJ[0][0] = (J[1][1]*J[2][2] - J[1][2]*J[2][1]) / detJ;
        invJ[0][1] = (J[0][2]*J[2][1] - J[0][1]*J[2][2]) / detJ;
        invJ[0][2] = (J[0][1]*J[1][2] - J[0][2]*J[1][1]) / detJ;
        invJ[1][0] = (J[1][2]*J[2][0] - J[1][0]*J[2][2]) / detJ;
        invJ[1][1] = (J[0][0]*J[2][2] - J[0][2]*J[2][0]) / detJ;
        invJ[1][2] = (J[0][2]*J[1][0] - J[0][0]*J[1][2]) / detJ;
        invJ[2][0] = (J[1][0]*J[2][1] - J[1][1]*J[2][0]) / detJ;
        invJ[2][1] = (J[0][1]*J[2][0] - J[0][0]*J[2][1]) / detJ;
        invJ[2][2] = (J[0][0]*J[1][1] - J[0][1]*J[1][0]) / detJ;

        std::vector<Vec3> dNdxi(nn);
        for (int i = 0; i < nn; ++i) {
            dNdxi[i] = dNdx[i];
        }
        for (int i = 0; i < nn; ++i) {
            for (int a = 0; a < 3; ++a) {
                dNdx[i][a] = 0;
                for (int b = 0; b < 3; ++b) {
                    dNdx[i][a] += invJ[a][b] * dNdxi[i][b];
                }
            }
        }
    }

    Real computeJacobianDeterminant(const std::vector<Vec3>& coords, const std::vector<Vec3>& dNdx) {
        std::array<std::array<Real, 3>, 3> J = {};
        int nn = static_cast<int>(coords.size());
        for (int i = 0; i < nn; ++i) {
            for (int a = 0; a < 3; ++a) {
                for (int b = 0; b < 3; ++b) {
                    J[a][b] += dNdx[i][a] * coords[i][b];
                }
            }
        }
        return J[0][0] * (J[1][1]*J[2][2] - J[1][2]*J[2][1])
             - J[0][1] * (J[1][0]*J[2][2] - J[1][2]*J[2][0])
             + J[0][2] * (J[1][0]*J[2][1] - J[1][1]*J[2][0]);
    }

    void applyBoundaryConditions(Mesh<3>& mesh, FieldManager& fields) {
        for (Index i = 0; i < static_cast<Index>(mesh.nodes.size()); ++i) {
            const auto& node = mesh.nodes[i];
            if (node.owner_rank >= 0 && node.owner_rank != (parallel ? parallel->mpi.rank : 0)) continue;

            bool on_boundary = false;
            for (int d = 0; d < 3; ++d) {
                if (std::abs(node.coords[d]) < EPS || std::abs(node.coords[d] - 1.0) < EPS) {
                    on_boundary = true;
                    break;
                }
            }
            if (!on_boundary) continue;

            for (int d = 0; d < 3; ++d) {
                Index gid = i * 3 + d;
                if (gid >= system.n_dofs) continue;
                system.K[gid * system.n_dofs + gid] = 1e30;
                system.rhs[gid] = 0;
            }
        }
    }

    void computeStressAndStrain(Mesh<3>& mesh, FieldManager& fields) {
        auto disp = fields.getField<VectorField>("displacement");
        auto stress = fields.getField<TensorField>("stress");
        auto strain = fields.getField<TensorField>("strain");
        if (!disp || !stress || !strain) return;

        Real E = config.E, nu = config.nu;
        Real lambda = E * nu / ((1 + nu) * (1 - 2 * nu));
        Real mu = E / (2 * (1 + nu));

        for (Index eid = 0; eid < static_cast<Index>(mesh.elements.size()); ++eid) {
            const Element& elem = mesh.elements[eid];
            if (!elem.is_active) continue;
            if (elem.domain != PhysicsDomain::STRUCTURAL && elem.domain != PhysicsDomain::COUPLING_INTERFACE) continue;

            int nn = static_cast<int>(elem.node_ids.size());
            std::vector<Vec3> coords(nn);
            for (int i = 0; i < nn; ++i) coords[i] = mesh.nodes[elem.node_ids[i]].coords;

            SmallMatrix<3> avg_strain, avg_stress;
            int count = 0;

            int n_gauss = (elem.type == ElementType::HEXAHEDRON) ? 8 : 4;
            for (int g = 0; g < n_gauss; ++g) {
                std::vector<Real> N(nn);
                std::vector<Vec3> dNdx(nn);
                computeShapeFunctions(elem.type, g, coords, N, dNdx);

                SmallMatrix<3> eps;
                for (int i = 0; i < nn; ++i) {
                    Index ni = elem.node_ids[i];
                    if (ni >= disp->size) continue;
                    for (int a = 0; a < 3; ++a) {
                        for (int b = 0; b < 3; ++b) {
                            eps[a][b] += 0.5 * (dNdx[i][a] * (*disp)[ni][b]
                                              + dNdx[i][b] * (*disp)[ni][a]);
                        }
                    }
                }

                SmallMatrix<3> sigma;
                Real trace = 0;
                for (int a = 0; a < 3; ++a) trace += eps[a][a];
                for (int a = 0; a < 3; ++a) {
                    for (int b = 0; b < 3; ++b) {
                        sigma[a][b] = lambda * trace * (a == b ? 1 : 0) + 2 * mu * eps[a][b];
                    }
                }
                for (int a = 0; a < 3; ++a) {
                    for (int b = 0; b < 3; ++b) {
                        avg_strain[a][b] += eps[a][b];
                        avg_stress[a][b] += sigma[a][b];
                    }
                }
                ++count;
            }

            if (count > 0 && eid < stress->size && eid < strain->size) {
                for (int a = 0; a < 3; ++a) {
                    for (int b = 0; b < 3; ++b) {
                        (*strain)[eid][a][b] = avg_strain[a][b] / count;
                        (*stress)[eid][a][b] = avg_stress[a][b] / count;
                    }
                }
            }
        }
    }

    std::vector<Real> solveConjugateGradient(const std::vector<Real>& A, const std::vector<Real>& b) {
        Index n = system.n_dofs;
        std::vector<Real> x(n, 0), r = b, p = b;
        Real rsold = 0;
        for (Index i = 0; i < n; ++i) rsold += r[i] * r[i];

        for (int iter = 0; iter < 1000 && std::sqrt(rsold) > config.linear_solver_tolerance; ++iter) {
            std::vector<Real> Ap(n, 0);
            for (Index i = 0; i < n; ++i) {
                for (Index j = 0; j < n; ++j) {
                    Ap[i] += A[i * n + j] * p[j];
                }
            }
            Real pAp = 0;
            for (Index i = 0; i < n; ++i) pAp += p[i] * Ap[i];
            if (std::abs(pAp) < EPS) break;

            Real alpha = rsold / pAp;
            Real rsnew = 0;
            for (Index i = 0; i < n; ++i) {
                x[i] += alpha * p[i];
                r[i] -= alpha * Ap[i];
                rsnew += r[i] * r[i];
            }
            Real beta = rsnew / (rsold + EPS);
            for (Index i = 0; i < n; ++i) p[i] = r[i] + beta * p[i];
            rsold = rsnew;
        }
        return x;
    }
};

} // namespace mpc
