#pragma once

#include "types.h"
#include "mesh.h"
#include "fields.h"
#include "parallel_manager.h"
#include <complex>

namespace mpc {

struct ThermalSolverConfig {
    int spectral_order = 8;
    Real thermal_diffusivity = 1e-5;
    Real density = 1000.0;
    Real specific_heat = 4186.0;
    Real thermal_conductivity = 0.6;
    Real time_step = 1e-2;
    Real solver_tolerance = 1e-9;
    int max_iterations = 100;
    int fft_size = 64;
    bool use_pseudospectral = true;
};

using Complex = std::complex<Real>;

class SpectralBasis {
public:
    int order;
    std::vector<Real> nodes;
    std::vector<Real> weights;
    std::vector<std::vector<Real>> basis_values;
    std::vector<std::vector<Real>> derivative_values;

    SpectralBasis() = default;
    SpectralBasis(int n, int type = 0) : order(n) {
        computeChebyshevNodes(n);
        computeBasisFunctions();
    }

    void computeChebyshevNodes(int n) {
        nodes.resize(n + 1);
        weights.resize(n + 1);
        for (int i = 0; i <= n; ++i) {
            nodes[i] = std::cos(M_PI * i / n);
        }
        for (int j = 0; j <= n; ++j) {
            weights[j] = M_PI / n;
            if (j == 0 || j == n) weights[j] *= 0.5;
        }
    }

    Real chebyshevPolynomial(int k, Real x) const {
        if (k == 0) return 1.0;
        if (k == 1) return x;
        Real T_prev2 = 1.0, T_prev1 = x, T_curr = 0;
        for (int i = 2; i <= k; ++i) {
            T_curr = 2 * x * T_prev1 - T_prev2;
            T_prev2 = T_prev1;
            T_prev1 = T_curr;
        }
        return T_prev1;
    }

    Real chebyshevDerivative(int k, Real x) const {
        if (k == 0) return 0;
        if (k == 1) return 1.0;
        Real T_prev2 = 1.0, T_prev1 = x;
        Real dT_prev2 = 0.0, dT_prev1 = 1.0, dT_curr = 0;
        for (int i = 2; i <= k; ++i) {
            Real T_curr = 2 * x * T_prev1 - T_prev2;
            dT_curr = 2 * T_prev1 + 2 * x * dT_prev1 - dT_prev2;
            T_prev2 = T_prev1; T_prev1 = T_curr;
            dT_prev2 = dT_prev1; dT_prev1 = dT_curr;
        }
        return dT_curr;
    }

    void computeBasisFunctions() {
        int n = order;
        basis_values.assign(n + 1, std::vector<Real>(n + 1));
        derivative_values.assign(n + 1, std::vector<Real>(n + 1));
        for (int k = 0; k <= n; ++k) {
            for (int i = 0; i <= n; ++i) {
                basis_values[k][i] = chebyshevPolynomial(k, nodes[i]);
                derivative_values[k][i] = chebyshevDerivative(k, nodes[i]);
            }
        }
    }

    Real interpolate(const std::vector<Real>& coeffs, Real x) const {
        Real sum = 0;
        for (int k = 0; k <= order; ++k) {
            sum += coeffs[k] * chebyshevPolynomial(k, x);
        }
        return sum;
    }

    void getGaussLobattoNodes(std::vector<Real>& x, std::vector<Real>& w) {
        x = nodes;
        w = weights;
    }
};

class FFT1D {
public:
    int size;

    FFT1D(int n) : size(n) {}

    void forward(const std::vector<Real>& in, std::vector<Complex>& out) {
        int n = size;
        out.assign(n, Complex(0, 0));
        for (int k = 0; k < n; ++k) {
            for (int j = 0; j < n; ++j) {
                Real angle = -2.0 * M_PI * j * k / n;
                out[k] += in[j] * Complex(std::cos(angle), std::sin(angle));
            }
        }
    }

    void inverse(const std::vector<Complex>& in, std::vector<Real>& out) {
        int n = size;
        out.assign(n, 0);
        for (int j = 0; j < n; ++j) {
            Complex sum(0, 0);
            for (int k = 0; k < n; ++k) {
                Real angle = 2.0 * M_PI * j * k / n;
                sum += in[k] * Complex(std::cos(angle), std::sin(angle));
            }
            out[j] = sum.real() / n;
        }
    }
};

class ThermalSolver {
public:
    ThermalSolverConfig config;
    ParallelManager* parallel = nullptr;
    SpectralBasis basis_x, basis_y, basis_z;
    std::vector<std::vector<std::vector<Real>>> spectral_coeffs;
    std::vector<std::vector<std::vector<Real>>> temp_transformed;
    bool spectral_initialized = false;

    ThermalSolver() = default;

    void setParallelManager(ParallelManager* p) { parallel = p; }

    void initialize(Mesh<3>& mesh, FieldManager& fields) {
        Index nelem = static_cast<Index>(mesh.elements.size());
        Index n_nodes = static_cast<Index>(mesh.nodes.size());

        fields.createField<ScalarField>("temperature", PhysicsDomain::THERMAL);
        fields.createField<ScalarField>("heat_source", PhysicsDomain::THERMAL);
        fields.createField<VectorField>("heat_flux", PhysicsDomain::THERMAL, 3);
        fields.createField<ScalarField>("thermal_conductivity_field", PhysicsDomain::THERMAL);

        auto T = fields.getField<ScalarField>("temperature");
        auto Q = fields.getField<ScalarField>("heat_source");
        auto flux = fields.getField<VectorField>("heat_flux");
        auto k = fields.getField<ScalarField>("thermal_conductivity_field");

        T->resize(nelem);
        Q->resize(nelem);
        flux->resize(nelem);
        k->resize(nelem);

        for (Index i = 0; i < nelem; ++i) {
            if (mesh.elements[i].domain == PhysicsDomain::STRUCTURAL) {
                (*k)[i] = 50.0;
                (*T)[i] = 298.0;
            } else {
                (*k)[i] = config.thermal_conductivity;
                (*T)[i] = 298.0;
            }
        }

        int N = config.spectral_order;
        basis_x = SpectralBasis(N);
        basis_y = SpectralBasis(N);
        basis_z = SpectralBasis(N);
        spectral_coeffs.assign(N + 1, std::vector<std::vector<Real>>(N + 1, std::vector<Real>(N + 1, 0)));
        temp_transformed.assign(N + 1, std::vector<std::vector<Real>>(N + 1, std::vector<Real>(N + 1, 0)));
        spectral_initialized = true;
    }

    Real solve(Mesh<3>& mesh, FieldManager& fields, Real dt) {
        config.time_step = dt;
        auto T = fields.getField<ScalarField>("temperature");
        auto Q = fields.getField<ScalarField>("heat_source");
        auto k_field = fields.getField<ScalarField>("thermal_conductivity_field");
        auto heat_flux = fields.getField<VectorField>("heat_flux");

        if (!spectral_initialized || mesh.elements.size() <= 8) {
            return solveFiniteDifference(mesh, fields, dt);
        }

        Real residual = 0;
        try {
            residual = solveSpectralGalerkin(mesh, fields, dt);
        } catch (...) {
            residual = solveFiniteDifference(mesh, fields, dt);
        }

        computeHeatFlux(mesh, fields);
        return residual;
    }

    Real solveSpectralGalerkin(Mesh<3>& mesh, FieldManager& fields, Real dt) {
        auto T = fields.getField<ScalarField>("temperature");
        auto Q = fields.getField<ScalarField>("heat_source");
        auto k_field = fields.getField<ScalarField>("thermal_conductivity_field");

        int N = config.spectral_order;
        Real alpha = config.thermal_diffusivity;

        std::vector<Index> thermal_elems;
        Vec3 min_corner(INF), max_corner(-INF);
        for (Index eid = 0; eid < static_cast<Index>(mesh.elements.size()); ++eid) {
            const auto& elem = mesh.elements[eid];
            if (!elem.is_active) continue;
            if (elem.domain == PhysicsDomain::THERMAL || elem.domain == PhysicsDomain::COUPLING_INTERFACE
                || elem.domain == PhysicsDomain::FLUID) {
                thermal_elems.push_back(eid);
                for (int d = 0; d < 3; ++d) {
                    min_corner[d] = std::min(min_corner[d], elem.centroid[d]);
                    max_corner[d] = std::max(max_corner[d], elem.centroid[d]);
                }
            }
        }

        if (thermal_elems.empty()) return 0;

        Vec3 L, center;
        for (int d = 0; d < 3; ++d) {
            L[d] = std::max(max_corner[d] - min_corner[d], 0.01);
            center[d] = 0.5 * (min_corner[d] + max_corner[d]);
        }

        int Np1 = N + 1;
        auto& cx = basis_x.nodes, &cy = basis_y.nodes, &cz = basis_z.nodes;
        auto& wx = basis_x.weights, &wy = basis_y.weights, &wz = basis_z.weights;

        std::vector<std::vector<std::vector<Real>>> physical_temp(Np1,
            std::vector<std::vector<Real>>(Np1, std::vector<Real>(Np1, 0)));
        std::vector<std::vector<std::vector<Real>>> physical_source(Np1,
            std::vector<std::vector<Real>>(Np1, std::vector<Real>(Np1, 0)));
        std::vector<std::vector<std::vector<Real>>> physical_k(Np1,
            std::vector<std::vector<Real>>(Np1, std::vector<Real>(Np1, alpha)));

        for (int i = 0; i <= N; ++i) {
            for (int j = 0; j <= N; ++j) {
                for (int k = 0; k <= N; ++k) {
                    Vec3 phys_point;
                    for (int d = 0; d < 3; ++d) {
                        Real xi = (d == 0) ? cx[i] : (d == 1) ? cy[j] : cz[k];
                        phys_point[d] = center[d] + 0.5 * L[d] * xi;
                    }

                    Index nearest = INVALID_ID;
                    Real min_dist = INF;
                    for (auto eid : thermal_elems) {
                        Real dist = (mesh.elements[eid].centroid - phys_point).normSquared();
                        if (dist < min_dist) {
                            min_dist = dist;
                            nearest = eid;
                        }
                    }

                    if (nearest != INVALID_ID && nearest < T->size) {
                        physical_temp[i][j][k] = (*T)[nearest];
                        physical_source[i][j][k] = (nearest < Q->size) ? (*Q)[nearest] : 0;
                        physical_k[i][j][k] = (nearest < k_field->size) ?
                            (*k_field)[nearest] / (config.density * config.specific_heat) : alpha;
                    }
                }
            }
        }

        std::vector<std::vector<std::vector<Real>>> coeffs_old(Np1,
            std::vector<std::vector<Real>>(Np1, std::vector<Real>(Np1, 0)));

        for (int k1 = 0; k1 <= N; ++k1) {
            for (int k2 = 0; k2 <= N; ++k2) {
                for (int k3 = 0; k3 <= N; ++k3) {
                    Real sum = 0, norm = 0;
                    for (int i = 0; i <= N; ++i) {
                        for (int j = 0; j <= N; ++j) {
                            for (int k = 0; k <= N; ++k) {
                                Real w = wx[i] * wy[j] * wz[k];
                                Real Tv = basis_x.basis_values[k1][i] *
                                          basis_y.basis_values[k2][j] *
                                          basis_z.basis_values[k3][k];
                                sum += w * physical_temp[i][j][k] * Tv;
                                norm += w * Tv * Tv;
                            }
                        }
                    }
                    coeffs_old[k1][k2][k3] = (norm > EPS) ? sum / norm : 0;
                }
            }
        }

        std::vector<std::vector<std::vector<Real>>> coeffs_new = coeffs_old;

        for (int k1 = 0; k1 <= N; ++k1) {
            for (int k2 = 0; k2 <= N; ++k2) {
                for (int k3 = 0; k3 <= N; ++k3) {
                    if (k1 == 0 && k2 == 0 && k3 == 0) continue;

                    Real eigv = (4.0 / (L[0] * L[0])) * k1 * k1 * k1 * (k1 + 1) * (k1 + 1)
                              + (4.0 / (L[1] * L[1])) * k2 * k2 * k2 * (k2 + 1) * (k2 + 1)
                              + (4.0 / (L[2] * L[2])) * k3 * k3 * k3 * (k3 + 1) * (k3 + 1);
                    eigv *= alpha;

                    Real source_coeff = 0, norm = 0;
                    for (int i = 0; i <= N; ++i) {
                        for (int j = 0; j <= N; ++j) {
                            for (int k = 0; k <= N; ++k) {
                                Real w = wx[i] * wy[j] * wz[k];
                                Real Tv = basis_x.basis_values[k1][i] *
                                          basis_y.basis_values[k2][j] *
                                          basis_z.basis_values[k3][k];
                                source_coeff += w * physical_source[i][j][k] * Tv;
                                norm += w * Tv * Tv;
                            }
                        }
                    }
                    if (norm > EPS) source_coeff /= norm;

                    Real factor = 1.0 / (config.density * config.specific_heat);
                    coeffs_new[k1][k2][k3] = (coeffs_old[k1][k2][k3]
                        + dt * factor * source_coeff) / (1.0 + dt * eigv);
                }
            }
        }

        Real max_residual = 0;
        for (auto eid : thermal_elems) {
            if (eid >= T->size) continue;
            const auto& elem = mesh.elements[eid];

            Vec3 xi_pt;
            for (int d = 0; d < 3; ++d) {
                xi_pt[d] = 2.0 * (elem.centroid[d] - center[d]) / L[d];
                xi_pt[d] = std::max(-1.0, std::min(1.0, xi_pt[d]));
            }

            Real T_new = 0;
            for (int k1 = 0; k1 <= N; ++k1) {
                Real Tx = basis_x.chebyshevPolynomial(k1, xi_pt[0]);
                for (int k2 = 0; k2 <= N; ++k2) {
                    Real Ty = basis_y.chebyshevPolynomial(k2, xi_pt[1]);
                    for (int k3 = 0; k3 <= N; ++k3) {
                        Real Tz = basis_z.chebyshevPolynomial(k3, xi_pt[2]);
                        T_new += coeffs_new[k1][k2][k3] * Tx * Ty * Tz;
                    }
                }
            }

            max_residual = std::max(max_residual, std::abs(T_new - (*T)[eid]));
            (*T)[eid] = T_new;
        }

        spectral_coeffs = coeffs_new;
        return max_residual;
    }

    Real solveFiniteDifference(Mesh<3>& mesh, FieldManager& fields, Real dt) {
        auto T = fields.getField<ScalarField>("temperature");
        auto Q = fields.getField<ScalarField>("heat_source");
        auto k_field = fields.getField<ScalarField>("thermal_conductivity_field");
        if (!T) return 0;

        Index nelem = static_cast<Index>(mesh.elements.size());
        std::vector<Real> T_new(nelem);
        Real max_residual = 0;

        auto active = mesh.getActiveElements();
        for (auto eid : active) {
            const Element& elem = mesh.elements[eid];
            if (elem.domain != PhysicsDomain::THERMAL && elem.domain != PhysicsDomain::FLUID
                && elem.domain != PhysicsDomain::COUPLING_INTERFACE) {
                T_new[eid] = (*T)[eid];
                continue;
            }

            Real rho_cp = config.density * config.specific_heat;
            Real k_val = (eid < k_field->size) ? (*k_field)[eid] : config.thermal_conductivity;
            Real alpha = k_val / rho_cp;

            Real laplacian = 0;
            Real sum_w = 0;
            for (size_t ni = 0; ni < elem.neighbor_ids.size(); ++ni) {
                Index nid = elem.neighbor_ids[ni];
                if (nid == INVALID_ID || nid >= T->size) continue;
                Index fid = (ni < elem.face_ids.size()) ? elem.face_ids[ni] : INVALID_ID;

                Real area = 1.0;
                if (fid != INVALID_ID) area = mesh.faces[fid].area;

                Vec3 dx = mesh.elements[nid].centroid - elem.centroid;
                Real dist = dx.norm() + EPS;
                Real k_n = (nid < k_field->size) ? (*k_field)[nid] : config.thermal_conductivity;
                Real k_eff = 2 * k_val * k_n / (k_val + k_n + EPS);

                Real w = k_eff * area / dist;
                laplacian += w * ((*T)[nid] - (*T)[eid]);
                sum_w += w;
            }

            Real vol = std::max(elem.volume, EPS);
            Real source = (eid < Q->size) ? (*Q)[eid] : 0;
            Real dTdt = alpha * laplacian / vol + source / rho_cp;

            T_new[eid] = (*T)[eid] + dt * dTdt;
            max_residual = std::max(max_residual, std::abs(dTdt) * dt);
        }

        for (auto eid : active) {
            if (eid < T->size) {
                max_residual = std::max(max_residual, std::abs(T_new[eid] - (*T)[eid]));
                (*T)[eid] = T_new[eid];
            }
        }

        if (parallel) {
            max_residual = parallel->mpi.maxReduce(max_residual);
        }

        return max_residual;
    }

    void computeHeatFlux(Mesh<3>& mesh, FieldManager& fields) {
        auto T = fields.getField<ScalarField>("temperature");
        auto k_field = fields.getField<ScalarField>("thermal_conductivity_field");
        auto heat_flux = fields.getField<VectorField>("heat_flux");
        if (!T || !heat_flux) return;

        auto active = mesh.getActiveElements();
        for (auto eid : active) {
            const Element& elem = mesh.elements[eid];
            Vec3 grad_T(0.0);
            for (size_t ni = 0; ni < elem.neighbor_ids.size(); ++ni) {
                Index nid = elem.neighbor_ids[ni];
                if (nid == INVALID_ID || nid >= T->size) continue;
                Vec3 dx = mesh.elements[nid].centroid - elem.centroid;
                Real dist = dx.normSquared() + EPS;
                Real dT = (*T)[nid] - (*T)[eid];
                for (int d = 0; d < 3; ++d) {
                    grad_T[d] += dT * dx[d] / dist;
                }
            }
            Real k_val = (eid < k_field->size) ? (*k_field)[eid] : config.thermal_conductivity;
            if (eid < heat_flux->size) {
                (*heat_flux)[eid] = grad_T * (-k_val);
            }
        }
    }
};

} // namespace mpc
