#pragma once

#include "types.h"
#include "mesh.h"
#include "fields.h"
#include "parallel_manager.h"

namespace mpc {

struct FluidSolverConfig {
    int max_iterations = 50;
    int pressure_correction_iters = 3;
    Real velocity_tolerance = 1e-6;
    Real pressure_tolerance = 1e-7;
    Real underrelaxation_u = 0.7;
    Real underrelaxation_p = 0.3;
    Real alpha_uv = 0.5;
    Real time_step = 1e-3;
    Real density = 1000.0;
    Real viscosity = 1e-3;
    Real gravity = 9.81;
    int turbulence_model = 0;
};

struct SIMPLECoefficients {
    std::vector<Real> aP;
    std::vector<std::vector<Real>> aN;
    std::vector<Real> source;
    std::vector<Real> d_coeff;
};

class FluidSolver {
public:
    FluidSolverConfig config;
    ParallelManager* parallel = nullptr;
    SIMPLECoefficients u_coeffs, v_coeffs, w_coeffs, p_coeffs;

    FluidSolver() = default;

    void setParallelManager(ParallelManager* p) { parallel = p; }

    void initialize(Mesh<3>& mesh, FieldManager& fields) {
        Index nelem = static_cast<Index>(mesh.elements.size());
        fields.createField<ScalarField>("pressure", PhysicsDomain::FLUID);
        fields.createField<ScalarField>("pressure_correction", PhysicsDomain::FLUID);
        fields.createField<VectorField>("velocity", PhysicsDomain::FLUID, 3);
        fields.createField<ScalarField>("mass_flux", PhysicsDomain::FLUID);
        fields.createField<ScalarField>("viscosity_eff", PhysicsDomain::FLUID);

        auto p = fields.getField<ScalarField>("pressure");
        auto u = fields.getField<VectorField>("velocity");
        auto mu = fields.getField<ScalarField>("viscosity_eff");
        p->resize(nelem);
        u->resize(nelem);
        mu->resize(nelem);
        for (Index i = 0; i < nelem; ++i) (*mu)[i] = config.viscosity;

        u_coeffs.aP.assign(nelem, 0);
        u_coeffs.aN.assign(nelem, std::vector<Real>(6, 0));
        u_coeffs.source.assign(nelem, 0);
        u_coeffs.d_coeff.assign(nelem, 0);
        v_coeffs = u_coeffs;
        w_coeffs = u_coeffs;
        p_coeffs = u_coeffs;
    }

    Real solve(Mesh<3>& mesh, FieldManager& fields, Real dt) {
        config.time_step = dt;

        auto pressure = fields.getField<ScalarField>("pressure");
        auto velocity = fields.getField<VectorField>("velocity");
        auto p_corr = fields.getField<ScalarField>("pressure_correction");

        Real total_residual = 0;

        for (int iter = 0; iter < config.max_iterations; ++iter) {
            Real res_u = solveMomentumEquation(mesh, fields, 0);
            Real res_v = solveMomentumEquation(mesh, fields, 1);
            Real res_w = solveMomentumEquation(mesh, fields, 2);

            if (parallel) {
                parallel->exchangeVectorField(*velocity, velocity->size, 3);
            }

            computeMassFluxes(mesh, fields);
            Real res_p = solvePressureCorrection(mesh, fields);

            correctVelocityAndPressure(mesh, fields);

            if (parallel) {
                parallel->exchangeScalarField(*pressure, pressure->size);
            }

            total_residual = std::max({res_u, res_v, res_w, res_p});

            if (total_residual < config.velocity_tolerance) {
                break;
            }
        }

        enforceContinuity(mesh, fields);
        return total_residual;
    }

    Real solveMomentumEquation(Mesh<3>& mesh, FieldManager& fields, int component) {
        auto velocity = fields.getField<VectorField>("velocity");
        auto pressure = fields.getField<ScalarField>("pressure");

        SIMPLECoefficients* coeffs;
        if (component == 0) coeffs = &u_coeffs;
        else if (component == 1) coeffs = &v_coeffs;
        else coeffs = &w_coeffs;

        assembleMomentumMatrix(mesh, fields, component, *coeffs);

        return solveLinearSystemGaussSeidel(mesh, *velocity, component, *coeffs);
    }

    void assembleMomentumMatrix(const Mesh<3>& mesh, const FieldManager& fields,
                                int comp, SIMPLECoefficients& coeffs) {
        auto velocity = fields.getField<VectorField>("velocity");
        auto pressure = fields.getField<ScalarField>("pressure");
        auto mu = fields.getField<ScalarField>("viscosity_eff");

        const Real rho = config.density;
        const Real dt = config.time_step;

        auto active = mesh.getActiveElements();

        for (auto eid : active) {
            const Element& elem = mesh.elements[eid];
            if (elem.domain != PhysicsDomain::FLUID && elem.domain != PhysicsDomain::COUPLING_INTERFACE) continue;

            Real vol = elem.volume;
            Real uP = (*velocity)[eid][comp];

            coeffs.aP[eid] = rho * vol / dt;
            coeffs.source[eid] = rho * vol / dt * uP;

            if (comp == 1) {
                coeffs.source[eid] -= rho * config.gravity * vol;
            }

            for (size_t ni = 0; ni < elem.neighbor_ids.size() && ni < 6; ++ni) {
                Index nid = elem.neighbor_ids[ni];
                if (nid == INVALID_ID) continue;
                const Element& neigh = mesh.elements[nid];

                Real dS = 1.0;
                if (ni < elem.face_ids.size() && elem.face_ids[ni] != INVALID_ID) {
                    dS = mesh.faces[elem.face_ids[ni]].area;
                }

                Vec3 dx = neigh.centroid - elem.centroid;
                Real dist = dx.norm() + EPS;

                Real mu_eff = 0.5 * ((*mu)[eid] + (*mu)[nid]);

                Real uN = (*velocity)[nid][comp];
                Real mdot = rho * 0.5 * ((*velocity)[eid].norm() + (*velocity)[nid].norm()) * dS;
                Real convection = std::max(mdot, 0.0) * uP + std::min(mdot, 0.0) * uN;
                Real diffusion = mu_eff * dS * ((*velocity)[nid][comp] - uP) / dist;

                coeffs.aP[eid] += std::max(mdot, 0.0) + mu_eff * dS / dist;
                coeffs.aN[eid][ni] = -std::min(mdot, 0.0) + mu_eff * dS / dist;
                coeffs.source[eid] += convection + diffusion;
            }

            Real dPdx = 0;
            int count = 0;
            for (auto nid : elem.neighbor_ids) {
                if (nid == INVALID_ID || nid >= pressure->size) continue;
                Vec3 dx = mesh.elements[nid].centroid - elem.centroid;
                Real dist = dx.norm() + EPS;
                dPdx += ((*pressure)[nid] - (*pressure)[eid]) / dist * (dx[comp] / dist);
                ++count;
            }
            if (count > 0) coeffs.source[eid] -= dPdx * vol;

            coeffs.aP[eid] *= config.underrelaxation_u;
            coeffs.source[eid] += (1.0 - config.underrelaxation_u) * coeffs.aP[eid] * uP;

            coeffs.d_coeff[eid] = 1.0 / (coeffs.aP[eid] + EPS);
        }
    }

    void computeMassFluxes(Mesh<3>& mesh, FieldManager& fields) {
        auto velocity = fields.getField<VectorField>("velocity");
        auto mass_flux = fields.getField<ScalarField>("mass_flux");
        if (!mass_flux) return;

        const Real rho = config.density;
        for (Index eid = 0; eid < static_cast<Index>(mesh.elements.size()); ++eid) {
            const auto& elem = mesh.elements[eid];
            if (!elem.is_active || (elem.domain != PhysicsDomain::FLUID &&
                                    elem.domain != PhysicsDomain::COUPLING_INTERFACE)) continue;

            Real total_flux = 0;
            for (size_t ni = 0; ni < elem.neighbor_ids.size() && ni < elem.face_ids.size(); ++ni) {
                Index nid = elem.neighbor_ids[ni];
                Index fid = elem.face_ids[ni];
                if (nid == INVALID_ID || fid == INVALID_ID) continue;

                Vec3 v_avg = ((*velocity)[eid] + (*velocity)[nid]) * 0.5;
                const Face& face = mesh.faces[fid];
                Real flux = rho * v_avg.dot(face.normal) * face.area;
                total_flux += flux;
            }
            if (mass_flux->size <= eid) mass_flux->resize(eid + 1);
            (*mass_flux)[eid] = total_flux;
        }
    }

    Real solvePressureCorrection(Mesh<3>& mesh, FieldManager& fields) {
        auto p_corr = fields.getField<ScalarField>("pressure_correction");
        auto mass_flux = fields.getField<ScalarField>("mass_flux");
        auto velocity = fields.getField<VectorField>("velocity");

        assemblePressureMatrix(mesh, fields, p_coeffs);

        for (int i = 0; i < p_corr->size; ++i) (*p_corr)[i] = 0;

        return solveLinearSystemGaussSeidelScalar(mesh, *p_corr, p_coeffs);
    }

    void assemblePressureMatrix(const Mesh<3>& mesh, const FieldManager& fields,
                                SIMPLECoefficients& coeffs) {
        auto mass_flux = fields.getField<ScalarField>("mass_flux");
        auto velocity = fields.getField<VectorField>("velocity");

        const Real rho = config.density;
        auto active = mesh.getActiveElements();

        for (auto eid : active) {
            const Element& elem = mesh.elements[eid];
            if (elem.domain != PhysicsDomain::FLUID && elem.domain != PhysicsDomain::COUPLING_INTERFACE) continue;

            coeffs.aP[eid] = 0;
            coeffs.source[eid] = (eid < mass_flux->size) ? (*mass_flux)[eid] : 0;

            for (size_t ni = 0; ni < elem.neighbor_ids.size() && ni < 6; ++ni) {
                Index nid = elem.neighbor_ids[ni];
                if (nid == INVALID_ID) continue;
                Index fid = (ni < elem.face_ids.size()) ? elem.face_ids[ni] : INVALID_ID;
                const Element& neigh = mesh.elements[nid];

                Real area = 1.0;
                if (fid != INVALID_ID) area = mesh.faces[fid].area;

                Vec3 dx = neigh.centroid - elem.centroid;
                Real dist = dx.norm() + EPS;

                Real dP_e = 0.5 * (u_coeffs.d_coeff[eid] + u_coeffs.d_coeff[nid]);
                Real coeff_n = rho * dP_e * area / dist;

                coeffs.aP[eid] += coeff_n;
                coeffs.aN[eid][ni] = -coeff_n;
            }
        }
    }

    void correctVelocityAndPressure(Mesh<3>& mesh, FieldManager& fields) {
        auto velocity = fields.getField<VectorField>("velocity");
        auto pressure = fields.getField<ScalarField>("pressure");
        auto p_corr = fields.getField<ScalarField>("pressure_correction");

        const Real rho = config.density;

        auto active = mesh.getActiveElements();
        for (auto eid : active) {
            const Element& elem = mesh.elements[eid];
            if (elem.domain != PhysicsDomain::FLUID && elem.domain != PhysicsDomain::COUPLING_INTERFACE) continue;

            Vec3 grad_p_corr(0.0);
            int count = 0;
            for (size_t ni = 0; ni < elem.neighbor_ids.size(); ++ni) {
                Index nid = elem.neighbor_ids[ni];
                if (nid == INVALID_ID || nid >= p_corr->size) continue;
                Vec3 dx = mesh.elements[nid].centroid - elem.centroid;
                Real dist = dx.norm() + EPS;
                Real dp = ((*p_corr)[nid] - (*p_corr)[eid]) / dist;
                for (int d = 0; d < 3; ++d) grad_p_corr[d] += dp * dx[d] / dist;
                ++count;
            }
            if (count > 0) {
                for (int d = 0; d < 3; ++d) {
                    Real d_coeff = (d == 0) ? u_coeffs.d_coeff[eid] :
                                   (d == 1) ? v_coeffs.d_coeff[eid] : w_coeffs.d_coeff[eid];
                    (*velocity)[eid][d] -= d_coeff * grad_p_corr[d] / rho;
                }
            }

            if (eid < pressure->size && eid < p_corr->size) {
                (*pressure)[eid] += config.underrelaxation_p * (*p_corr)[eid];
            }
        }
    }

    void enforceContinuity(Mesh<3>& mesh, FieldManager& fields) {
        computeMassFluxes(mesh, fields);
    }

    Real solveLinearSystemGaussSeidel(const Mesh<3>& mesh, VectorField& field,
                                      int comp, SIMPLECoefficients& coeffs) {
        Real max_delta = 0;
        auto active = mesh.getActiveElements();

        for (int sweep = 0; sweep < 5; ++sweep) {
            for (auto eid : active) {
                const Element& elem = mesh.elements[eid];
                if (elem.domain != PhysicsDomain::FLUID && elem.domain != PhysicsDomain::COUPLING_INTERFACE) continue;

                Real sum = coeffs.source[eid];
                for (size_t ni = 0; ni < elem.neighbor_ids.size() && ni < 6; ++ni) {
                    Index nid = elem.neighbor_ids[ni];
                    if (nid == INVALID_ID) continue;
                    if (nid < field.size) sum -= coeffs.aN[eid][ni] * field[nid][comp];
                }
                Real new_val = sum / (coeffs.aP[eid] + EPS);
                Real delta = std::abs(new_val - field[eid][comp]);
                max_delta = std::max(max_delta, delta);
                field[eid][comp] = new_val;
            }
        }
        return max_delta;
    }

    Real solveLinearSystemGaussSeidelScalar(const Mesh<3>& mesh, ScalarField& field,
                                            SIMPLECoefficients& coeffs) {
        Real max_delta = 0;
        auto active = mesh.getActiveElements();

        for (int sweep = 0; sweep < 20; ++sweep) {
            for (auto eid : active) {
                const Element& elem = mesh.elements[eid];
                if (elem.domain != PhysicsDomain::FLUID && elem.domain != PhysicsDomain::COUPLING_INTERFACE) continue;

                Real sum = coeffs.source[eid];
                for (size_t ni = 0; ni < elem.neighbor_ids.size() && ni < 6; ++ni) {
                    Index nid = elem.neighbor_ids[ni];
                    if (nid == INVALID_ID) continue;
                    if (nid < field.size) sum -= coeffs.aN[eid][ni] * field[nid];
                }
                Real new_val = sum / (coeffs.aP[eid] + EPS);
                Real delta = std::abs(new_val - field[eid]);
                max_delta = std::max(max_delta, delta);
                field[eid] = new_val;
            }
        }
        return max_delta;
    }
};

} // namespace mpc
