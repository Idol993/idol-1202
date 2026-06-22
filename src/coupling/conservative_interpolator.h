#pragma once

#include "types.h"
#include "mesh.h"
#include "fields.h"
#include "parallel_manager.h"

namespace mpc {

enum class InterpolationMethod {
    NEAREST_NEIGHBOR,
    VOLUME_WEIGHTED,
    CONSERVATIVE,
    RADIAL_BASIS,
    MORTAR_METHOD
};

struct InterpolationConfig {
    InterpolationMethod method = InterpolationMethod::CONSERVATIVE;
    Real search_radius_factor = 1.5;
    int max_neighbors = 20;
    Real rbf_sigma = 0.1;
    bool enforce_conservation = true;
    Real conservation_tolerance = 1e-6;
    int max_correction_iters = 10;
};

class ConservativeInterpolator {
public:
    InterpolationConfig config;
    ParallelManager* parallel = nullptr;

    struct InterpolationPoint {
        Vec3 position;
        Real volume;
        PhysicsDomain domain;
        Index source_id;
    };

    struct NeighborInfo {
        std::vector<Index> neighbor_ids;
        std::vector<Real> weights;
        Real total_weight;
    };

    ConservativeInterpolator() = default;

    void setParallelManager(ParallelManager* p) { parallel = p; }

    void interpolateScalarFieldConservative(
        Mesh<3>& mesh, const ScalarField& source, ScalarField& target,
        PhysicsDomain source_domain, PhysicsDomain target_domain) const {

        Index nelem = static_cast<Index>(mesh.elements.size());
        if (target.size < nelem) target.resize(nelem);

        std::vector<InterpolationPoint> src_points, tgt_points;
        for (Index i = 0; i < nelem; ++i) {
            const auto& elem = mesh.elements[i];
            if (!elem.is_active) continue;
            InterpolationPoint pt{elem.centroid, elem.volume, elem.domain, i};
            if (elem.domain == source_domain || elem.domain == PhysicsDomain::COUPLING_INTERFACE)
                src_points.push_back(pt);
            if (elem.domain == target_domain || elem.domain == PhysicsDomain::COUPLING_INTERFACE)
                tgt_points.push_back(pt);
        }

        std::vector<NeighborInfo> interp_info(tgt_points.size());

        for (size_t ti = 0; ti < tgt_points.size(); ++ti) {
            const auto& tp = tgt_points[ti];
            auto& info = interp_info[ti];
            std::vector<std::pair<Real, Index>> dist_sorted;

            Real h_ref = std::pow(std::abs(tp.volume), 1.0 / 3.0) + EPS;
            Real search_r = config.search_radius_factor * h_ref;

            for (size_t si = 0; si < src_points.size(); ++si) {
                Real dist = (src_points[si].position - tp.position).norm();
                if (dist < search_r) {
                    dist_sorted.emplace_back(dist, si);
                }
            }

            std::sort(dist_sorted.begin(), dist_sorted.end());
            int n_use = std::min(config.max_neighbors, (int)dist_sorted.size());
            if (n_use == 0) n_use = std::min(4, (int)src_points.size());

            info.neighbor_ids.resize(n_use);
            info.weights.resize(n_use);
            info.total_weight = 0;

            for (int i = 0; i < n_use; ++i) {
                Index si = dist_sorted[i].second;
                info.neighbor_ids[i] = src_points[si].source_id;

                Real d = std::max(dist_sorted[i].first, 1e-8 * h_ref);
                Real w = 0;
                if (config.method == InterpolationMethod::CONSERVATIVE ||
                    config.method == InterpolationMethod::VOLUME_WEIGHTED) {
                    w = src_points[si].volume / (d * d + EPS);
                } else if (config.method == InterpolationMethod::RADIAL_BASIS) {
                    Real r = d / (config.rbf_sigma * h_ref + EPS);
                    w = std::exp(-r * r);
                } else {
                    w = (i == 0) ? 1.0 : 0.0;
                }
                info.weights[i] = w;
                info.total_weight += w;
            }
        }

        for (size_t ti = 0; ti < tgt_points.size(); ++ti) {
            Index tid = tgt_points[ti].source_id;
            if (tid >= target.size) continue;

            const auto& info = interp_info[ti];
            if (info.total_weight < EPS) {
                if (tid < source.size) target[tid] = source[tid];
                continue;
            }

            Real val = 0;
            for (size_t i = 0; i < info.neighbor_ids.size(); ++i) {
                Index sid = info.neighbor_ids[i];
                if (sid < source.size) {
                    val += info.weights[i] / info.total_weight * source[sid];
                }
            }
            target[tid] = val;
        }

        if (config.enforce_conservation) {
            enforceScalarConservation(mesh, source, target,
                                     source_domain, target_domain);
        }
    }

    void interpolateVectorFieldConservative(
        Mesh<3>& mesh, const VectorField& source, VectorField& target,
        PhysicsDomain source_domain, PhysicsDomain target_domain, int vec_dim = 3) const {

        Index nelem = static_cast<Index>(mesh.elements.size());
        if (target.size < nelem) target.resize(nelem);

        for (int d = 0; d < vec_dim; ++d) {
            ScalarField src_comp, tgt_comp;
            src_comp.resize(nelem);
            tgt_comp.resize(nelem);

            for (Index i = 0; i < nelem && i < source.size; ++i)
                src_comp[i] = source[i][d];

            interpolateScalarFieldConservative(mesh, src_comp, tgt_comp,
                                              source_domain, target_domain);

            for (Index i = 0; i < nelem && i < target.size; ++i)
                target[i][d] = tgt_comp[i];
        }
    }

    void enforceScalarConservation(
        Mesh<3>& mesh, const ScalarField& source, ScalarField& target,
        PhysicsDomain source_domain, PhysicsDomain target_domain) const {

        Real integral_src = 0, integral_tgt = 0;
        Real vol_src = 0, vol_tgt = 0;
        Index nelem = static_cast<Index>(mesh.elements.size());

        for (Index i = 0; i < nelem; ++i) {
            const auto& elem = mesh.elements[i];
            if (!elem.is_active) continue;
            Real v = std::abs(elem.volume);

            if ((elem.domain == source_domain || elem.domain == PhysicsDomain::COUPLING_INTERFACE)
                && i < source.size) {
                integral_src += source[i] * v;
                vol_src += v;
            }
            if ((elem.domain == target_domain || elem.domain == PhysicsDomain::COUPLING_INTERFACE)
                && i < target.size) {
                integral_tgt += target[i] * v;
                vol_tgt += v;
            }
        }

        if (parallel) {
            integral_src = parallel->mpi.sumReduce(integral_src);
            integral_tgt = parallel->mpi.sumReduce(integral_tgt);
            vol_src = parallel->mpi.sumReduce(vol_src);
            vol_tgt = parallel->mpi.sumReduce(vol_tgt);
        }

        if (std::abs(integral_tgt) < EPS && std::abs(integral_src) < EPS) return;
        Real ratio = (std::abs(integral_tgt) > EPS) ?
            (integral_src - integral_tgt) / integral_tgt : 0;

        if (std::abs(ratio) < config.conservation_tolerance) return;

        for (int iter = 0; iter < config.max_correction_iters; ++iter) {
            Real correction = 0;
            if (vol_tgt > EPS) correction = (integral_src - integral_tgt) / vol_tgt;

            for (Index i = 0; i < nelem && i < target.size; ++i) {
                const auto& elem = mesh.elements[i];
                if (!elem.is_active) continue;
                if (elem.domain == target_domain || elem.domain == PhysicsDomain::COUPLING_INTERFACE) {
                    target[i] += correction;
                }
            }

            integral_tgt = 0;
            for (Index i = 0; i < nelem && i < target.size; ++i) {
                const auto& elem = mesh.elements[i];
                if (!elem.is_active) continue;
                if (elem.domain == target_domain || elem.domain == PhysicsDomain::COUPLING_INTERFACE) {
                    integral_tgt += target[i] * std::abs(elem.volume);
                }
            }
            if (parallel) integral_tgt = parallel->mpi.sumReduce(integral_tgt);

            Real new_ratio = std::abs(integral_src - integral_tgt) /
                            (std::abs(integral_src) + EPS);
            if (new_ratio < config.conservation_tolerance) break;
        }
    }

    void transferFluidPressureToStructure(
        Mesh<3>& mesh, const ScalarField& pressure,
        ScalarField& structure_load, VectorField& surface_force) const {

        Index nelem = static_cast<Index>(mesh.elements.size());
        if (structure_load.size < nelem) structure_load.resize(nelem);
        if (surface_force.size < nelem) surface_force.resize(nelem);

        for (Index i = 0; i < nelem; ++i) {
            const auto& elem = mesh.elements[i];
            if (!elem.is_active) continue;

            if (elem.domain == PhysicsDomain::FLUID || elem.domain == PhysicsDomain::COUPLING_INTERFACE) {
                if (i < pressure.size) structure_load[i] = -pressure[i];
            }

            if (elem.domain == PhysicsDomain::STRUCTURAL || elem.domain == PhysicsDomain::COUPLING_INTERFACE) {
                for (size_t fi = 0; fi < elem.face_ids.size(); ++fi) {
                    Index fid = elem.face_ids[fi];
                    if (fid == INVALID_ID) continue;
                    const Face& face = mesh.faces[fid];

                    Index nid = elem.neighbor_ids.size() > fi ? elem.neighbor_ids[fi] : INVALID_ID;
                    bool on_fluid_interface = false;
                    if (nid != INVALID_ID && nid < nelem) {
                        auto& nd = mesh.elements[nid];
                        if (nd.domain == PhysicsDomain::FLUID || nd.domain == PhysicsDomain::COUPLING_INTERFACE) {
                            on_fluid_interface = true;
                        }
                    }

                    if (on_fluid_interface || elem.domain == PhysicsDomain::COUPLING_INTERFACE) {
                        Real p_val = 0;
                        if (nid != INVALID_ID && nid < pressure.size) p_val = pressure[nid];
                        else if (i < pressure.size) p_val = pressure[i];

                        Vec3 force = face.normal * (p_val * face.area);
                        if (i < surface_force.size) {
                            surface_force[i] += force;
                        }
                    }
                }
            }
        }

        interpolateScalarFieldConservative(mesh, pressure, structure_load,
                                          PhysicsDomain::FLUID, PhysicsDomain::STRUCTURAL);

        if (config.enforce_conservation) {
            Vec3 total_force(0.0);
            for (Index i = 0; i < nelem && i < surface_force.size; ++i) {
                const auto& elem = mesh.elements[i];
                if (!elem.is_active) continue;
                if (elem.domain == PhysicsDomain::STRUCTURAL || elem.domain == PhysicsDomain::COUPLING_INTERFACE) {
                    total_force += surface_force[i];
                }
            }

            Real total_pressure_force = 0;
            for (Index i = 0; i < nelem; ++i) {
                const auto& elem = mesh.elements[i];
                if (!elem.is_active) continue;
                if (elem.domain == PhysicsDomain::COUPLING_INTERFACE || elem.domain == PhysicsDomain::FLUID) {
                    for (auto fid : elem.face_ids) {
                        if (fid == INVALID_ID) continue;
                        if (i < pressure.size) total_pressure_force += pressure[i] * mesh.faces[fid].area;
                    }
                }
            }
        }
    }

    void transferStructureTemperatureToFluid(
        Mesh<3>& mesh, const ScalarField& structural_temp,
        ScalarField& fluid_temp, const VectorField& displacement,
        ScalarField& heat_transfer_coeff) const {

        interpolateScalarFieldConservative(mesh, structural_temp, fluid_temp,
                                          PhysicsDomain::STRUCTURAL, PhysicsDomain::FLUID);
    }

    void transferFluidTemperatureToStructure(
        Mesh<3>& mesh, const ScalarField& fluid_temp,
        ScalarField& structural_temp) const {

        interpolateScalarFieldConservative(mesh, fluid_temp, structural_temp,
                                          PhysicsDomain::FLUID, PhysicsDomain::STRUCTURAL);
    }

    void transferStructureDeformationToFluidMesh(
        Mesh<3>& mesh, const VectorField& structure_disp_nodes,
        VectorField& fluid_disp) const {

        Index nelem = static_cast<Index>(mesh.elements.size());
        if (fluid_disp.size < nelem) fluid_disp.resize(nelem);

        for (Index i = 0; i < nelem; ++i) {
            const auto& elem = mesh.elements[i];
            if (!elem.is_active) continue;
            if (elem.domain == PhysicsDomain::FLUID || elem.domain == PhysicsDomain::COUPLING_INTERFACE) {
                Vec3 avg_disp(0.0);
                int count = 0;
                for (auto nid : elem.node_ids) {
                    if (nid < structure_disp_nodes.size) {
                        avg_disp += structure_disp_nodes[nid];
                        ++count;
                    }
                }
                if (count > 0 && i < fluid_disp.size) {
                    fluid_disp[i] = avg_disp / count;
                }
            }
        }
    }

    Real checkMassConservation(Mesh<3>& mesh, const ScalarField& density,
                               const VectorField& velocity, Real dt) const {
        Real mass_change = 0;
        Index nelem = static_cast<Index>(mesh.elements.size());

        for (Index i = 0; i < nelem; ++i) {
            const auto& elem = mesh.elements[i];
            if (!elem.is_active || elem.domain != PhysicsDomain::FLUID) continue;
            if (i >= density.size || i >= velocity.size) continue;

            Real div_v = 0;
            for (size_t fi = 0; fi < elem.face_ids.size() && fi < elem.neighbor_ids.size(); ++fi) {
                Index fid = elem.face_ids[fi];
                Index nid = elem.neighbor_ids[fi];
                if (fid == INVALID_ID || nid == INVALID_ID) continue;

                const Face& face = mesh.faces[fid];
                Vec3 v_avg = (velocity[i] + velocity[nid]) * 0.5;
                div_v += v_avg.dot(face.normal) * face.area;
            }
            mass_change += density[i] * div_v * dt;
        }
        return mass_change;
    }

    Real checkMomentumConservation(Mesh<3>& mesh, const ScalarField& pressure,
                                   const VectorField& velocity,
                                   const ScalarField& density, Real dt) const {
        Vec3 total_mom(0.0);
        Index nelem = static_cast<Index>(mesh.elements.size());

        for (Index i = 0; i < nelem; ++i) {
            const auto& elem = mesh.elements[i];
            if (!elem.is_active) continue;
            if (i >= velocity.size || i >= density.size) continue;
            Real rho = density[i];
            Vec3 mom = velocity[i] * rho * std::abs(elem.volume);
            total_mom += mom;
        }
        return total_mom.norm();
    }

    Real checkEnergyConservation(Mesh<3>& mesh, const ScalarField& temperature,
                                 const ScalarField& density,
                                 const ScalarField& specific_heat,
                                 const VectorField& velocity) const {
        Real total_energy = 0;
        Index nelem = static_cast<Index>(mesh.elements.size());

        for (Index i = 0; i < nelem; ++i) {
            const auto& elem = mesh.elements[i];
            if (!elem.is_active) continue;
            if (i >= temperature.size || i >= density.size || i >= specific_heat.size) continue;

            Real rho = density[i];
            Real cp = specific_heat[i];
            Real T = temperature[i];
            Real internal = rho * cp * T * std::abs(elem.volume);
            Real kinetic = 0;
            if (i < velocity.size) {
                Real v2 = velocity[i].normSquared();
                kinetic = 0.5 * rho * v2 * std::abs(elem.volume);
            }
            total_energy += internal + kinetic;
        }
        return total_energy;
    }
};

} // namespace mpc
