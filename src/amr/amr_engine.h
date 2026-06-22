#pragma once

#include "types.h"
#include "mesh.h"
#include "fields.h"
#include "parallel_manager.h"

namespace mpc {

struct AMRConfig {
    int max_refinement_level = 8;
    int min_refinement_level = 0;
    Real refine_tolerance = 1e-3;
    Real coarsen_tolerance = 1e-5;
    Real error_scaling_fluid = 1.0;
    Real error_scaling_structural = 2.0;
    Real error_scaling_thermal = 0.5;
    int max_refine_per_step = 100000;
    int max_coarsen_per_step = 50000;
    bool enforce_2_1_balance = true;
    int buffer_layers = 1;
};

class ErrorEstimator {
public:
    static Real computeGradientJumpError(const Mesh<3>& mesh, const ScalarField& field, Index elem_id) {
        const Element& elem = mesh.elements[elem_id];
        if (!elem.is_active) return 0;

        Real error = 0;
        for (auto fid : elem.face_ids) {
            if (fid == INVALID_ID) continue;
            const Face& face = mesh.faces[fid];
            if (face.elem_right == INVALID_ID) continue;

            Index left = face.elem_left;
            Index right = face.elem_right;
            if (left >= static_cast<Index>(field.data.size()) ||
                right >= static_cast<Index>(field.data.size())) continue;

            Real v_left = field[left];
            Real v_right = field[right];
            Real h = mesh.characteristicLength(elem);
            error += (v_left - v_right) * (v_left - v_right) * face.area / h;
        }
        return std::sqrt(error);
    }

    static Real computeResidualError(const Mesh<3>& mesh, const ScalarField& phi,
                                     const ScalarField& rhs, Index elem_id, Real dt = 1e-3) {
        const Element& elem = mesh.elements[elem_id];
        if (!elem.is_active) return 0;

        Real h = mesh.characteristicLength(elem);
        Real laplacian = 0;
        int count = 0;
        for (auto nid : elem.neighbor_ids) {
            if (nid == INVALID_ID || nid >= static_cast<Index>(phi.data.size())) continue;
            laplacian += phi[nid] - phi[elem_id];
            ++count;
        }
        if (count > 0) laplacian /= count;
        Real residual = std::abs(laplacian - (elem_id < static_cast<Index>(rhs.data.size()) ? rhs[elem_id] : 0));
        return h * h * residual;
    }

    static Real computeStrainGradientError(const Mesh<3>& mesh, const VectorField& displacement, Index elem_id) {
        const Element& elem = mesh.elements[elem_id];
        if (!elem.is_active || elem.domain != PhysicsDomain::STRUCTURAL) return 0;

        Real h = mesh.characteristicLength(elem);
        Real strain_jump = 0;

        for (auto fid : elem.face_ids) {
            if (fid == INVALID_ID) continue;
            const Face& face = mesh.faces[fid];
            if (face.elem_right == INVALID_ID) continue;

            Index left = face.elem_left;
            Index right = face.elem_right;
            if (left >= static_cast<Index>(displacement.data.size()) ||
                right >= static_cast<Index>(displacement.data.size())) continue;

            Vec3 du = displacement[right] - displacement[left];
            strain_jump += du.normSquared() * face.area / h;
        }
        return std::sqrt(strain_jump);
    }

    static Real computeThermalGradientError(const Mesh<3>& mesh, const ScalarField& temperature, Index elem_id) {
        const Element& elem = mesh.elements[elem_id];
        if (!elem.is_active) return 0;

        Real h = mesh.characteristicLength(elem);
        Real grad_sq = 0;
        for (auto nid : elem.neighbor_ids) {
            if (nid == INVALID_ID || nid >= static_cast<Index>(temperature.data.size())) continue;
            Vec3 dx = mesh.elements[nid].centroid - elem.centroid;
            Real dt_val = temperature[nid] - temperature[elem_id];
            grad_sq += (dt_val * dt_val) / (dx.normSquared() + EPS);
        }
        return h * h * std::sqrt(grad_sq) * std::abs(temperature[elem_id]);
    }
};

class AMREngine {
public:
    AMRConfig config;
    ParallelManager* parallel = nullptr;
    Index next_global_node_id = 0;
    Index next_global_elem_id = 0;

    AMREngine() = default;

    void setParallelManager(ParallelManager* p) { parallel = p; }

    void computeErrorIndicators(Mesh<3>& mesh, const FieldManager& fields) {
        auto pressure = fields.getField<ScalarField>("pressure");
        auto velocity = fields.getField<VectorField>("velocity");
        auto temperature = fields.getField<ScalarField>("temperature");
        auto displacement = fields.getField<VectorField>("displacement");

        for (Index i = 0; i < static_cast<Index>(mesh.elements.size()); ++i) {
            auto& elem = mesh.elements[i];
            if (!elem.is_active) { elem.error_indicator = 0; continue; }

            Real total_error = 0;

            if (elem.domain == PhysicsDomain::FLUID) {
                if (pressure && i < pressure->size)
                    total_error += config.error_scaling_fluid *
                        ErrorEstimator::computeGradientJumpError(mesh, *pressure, i);
                if (velocity && i < velocity->size) {
                    ScalarField vel_mag;
                    vel_mag.resize(velocity->size);
                    for (Index j = 0; j < velocity->size; ++j)
                        vel_mag[j] = (*velocity)[j].norm();
                    total_error += config.error_scaling_fluid *
                        ErrorEstimator::computeGradientJumpError(mesh, vel_mag, i);
                }
            } else if (elem.domain == PhysicsDomain::STRUCTURAL) {
                if (displacement && i < displacement->size)
                    total_error += config.error_scaling_structural *
                        ErrorEstimator::computeStrainGradientError(mesh, *displacement, i);
            } else if (elem.domain == PhysicsDomain::THERMAL) {
                if (temperature && i < temperature->size)
                    total_error += config.error_scaling_thermal *
                        ErrorEstimator::computeThermalGradientError(mesh, *temperature, i);
            } else if (elem.domain == PhysicsDomain::COUPLING_INTERFACE) {
                if (pressure)  total_error += config.error_scaling_fluid * 2.0 *
                    ErrorEstimator::computeGradientJumpError(mesh, *pressure, i);
                if (temperature) total_error += config.error_scaling_thermal * 2.0 *
                    ErrorEstimator::computeThermalGradientError(mesh, *temperature, i);
            }

            elem.error_indicator = total_error;
        }
    }

    std::pair<int, int> adaptiveRefinement(Mesh<3>& mesh, FieldManager& fields) {
        int refined_count = 0;
        int coarsened_count = 0;

        computeErrorIndicators(mesh, fields);

        Real global_max_err = 0;
        for (auto& elem : mesh.elements) {
            if (elem.is_active) global_max_err = std::max(global_max_err, elem.error_indicator);
        }
        if (parallel) global_max_err = parallel->mpi.maxReduce(global_max_err);

        Real refine_thresh = config.refine_tolerance * (global_max_err > EPS ? global_max_err : 1.0);
        Real coarsen_thresh = config.coarsen_tolerance * (global_max_err > EPS ? global_max_err : 1.0);

        std::vector<Index> to_refine, to_coarsen;
        for (Index i = 0; i < static_cast<Index>(mesh.elements.size()); ++i) {
            auto& elem = mesh.elements[i];
            if (!elem.is_active) continue;
            if (elem.error_indicator > refine_thresh && elem.level < config.max_refinement_level) {
                to_refine.push_back(i);
            } else if (elem.error_indicator < coarsen_thresh && elem.level > config.min_refinement_level
                       && elem.parent_id != INVALID_ID) {
                to_coarsen.push_back(i);
            }
        }

        if (config.enforce_2_1_balance) {
            enforceBalanceCondition(mesh, to_refine, to_coarsen);
        }

        if (static_cast<int>(to_refine.size()) > config.max_refine_per_step)
            to_refine.resize(config.max_refine_per_step);
        if (static_cast<int>(to_coarsen.size()) > config.max_coarsen_per_step)
            to_coarsen.resize(config.max_coarsen_per_step);

        refined_count = refineElements(mesh, fields, to_refine);
        coarsened_count = coarsenElements(mesh, fields, to_coarsen);

        mesh.computeElementGeometricQuantities();
        mesh.updateLevels();

        return {refined_count, coarsened_count};
    }

    void enforceBalanceCondition(Mesh<3>& mesh, std::vector<Index>& to_refine, std::vector<Index>& to_coarsen) {
        std::set<Index> refine_set(to_refine.begin(), to_refine.end());
        bool changed = true;
        int iter = 0;
        while (changed && iter < 10) {
            changed = false;
            for (Index i = 0; i < static_cast<Index>(mesh.elements.size()); ++i) {
                if (!mesh.elements[i].is_active) continue;
                bool needs_refine = refine_set.count(i) > 0;
                if (!needs_refine) {
                    for (auto nid : mesh.elements[i].neighbor_ids) {
                        if (nid == INVALID_ID || !mesh.elements[nid].is_active) continue;
                        if (refine_set.count(nid) && mesh.elements[nid].level >= mesh.elements[i].level) {
                            if (mesh.elements[i].level < config.max_refinement_level) {
                                refine_set.insert(i);
                                changed = true;
                            }
                        }
                    }
                }
            }
            ++iter;
        }
        to_refine.assign(refine_set.begin(), refine_set.end());

        std::set<Index> coarsen_set(to_coarsen.begin(), to_coarsen.end());
        std::vector<Index> new_to_coarsen;
        for (auto cid : to_coarsen) {
            bool can_coarsen = true;
            for (auto nid : mesh.elements[cid].neighbor_ids) {
                if (nid == INVALID_ID || !mesh.elements[nid].is_active) continue;
                if (mesh.elements[nid].level - mesh.elements[cid].level > 0) {
                    can_coarsen = false;
                    break;
                }
            }
            if (can_coarsen) new_to_coarsen.push_back(cid);
        }
        to_coarsen = new_to_coarsen;
    }

    int refineElements(Mesh<3>& mesh, FieldManager& fields, const std::vector<Index>& to_refine) {
        int count = 0;
        for (auto eid : to_refine) {
            if (!mesh.elements[eid].is_active || !mesh.elements[eid].is_leaf) continue;
            if (refineElementHex(mesh, fields, eid)) ++count;
        }
        return count;
    }

    bool refineElementHex(Mesh<3>& mesh, FieldManager& fields, Index elem_id) {
        Element& parent = mesh.elements[elem_id];
        if (parent.level >= config.max_refinement_level) return false;
        if (parent.node_ids.size() != 8) return false;

        parent.is_active = false;
        parent.is_leaf = false;
        parent.refinement_state = RefinementState::REFINED;

        std::array<Index, 8> n = {};
        for (int i = 0; i < 8; ++i) n[i] = parent.node_ids[i];

        std::array<Index, 12> edge_mid = {};
        std::array<std::pair<Index, Index>, 12> edges = {{
            {0,1},{1,2},{2,3},{3,0},
            {4,5},{5,6},{6,7},{7,4},
            {0,4},{1,5},{2,6},{3,7}
        }};

        for (int i = 0; i < 12; ++i) {
            Vec3 mid_p = (mesh.nodes[n[edges[i].first]].coords +
                          mesh.nodes[n[edges[i].second]].coords) * 0.5;
            Node mid_node;
            mid_node.coords = mid_p;
            mid_node.level = parent.level + 1;
            mid_node.owner_rank = parent.owner_rank;
            mid_node.global_id = next_global_node_id++;
            edge_mid[i] = mesh.addNode(mid_node);
        }

        Vec3 face_centroid_coords[6];
        face_centroid_coords[0] = (mesh.nodes[n[0]].coords + mesh.nodes[n[1]].coords +
                                   mesh.nodes[n[2]].coords + mesh.nodes[n[3]].coords) * 0.25;
        face_centroid_coords[1] = (mesh.nodes[n[4]].coords + mesh.nodes[n[5]].coords +
                                   mesh.nodes[n[6]].coords + mesh.nodes[n[7]].coords) * 0.25;
        face_centroid_coords[2] = (mesh.nodes[n[0]].coords + mesh.nodes[n[1]].coords +
                                   mesh.nodes[n[5]].coords + mesh.nodes[n[4]].coords) * 0.25;
        face_centroid_coords[3] = (mesh.nodes[n[1]].coords + mesh.nodes[n[2]].coords +
                                   mesh.nodes[n[6]].coords + mesh.nodes[n[5]].coords) * 0.25;
        face_centroid_coords[4] = (mesh.nodes[n[2]].coords + mesh.nodes[n[3]].coords +
                                   mesh.nodes[n[7]].coords + mesh.nodes[n[6]].coords) * 0.25;
        face_centroid_coords[5] = (mesh.nodes[n[3]].coords + mesh.nodes[n[0]].coords +
                                   mesh.nodes[n[4]].coords + mesh.nodes[n[7]].coords) * 0.25;

        std::array<Index, 6> face_mid = {};
        for (int i = 0; i < 6; ++i) {
            Node nf;
            nf.coords = face_centroid_coords[i];
            nf.level = parent.level + 1;
            nf.owner_rank = parent.owner_rank;
            nf.global_id = next_global_node_id++;
            face_mid[i] = mesh.addNode(nf);
        }

        Vec3 center_p = Vec3(0.0);
        for (int i = 0; i < 8; ++i) center_p += mesh.nodes[n[i]].coords;
        center_p *= 0.125;
        Node center_node;
        center_node.coords = center_p;
        center_node.level = parent.level + 1;
        center_node.owner_rank = parent.owner_rank;
        center_node.global_id = next_global_node_id++;
        Index center_id = mesh.addNode(center_node);

        std::array<std::array<Index, 8>, 8> child_nodes = {{
            {n[0], edge_mid[0], face_mid[0], edge_mid[3], edge_mid[8], face_mid[2], center_id, face_mid[5]},
            {edge_mid[0], n[1], edge_mid[1], face_mid[0], face_mid[2], edge_mid[9], face_mid[3], center_id},
            {face_mid[0], edge_mid[1], n[2], edge_mid[2], center_id, face_mid[3], edge_mid[10], face_mid[4]},
            {edge_mid[3], face_mid[0], edge_mid[2], n[3], face_mid[5], center_id, face_mid[4], edge_mid[11]},
            {edge_mid[8], face_mid[2], center_id, face_mid[5], n[4], edge_mid[4], face_mid[1], edge_mid[7]},
            {face_mid[2], edge_mid[9], face_mid[3], center_id, edge_mid[4], n[5], edge_mid[5], face_mid[1]},
            {center_id, face_mid[3], edge_mid[10], face_mid[4], face_mid[1], edge_mid[5], n[6], edge_mid[6]},
            {face_mid[5], center_id, face_mid[4], edge_mid[11], edge_mid[7], face_mid[1], edge_mid[6], n[7]}
        }};

        parent.child_ids.clear();
        for (int c = 0; c < 8; ++c) {
            Element child;
            child.type = ElementType::HEXAHEDRON;
            child.node_ids = child_nodes[c];
            child.domain = parent.domain;
            child.level = parent.level + 1;
            child.is_active = true;
            child.is_leaf = true;
            child.parent_id = elem_id;
            child.owner_rank = parent.owner_rank;
            child.global_id = next_global_elem_id++;
            child.refinement_state = RefinementState::REFINED;
            Index child_id = mesh.addElement(child);
            parent.child_ids.push_back(child_id);
        }

        interpolateFieldToChildren(mesh, fields, elem_id);

        return true;
    }

    int coarsenElements(Mesh<3>& mesh, FieldManager& fields, const std::vector<Index>& to_coarsen) {
        int count = 0;
        std::set<Index> processed_parents;
        for (auto cid : to_coarsen) {
            Index pid = mesh.elements[cid].parent_id;
            if (pid == INVALID_ID || processed_parents.count(pid)) continue;

            auto& parent = mesh.elements[pid];
            if (parent.is_active) continue;

            bool all_children_leaf = true;
            for (auto ch : parent.child_ids) {
                if (ch == INVALID_ID || !mesh.elements[ch].is_leaf) {
                    all_children_leaf = false;
                    break;
                }
            }
            if (!all_children_leaf) continue;

            processed_parents.insert(pid);
            parent.is_active = true;
            parent.is_leaf = true;
            parent.refinement_state = RefinementState::COARSENED;

            for (auto ch : parent.child_ids) {
                if (ch != INVALID_ID && ch < static_cast<Index>(mesh.elements.size())) {
                    mesh.elements[ch].is_active = false;
                    mesh.elements[ch].refinement_state = RefinementState::COARSENED;
                }
            }

            interpolateFieldToParent(mesh, fields, pid);
            ++count;
        }
        return count;
    }

    void interpolateFieldToChildren(Mesh<3>& mesh, FieldManager& fields, Index parent_id) {
        const Element& parent = mesh.elements[parent_id];
        if (parent.child_ids.empty()) return;

        for (auto& kv : fields.fields) {
            auto sf = std::dynamic_pointer_cast<ScalarField>(kv.second);
            if (sf && parent_id < sf->size) {
                Real parent_val = (*sf)[parent_id];
                for (auto ch : parent.child_ids) {
                    while (sf->size <= ch) sf->data.push_back(parent_val);
                    (*sf)[ch] = parent_val;
                }
            }
            auto vf = std::dynamic_pointer_cast<VectorField>(kv.second);
            if (vf && parent_id < vf->size) {
                Vec3 parent_val = (*vf)[parent_id];
                for (auto ch : parent.child_ids) {
                    while (vf->size <= ch) vf->data.push_back(parent_val);
                    (*vf)[ch] = parent_val;
                }
            }
        }
    }

    void interpolateFieldToParent(Mesh<3>& mesh, FieldManager& fields, Index parent_id) {
        Element& parent = mesh.elements[parent_id];
        std::vector<Index> active_children;
        for (auto ch : parent.child_ids) {
            if (ch != INVALID_ID && ch < static_cast<Index>(mesh.elements.size()) && mesh.elements[ch].is_active) {
                active_children.push_back(ch);
            }
        }
        if (active_children.empty()) return;

        for (auto& kv : fields.fields) {
            auto sf = std::dynamic_pointer_cast<ScalarField>(kv.second);
            if (sf) {
                Real sum = 0, total_vol = 0;
                for (auto ch : active_children) {
                    if (ch < sf->size) {
                        Real w = mesh.elements[ch].volume;
                        sum += (*sf)[ch] * w;
                        total_vol += w;
                    }
                }
                if (total_vol > EPS && parent_id < sf->size) {
                    (*sf)[parent_id] = sum / total_vol;
                }
            }
            auto vf = std::dynamic_pointer_cast<VectorField>(kv.second);
            if (vf) {
                Vec3 sum(0.0);
                Real total_vol = 0;
                for (auto ch : active_children) {
                    if (ch < vf->size) {
                        Real w = mesh.elements[ch].volume;
                        sum += (*vf)[ch] * w;
                        total_vol += w;
                    }
                }
                if (total_vol > EPS && parent_id < vf->size) {
                    (*vf)[parent_id] = sum / total_vol;
                }
            }
        }
    }

    void resetRefinementState(Mesh<3>& mesh) {
        for (auto& e : mesh.elements) {
            e.refinement_state = RefinementState::UNCHANGED;
        }
    }
};

} // namespace mpc
