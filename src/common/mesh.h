#pragma once

#include "types.h"

namespace mpc {

enum class ElementType {
    VERTEX,
    EDGE,
    TRIANGLE,
    QUADRILATERAL,
    TETRAHEDRON,
    HEXAHEDRON,
    PRISM,
    PYRAMID
};

static inline int numElementNodes(ElementType t) {
    switch (t) {
        case ElementType::VERTEX: return 1;
        case ElementType::EDGE: return 2;
        case ElementType::TRIANGLE: return 3;
        case ElementType::QUADRILATERAL: return 4;
        case ElementType::TETRAHEDRON: return 4;
        case ElementType::HEXAHEDRON: return 8;
        case ElementType::PRISM: return 6;
        case ElementType::PYRAMID: return 5;
    }
    return 0;
}

static inline int elementDim(ElementType t) {
    switch (t) {
        case ElementType::VERTEX: return 0;
        case ElementType::EDGE: return 1;
        case ElementType::TRIANGLE:
        case ElementType::QUADRILATERAL: return 2;
        case ElementType::TETRAHEDRON:
        case ElementType::HEXAHEDRON:
        case ElementType::PRISM:
        case ElementType::PYRAMID: return 3;
    }
    return 0;
}

struct Node {
    Vec3 coords;
    Index global_id = INVALID_ID;
    int owner_rank = -1;
    int level = 0;
    bool is_ghost = false;
};

struct Face {
    std::vector<Index> node_ids;
    Index elem_left = INVALID_ID;
    Index elem_right = INVALID_ID;
    Vec3 normal;
    Real area = 0;
    Vec3 centroid;
    Index global_id = INVALID_ID;
};

struct Element {
    ElementType type;
    std::vector<Index> node_ids;
    std::vector<Index> face_ids;
    std::vector<Index> neighbor_ids;
    PhysicsDomain domain = PhysicsDomain::FLUID;
    int level = 0;
    bool is_active = true;
    bool is_leaf = true;
    Index parent_id = INVALID_ID;
    std::vector<Index> child_ids;
    Real volume = 0;
    Vec3 centroid;
    Index global_id = INVALID_ID;
    int owner_rank = -1;
    Real error_indicator = 0;
    RefinementState refinement_state = RefinementState::UNCHANGED;
};

template <int Dim>
class Mesh {
public:
    std::vector<Node> nodes;
    std::vector<Element> elements;
    std::vector<Face> faces;

    std::unordered_map<Index, Index> node_global_to_local;
    std::unordered_map<Index, Index> elem_global_to_local;

    Index num_global_nodes = 0;
    Index num_global_elements = 0;

    int max_level = 0;
    int min_level = 0;
    int dimension = Dim;

    Mesh() = default;

    Index addNode(const Node& n) {
        Index id = static_cast<Index>(nodes.size());
        nodes.push_back(n);
        if (n.global_id != INVALID_ID)
            node_global_to_local[n.global_id] = id;
        return id;
    }

    Index addElement(const Element& e) {
        Index id = static_cast<Index>(elements.size());
        elements.push_back(e);
        if (e.global_id != INVALID_ID)
            elem_global_to_local[e.global_id] = id;
        return id;
    }

    Index addFace(const Face& f) {
        Index id = static_cast<Index>(faces.size());
        faces.push_back(f);
        return id;
    }

    void computeElementGeometricQuantities() {
        for (auto& elem : elements) {
            if (!elem.is_active) continue;
            computeElementCentroid(elem);
            computeElementVolume(elem);
        }
    }

    void computeElementCentroid(Element& elem) {
        elem.centroid = Vec3(0.0);
        int n = static_cast<int>(elem.node_ids.size());
        for (auto nid : elem.node_ids) {
            elem.centroid += nodes[nid].coords;
        }
        elem.centroid *= 1.0 / n;
    }

    void computeElementVolume(Element& elem) {
        int n = static_cast<int>(elem.node_ids.size());
        if (elem.type == ElementType::HEXAHEDRON || elem.type == ElementType::QUADRILATERAL) {
            Real vol = 1.0;
            for (int d = 0; d < Dim; ++d) {
                Real minv = INF, maxv = -INF;
                for (auto nid : elem.node_ids) {
                    minv = std::min(minv, nodes[nid].coords[d]);
                    maxv = std::max(maxv, nodes[nid].coords[d]);
                }
                vol *= (maxv - minv);
            }
            elem.volume = vol;
        } else if (elem.type == ElementType::TETRAHEDRON && Dim == 3) {
            Vec3 a = nodes[elem.node_ids[0]].coords;
            Vec3 b = nodes[elem.node_ids[1]].coords;
            Vec3 c = nodes[elem.node_ids[2]].coords;
            Vec3 d = nodes[elem.node_ids[3]].coords;
            Vec3 ab = b - a;
            Vec3 ac = c - a;
            Vec3 ad = d - a;
            Vec3 cross{ab[1]*ac[2] - ab[2]*ac[1], ab[2]*ac[0] - ab[0]*ac[2], ab[0]*ac[1] - ab[1]*ac[0]};
            elem.volume = std::abs(cross.dot(ad)) / 6.0;
        } else if (elem.type == ElementType::TRIANGLE && Dim == 2) {
            Vec3 a = nodes[elem.node_ids[0]].coords;
            Vec3 b = nodes[elem.node_ids[1]].coords;
            Vec3 c = nodes[elem.node_ids[2]].coords;
            elem.volume = std::abs((b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0])) / 2.0;
        } else {
            Real h = 0.01;
            elem.volume = std::pow(h, Dim);
        }
    }

    Real characteristicLength(const Element& elem) const {
        if (Dim == 2) return std::sqrt(elem.volume);
        return std::pow(elem.volume, 1.0 / 3.0);
    }

    void updateLevels() {
        max_level = 0;
        min_level = 1000;
        for (const auto& elem : elements) {
            if (!elem.is_active) continue;
            max_level = std::max(max_level, elem.level);
            min_level = std::min(min_level, elem.level);
        }
    }

    std::vector<Index> getActiveElements() const {
        std::vector<Index> active;
        active.reserve(elements.size());
        for (Index i = 0; i < static_cast<Index>(elements.size()); ++i) {
            if (elements[i].is_active) active.push_back(i);
        }
        return active;
    }
};

using Mesh2D = Mesh<2>;
using Mesh3D = Mesh<3>;

} // namespace mpc
