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
#include <cassert>
#include <cmath>

using namespace mpc;

int test_count = 0;
int pass_count = 0;

#define TEST(name) void test_##name()
#define RUN_TEST(name) do { \
    test_count++; \
    try { \
        test_##name(); \
        pass_count++; \
        std::cout << "  [PASS] " << #name << std::endl; \
    } catch (const std::exception& e) { \
        std::cout << "  [FAIL] " << #name << ": " << e.what() << std::endl; \
    } catch (...) { \
        std::cout << "  [FAIL] " << #name << ": unknown exception" << std::endl; \
    } \
} while(0)

TEST(vec_operations) {
    Vec3 a{1.0, 2.0, 3.0};
    Vec3 b{4.0, 5.0, 6.0};
    Vec3 c = a + b;
    assert(std::abs(c[0] - 5.0) < 1e-10);
    assert(std::abs(c[1] - 7.0) < 1e-10);
    assert(std::abs(c[2] - 9.0) < 1e-10);

    Real d = a.dot(b);
    assert(std::abs(d - (4 + 10 + 18)) < 1e-10);

    Vec3 e = a * 2.0;
    assert(std::abs(e[0] - 2.0) < 1e-10);

    Real n = a.norm();
    assert(std::abs(n - std::sqrt(14.0)) < 1e-10);
}

TEST(mesh_basic) {
    Mesh<3> mesh;
    Node n1; n1.coords = Vec3{0, 0, 0}; n1.global_id = 0;
    Node n2; n2.coords = Vec3{1, 0, 0}; n2.global_id = 1;
    Node n3; n3.coords = Vec3{1, 1, 0}; n3.global_id = 2;
    Node n4; n4.coords = Vec3{0, 1, 0}; n4.global_id = 3;
    Node n5; n5.coords = Vec3{0, 0, 1}; n5.global_id = 4;
    Node n6; n6.coords = Vec3{1, 0, 1}; n6.global_id = 5;
    Node n7; n7.coords = Vec3{1, 1, 1}; n7.global_id = 6;
    Node n8; n8.coords = Vec3{0, 1, 1}; n8.global_id = 7;

    Index i1 = mesh.addNode(n1);
    Index i2 = mesh.addNode(n2);
    Index i3 = mesh.addNode(n3);
    Index i4 = mesh.addNode(n4);
    Index i5 = mesh.addNode(n5);
    Index i6 = mesh.addNode(n6);
    Index i7 = mesh.addNode(n7);
    Index i8 = mesh.addNode(n8);

    Element e;
    e.type = ElementType::HEXAHEDRON;
    e.node_ids = {i1, i2, i3, i4, i5, i6, i7, i8};
    e.is_active = true;
    e.is_leaf = true;
    e.domain = PhysicsDomain::FLUID;
    mesh.addElement(e);

    mesh.computeElementGeometricQuantities();
    assert(std::abs(mesh.elements[0].volume - 1.0) < 1e-6);
    assert(std::abs(mesh.elements[0].centroid[0] - 0.5) < 1e-6);
    assert(std::abs(mesh.elements[0].centroid[1] - 0.5) < 1e-6);
    assert(std::abs(mesh.elements[0].centroid[2] - 0.5) < 1e-6);
}

TEST(field_manager) {
    FieldManager fm;
    auto p = fm.createField<ScalarField>("pressure", PhysicsDomain::FLUID);
    p->resize(100);
    for (int i = 0; i < 100; ++i) (*p)[i] = i * 0.1;

    auto p2 = fm.getField<ScalarField>("pressure");
    assert(p2 != nullptr);
    assert(std::abs((*p2)[50] - 5.0) < 1e-10);
    assert(std::abs(p2->max() - 9.9) < 1e-10);

    auto v = fm.createField<VectorField>("velocity", PhysicsDomain::FLUID, 3);
    v->resize(50);
    for (int i = 0; i < 50; ++i) (*v)[i] = Vec3{i * 1.0, 0, 0};
    assert(std::abs((*v)[10][0] - 10.0) < 1e-10);

    assert(fm.hasField("pressure"));
    assert(!fm.hasField("nonexistent"));
}

TEST(amr_refinement) {
    Mesh<3> mesh;
    Node n1; n1.coords = Vec3{0, 0, 0}; n1.global_id = 0;
    Node n2; n2.coords = Vec3{1, 0, 0}; n2.global_id = 1;
    Node n3; n3.coords = Vec3{1, 1, 0}; n3.global_id = 2;
    Node n4; n4.coords = Vec3{0, 1, 0}; n4.global_id = 3;
    Node n5; n5.coords = Vec3{0, 0, 1}; n5.global_id = 4;
    Node n6; n6.coords = Vec3{1, 0, 1}; n6.global_id = 5;
    Node n7; n7.coords = Vec3{1, 1, 1}; n7.global_id = 6;
    Node n8; n8.coords = Vec3{0, 1, 1}; n8.global_id = 7;

    mesh.addNode(n1); mesh.addNode(n2); mesh.addNode(n3); mesh.addNode(n4);
    mesh.addNode(n5); mesh.addNode(n6); mesh.addNode(n7); mesh.addNode(n8);

    Element e;
    e.type = ElementType::HEXAHEDRON;
    e.node_ids = {0, 1, 2, 3, 4, 5, 6, 7};
    e.is_active = true;
    e.is_leaf = true;
    e.domain = PhysicsDomain::FLUID;
    e.level = 0;
    e.owner_rank = 0;
    e.global_id = 0;
    mesh.addElement(e);
    mesh.computeElementGeometricQuantities();

    AMREngine amr;
    amr.next_global_node_id = 8;
    amr.next_global_elem_id = 1;
    amr.config.max_refinement_level = 4;

    bool refined = amr.refineElementHex(mesh, FieldManager(), 0);
    assert(refined);
    assert(!mesh.elements[0].is_active);
    assert(mesh.elements[0].child_ids.size() == 8);

    int active_count = 0;
    for (auto& el : mesh.elements) {
        if (el.is_active) {
            active_count++;
            assert(el.level == 1);
        }
    }
    assert(active_count == 8);
}

TEST(error_estimator) {
    Mesh<3> mesh;
    FieldManager fm;

    auto p = fm.createField<ScalarField>("pressure", PhysicsDomain::FLUID);
    p->resize(5);
    for (int i = 0; i < 5; ++i) (*p)[i] = i * 1.0;

    for (int i = 0; i < 5; ++i) {
        Element e;
        e.type = ElementType::HEXAHEDRON;
        e.is_active = true;
        e.centroid = Vec3{i * 1.0, 0, 0};
        e.volume = 1.0;
        for (int j = 0; j < 8; ++j) {
            Node n; n.global_id = i * 8 + j; mesh.addNode(n);
            e.node_ids.push_back(i * 8 + j);
        }
        mesh.addElement(e);
    }

    Real err = ErrorEstimator::computeResidualError(mesh, *p, *p, 2);
    assert(err >= 0);
}

TEST(interpolator_conservation) {
    Mesh<3> mesh;
    for (int k = 0; k < 2; ++k)
    for (int j = 0; j < 2; ++j)
    for (int i = 0; i < 2; ++i) {
        Node n;
        n.coords = Vec3{i * 0.5, j * 0.5, k * 0.5};
        n.global_id = k * 4 + j * 2 + i;
        mesh.addNode(n);
    }

    auto nid = [](int i, int j, int k) { return k * 4 + j * 2 + i; };

    int idx = 0;
    for (int k = 0; k < 1; ++k)
    for (int j = 0; j < 1; ++j)
    for (int i = 0; i < 1; ++i) {
        Element e;
        e.type = ElementType::HEXAHEDRON;
        e.node_ids = {
            nid(i, j, k), nid(i+1, j, k), nid(i+1, j+1, k), nid(i, j+1, k),
            nid(i, j, k+1), nid(i+1, j, k+1), nid(i+1, j+1, k+1), nid(i, j+1, k+1)
        };
        e.is_active = true;
        e.is_leaf = true;
        e.domain = (i == 0) ? PhysicsDomain::FLUID : PhysicsDomain::STRUCTURAL;
        e.volume = 0.125;
        e.centroid = Vec3{(i+0.5)*0.5, (j+0.5)*0.5, (k+0.5)*0.5};
        mesh.addElement(e);
    }

    ConservativeInterpolator ci;
    ScalarField src("T", PhysicsDomain::FLUID);
    src.resize(8);
    for (int i = 0; i < 8; ++i) src[i] = 300.0;

    ScalarField tgt("T", PhysicsDomain::STRUCTURAL);
    tgt.resize(8);
    for (int i = 0; i < 8; ++i) tgt[i] = 298.0;

    ci.interpolateScalarFieldConservative(mesh, src, tgt, PhysicsDomain::FLUID, PhysicsDomain::STRUCTURAL);
}

TEST(load_balancer_estimate) {
    Mesh<3> mesh;
    for (int i = 0; i < 100; ++i) {
        Element e;
        e.type = ElementType::HEXAHEDRON;
        e.is_active = true;
        e.is_leaf = true;
        e.domain = (i % 3 == 0) ? PhysicsDomain::STRUCTURAL : PhysicsDomain::FLUID;
        e.volume = 1.0;
        e.owner_rank = 0;
        e.level = 0;
        for (int j = 0; j < 8; ++j) {
            Node n; n.global_id = i * 8 + j; mesh.addNode(n);
            e.node_ids.push_back(i * 8 + j);
        }
        mesh.addElement(e);
    }

    LoadBalancer lb;
    Real imb = lb.computeLoadImbalance(mesh);
    assert(imb >= 0 && imb <= 10.0);
}

TEST(coupled_solver_init) {
    CoupledSolver solver;
    int argc = 1;
    char arg0[] = "test";
    char* argv[] = {arg0};
    solver.initialize(&argc, const_cast<char***>(&argv));
    assert(solver.is_initialized);

    solver.setupDefaultMesh(4, 4, 4, 1.0, 1.0, 1.0);
    assert(solver.mesh.elements.size() > 0);
    assert(solver.fields.hasField("pressure"));
    assert(solver.fields.hasField("temperature"));
    assert(solver.fields.hasField("velocity"));

    solver.parallel.finalize();
}

TEST(stable_timestep) {
    CoupledSolver solver;
    int argc = 1;
    char arg0[] = "test";
    char* argv[] = {arg0};
    solver.initialize(&argc, const_cast<char***>(&argv));
    solver.setupDefaultMesh(4, 4, 4);

    auto v = solver.fields.getField<VectorField>("velocity");
    if (v) {
        for (Index i = 0; i < static_cast<Index>(solver.mesh.elements.size()); ++i) {
            if (solver.mesh.elements[i].domain == PhysicsDomain::FLUID) {
                (*v)[i] = Vec3{10.0, 0, 0};
            }
        }
    }

    Real dt = solver.computeStableTimestep();
    assert(dt > 0);
    assert(dt <= solver.sim_config.dt_max + EPS);

    solver.parallel.finalize();
}

TEST(thermal_spectral) {
    CoupledSolver solver;
    int argc = 1;
    char arg0[] = "test";
    char* argv[] = {arg0};
    solver.initialize(&argc, const_cast<char***>(&argv));
    solver.setupDefaultMesh(6, 6, 6);

    auto T = solver.fields.getField<ScalarField>("temperature");
    if (T) {
        for (Index i = 0; i < static_cast<Index>(solver.mesh.elements.size()); ++i) {
            const auto& el = solver.mesh.elements[i];
            (*T)[i] = 298.0 + 10.0 * el.centroid[0];
        }
    }

    Real res = solver.thermal_solver.solve(solver.mesh, solver.fields, 1e-4);
    assert(res >= 0);

    solver.parallel.finalize();
}

int main() {
    std::cout << "Running unit tests...\n\n";

    RUN_TEST(vec_operations);
    RUN_TEST(mesh_basic);
    RUN_TEST(field_manager);
    RUN_TEST(amr_refinement);
    RUN_TEST(error_estimator);
    RUN_TEST(interpolator_conservation);
    RUN_TEST(load_balancer_estimate);
    RUN_TEST(coupled_solver_init);
    RUN_TEST(stable_timestep);
    RUN_TEST(thermal_spectral);

    std::cout << "\n=====================\n";
    std::cout << "Passed: " << pass_count << "/" << test_count << "\n";
    std::cout << "=====================\n";

    return (pass_count == test_count) ? 0 : 1;
}
