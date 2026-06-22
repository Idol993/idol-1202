#pragma once

#include "types.h"
#include "mesh.h"
#include <any>

namespace mpc {

class FieldBase {
public:
    std::string name;
    FieldType type;
    PhysicsDomain domain;
    int n_components = 1;
    Index size = 0;
    int time_level = 0;

    FieldBase() = default;
    FieldBase(const std::string& n, FieldType t, PhysicsDomain d, int nc)
        : name(n), type(t), domain(d), n_components(nc) {}
    virtual ~FieldBase() = default;

    virtual void resize(Index s) = 0;
    virtual std::shared_ptr<FieldBase> clone() const = 0;
    virtual void copyFrom(const FieldBase& other) = 0;
};

class ScalarField : public FieldBase {
public:
    std::vector<Real> data;
    DistributedVector<Real> distributed;

    ScalarField() { type = FieldType::SCALAR; n_components = 1; }
    ScalarField(const std::string& n, PhysicsDomain d)
        : FieldBase(n, FieldType::SCALAR, d, 1) {}

    void resize(Index s) override {
        size = s;
        data.assign(s, 0.0);
    }

    std::shared_ptr<FieldBase> clone() const override {
        auto f = std::make_shared<ScalarField>(*this);
        return f;
    }

    void copyFrom(const FieldBase& other) override {
        const ScalarField* o = dynamic_cast<const ScalarField*>(&other);
        if (o) data = o->data;
    }

    Real& operator[](Index i) { return data[i]; }
    const Real& operator[](Index i) const { return data[i]; }

    Real max() const {
        Real m = -INF;
        for (auto v : data) m = std::max(m, v);
        return m;
    }
    Real min() const {
        Real m = INF;
        for (auto v : data) m = std::min(m, v);
        return m;
    }
    Real normL2() const {
        Real sum = 0;
        for (auto v : data) sum += v * v;
        return std::sqrt(sum);
    }
};

class VectorField : public FieldBase {
public:
    std::vector<Vec3> data;
    int vec_dim = 3;

    VectorField() { type = FieldType::VECTOR3; n_components = 3; }
    VectorField(const std::string& n, PhysicsDomain d, int vd = 3)
        : FieldBase(n, (vd == 2) ? FieldType::VECTOR2 : FieldType::VECTOR3, d, vd), vec_dim(vd) {}

    void resize(Index s) override {
        size = s;
        data.assign(s, Vec3(0.0));
    }

    std::shared_ptr<FieldBase> clone() const override {
        return std::make_shared<VectorField>(*this);
    }

    void copyFrom(const FieldBase& other) override {
        const VectorField* o = dynamic_cast<const VectorField*>(&other);
        if (o) data = o->data;
    }

    Vec3& operator[](Index i) { return data[i]; }
    const Vec3& operator[](Index i) const { return data[i]; }
};

class TensorField : public FieldBase {
public:
    std::vector<SmallMatrix<3>> data;

    TensorField() { type = FieldType::TENSOR2; n_components = 9; }
    TensorField(const std::string& n, PhysicsDomain d)
        : FieldBase(n, FieldType::TENSOR2, d, 9) {}

    void resize(Index s) override {
        size = s;
        data.resize(s);
    }

    std::shared_ptr<FieldBase> clone() const override {
        return std::make_shared<TensorField>(*this);
    }

    void copyFrom(const FieldBase& other) override {
        const TensorField* o = dynamic_cast<const TensorField*>(&other);
        if (o) data = o->data;
    }

    SmallMatrix<3>& operator[](Index i) { return data[i]; }
    const SmallMatrix<3>& operator[](Index i) const { return data[i]; }
};

class FieldManager {
public:
    std::unordered_map<std::string, std::shared_ptr<FieldBase>> fields;

    template <typename T, typename... Args>
    std::shared_ptr<T> createField(Args&&... args) {
        auto f = std::make_shared<T>(std::forward<Args>(args)...);
        fields[f->name] = f;
        return f;
    }

    template <typename T>
    std::shared_ptr<T> getField(const std::string& name) {
        auto it = fields.find(name);
        if (it == fields.end()) return nullptr;
        return std::dynamic_pointer_cast<T>(it->second);
    }

    template <typename T>
    std::shared_ptr<const T> getField(const std::string& name) const {
        auto it = fields.find(name);
        if (it == fields.end()) return nullptr;
        return std::dynamic_pointer_cast<const T>(it->second);
    }

    bool hasField(const std::string& name) const {
        return fields.find(name) != fields.end();
    }

    void removeField(const std::string& name) {
        fields.erase(name);
    }
};

class MaterialProperties {
public:
    Real fluid_density = 1000.0;
    Real fluid_viscosity = 1e-3;
    Real fluid_thermal_conductivity = 0.6;
    Real fluid_specific_heat = 4186.0;

    Real structural_density = 7800.0;
    Real structural_youngs_modulus = 2.1e11;
    Real structural_poisson_ratio = 0.3;
    Real structural_thermal_conductivity = 50.0;
    Real structural_specific_heat = 450.0;
    Real structural_thermal_expansion = 1.2e-5;

    Real thermal_diffusivity_fluid = 1.43e-7;
    Real thermal_diffusivity_solid = 1.4e-5;

    Real lame_lambda() const {
        Real nu = structural_poisson_ratio;
        Real E = structural_youngs_modulus;
        return E * nu / ((1 + nu) * (1 - 2 * nu));
    }
    Real lame_mu() const {
        return structural_youngs_modulus / (2 * (1 + structural_poisson_ratio));
    }
};

struct BCValue {
    enum Type { DIRICHLET, NEUMANN, ROBIN } type = DIRICHLET;
    Real value = 0;
    Real robin_alpha = 0;
    std::function<Real(const Vec3&, Real)> spatial_func;
    std::function<Vec3(const Vec3&, Real)> spatial_func_vec;
};

class BoundaryConditions {
public:
    std::unordered_map<std::string, BCValue> bc_map;

    void setDirichlet(const std::string& name, Real value) {
        bc_map[name] = BCValue{BCValue::DIRICHLET, value};
    }
    void setNeumann(const std::string& name, Real value) {
        bc_map[name] = BCValue{BCValue::NEUMANN, value};
    }
    void setDirichletVec(const std::string& name, const Vec3& value) {
        BCValue bc{BCValue::DIRICHLET, 0};
        bc.spatial_func_vec = [value](const Vec3&, Real) { return value; };
        bc_map[name] = bc;
    }
};

} // namespace mpc
