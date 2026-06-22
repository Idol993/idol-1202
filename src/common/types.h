#pragma once

#include <vector>
#include <array>
#include <string>
#include <memory>
#include <unordered_map>
#include <functional>
#include <cstdint>
#include <cmath>
#include <iostream>
#include <fstream>
#include <sstream>
#include <algorithm>
#include <numeric>
#include <limits>
#include <stdexcept>
#include <cassert>
#include <map>
#include <set>
#include <queue>
#include <tuple>

namespace mpc {

using Real = double;
using Index = std::int64_t;
using LocalIndex = std::int32_t;

constexpr Real EPS = 1e-12;
constexpr Real INF = std::numeric_limits<Real>::infinity();
constexpr Index INVALID_ID = -1;

enum class FieldType {
    SCALAR,
    VECTOR2,
    VECTOR3,
    TENSOR2,
    TENSOR4
};

enum class PhysicsDomain {
    FLUID,
    STRUCTURAL,
    THERMAL,
    COUPLING_INTERFACE
};

enum class RefinementState {
    UNCHANGED,
    REFINED,
    COARSENED
};

template <int Dim>
struct Vec {
    std::array<Real, Dim> data{};

    Vec() = default;
    Vec(std::initializer_list<Real> list) {
        std::copy_n(list.begin(), std::min(static_cast<size_t>(Dim), list.size()), data.begin());
    }
    explicit Vec(Real v) { data.fill(v); }

    Real& operator[](int i) { return data[i]; }
    const Real& operator[](int i) const { return data[i]; }

    Vec operator+(const Vec& other) const {
        Vec r;
        for (int i = 0; i < Dim; ++i) r[i] = data[i] + other[i];
        return r;
    }
    Vec operator-(const Vec& other) const {
        Vec r;
        for (int i = 0; i < Dim; ++i) r[i] = data[i] - other[i];
        return r;
    }
    Vec operator*(Real s) const {
        Vec r;
        for (int i = 0; i < Dim; ++i) r[i] = data[i] * s;
        return r;
    }
    Vec operator/(Real s) const {
        Vec r;
        for (int i = 0; i < Dim; ++i) r[i] = data[i] / s;
        return r;
    }
    Vec& operator+=(const Vec& other) {
        for (int i = 0; i < Dim; ++i) data[i] += other[i];
        return *this;
    }
    Vec& operator-=(const Vec& other) {
        for (int i = 0; i < Dim; ++i) data[i] -= other[i];
        return *this;
    }
    Vec& operator*=(Real s) {
        for (int i = 0; i < Dim; ++i) data[i] *= s;
        return *this;
    }

    Real dot(const Vec& other) const {
        Real sum = 0;
        for (int i = 0; i < Dim; ++i) sum += data[i] * other[i];
        return sum;
    }
    Real norm() const { return std::sqrt(dot(*this)); }
    Real normSquared() const { return dot(*this); }
};

template <int Dim>
Vec<Dim> operator*(Real s, const Vec<Dim>& v) { return v * s; }

using Vec2 = Vec<2>;
using Vec3 = Vec<3>;

template <int N>
struct SmallMatrix {
    std::array<std::array<Real, N>, N> data{};

    SmallMatrix() = default;

    std::array<Real, N>& operator[](int i) { return data[i]; }
    const std::array<Real, N>& operator[](int i) const { return data[i]; }

    Vec<N> operator*(const Vec<N>& v) const {
        Vec<N> r;
        for (int i = 0; i < N; ++i) {
            Real sum = 0;
            for (int j = 0; j < N; ++j) sum += data[i][j] * v[j];
            r[i] = sum;
        }
        return r;
    }

    SmallMatrix operator+(const SmallMatrix& other) const {
        SmallMatrix r;
        for (int i = 0; i < N; ++i)
            for (int j = 0; j < N; ++j)
                r[i][j] = data[i][j] + other[i][j];
        return r;
    }

    SmallMatrix operator*(Real s) const {
        SmallMatrix r;
        for (int i = 0; i < N; ++i)
            for (int j = 0; j < N; ++j)
                r[i][j] = data[i][j] * s;
        return r;
    }
};

template <typename T>
class DistributedVector {
public:
    std::vector<T> local_data;
    Index global_size = 0;
    Index local_start = 0;
    Index local_end = 0;

    T& operator[](Index i) { return local_data[i - local_start]; }
    const T& operator[](Index i) const { return local_data[i - local_start]; }
    Index localSize() const { return local_end - local_start; }
};

} // namespace mpc
