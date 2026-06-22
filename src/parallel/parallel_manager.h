#pragma once

#include "types.h"
#include "fields.h"
#include "mesh.h"

#ifdef ENABLE_MPI
#include <mpi.h>
#endif

namespace mpc {

struct MPIComm {
#ifdef ENABLE_MPI
    MPI_Comm comm = MPI_COMM_WORLD;
#endif
    int rank = 0;
    int size = 1;
    bool initialized = false;
    bool finalize_on_exit = true;

    MPIComm() = default;

    void init(int* argc, char*** argv) {
#ifdef ENABLE_MPI
        int provided;
        MPI_Init_thread(argc, argv, MPI_THREAD_MULTIPLE, &provided);
        MPI_Comm_rank(comm, &rank);
        MPI_Comm_size(comm, &size);
#else
        rank = 0;
        size = 1;
#endif
        initialized = true;
    }

    void finalize() {
#ifdef ENABLE_MPI
        if (initialized && finalize_on_exit) {
            MPI_Finalize();
            initialized = false;
        }
#endif
    }

    void barrier() {
#ifdef ENABLE_MPI
        MPI_Barrier(comm);
#endif
    }

    Real sumReduce(Real local_val) const {
#ifdef ENABLE_MPI
        Real global_val;
        MPI_Allreduce(&local_val, &global_val, 1, MPI_DOUBLE, MPI_SUM, comm);
        return global_val;
#else
        return local_val;
#endif
    }

    Real maxReduce(Real local_val) const {
#ifdef ENABLE_MPI
        Real global_val;
        MPI_Allreduce(&local_val, &global_val, 1, MPI_DOUBLE, MPI_MAX, comm);
        return global_val;
#else
        return local_val;
#endif
    }

    Real minReduce(Real local_val) const {
#ifdef ENABLE_MPI
        Real global_val;
        MPI_Allreduce(&local_val, &global_val, 1, MPI_DOUBLE, MPI_MIN, comm);
        return global_val;
#else
        return local_val;
#endif
    }

    void allGatherV(const std::vector<Real>& send, std::vector<Real>& recv,
                    const std::vector<int>& recvcounts, const std::vector<int>& displs) const {
#ifdef ENABLE_MPI
        recv.resize(std::accumulate(recvcounts.begin(), recvcounts.end(), 0));
        MPI_Allgatherv(send.data(), static_cast<int>(send.size()), MPI_DOUBLE,
                       recv.data(), recvcounts.data(), displs.data(), MPI_DOUBLE, comm);
#endif
    }

    void allToAllV(const std::vector<Real>& send, std::vector<Real>& recv,
                   const std::vector<int>& sendcounts, const std::vector<int>& senddispls,
                   const std::vector<int>& recvcounts, const std::vector<int>& recvdispls) const {
#ifdef ENABLE_MPI
        recv.resize(std::accumulate(recvcounts.begin(), recvcounts.end(), 0));
        MPI_Alltoallv(send.data(), sendcounts.data(), senddispls.data(), MPI_DOUBLE,
                      recv.data(), recvcounts.data(), recvdispls.data(), MPI_DOUBLE, comm);
#else
        recv = send;
#endif
    }

    void broadcast(std::vector<Real>& data, int root) const {
#ifdef ENABLE_MPI
        MPI_Bcast(data.data(), static_cast<int>(data.size()), MPI_DOUBLE, root, comm);
#endif
    }

    void broadcast(std::vector<Index>& data, int root) const {
#ifdef ENABLE_MPI
        MPI_Bcast(data.data(), static_cast<int>(data.size()), MPI_LONG_LONG, root, comm);
#endif
    }

    void broadcast(std::vector<int>& data, int root) const {
#ifdef ENABLE_MPI
        MPI_Bcast(data.data(), static_cast<int>(data.size()), MPI_INT, root, comm);
#endif
    }
};

struct GhostExchangeInfo {
    std::vector<Index> ghost_global_ids;
    std::vector<int> ghost_owner_ranks;
    std::unordered_map<int, std::vector<Index>> send_map;
    std::unordered_map<int, std::vector<Index>> recv_map;
    std::vector<int> send_counts;
    std::vector<int> send_displs;
    std::vector<int> recv_counts;
    std::vector<int> recv_displs;
};

class ParallelManager {
public:
    MPIComm mpi;
    GhostExchangeInfo ghost_info;
    bool has_ghosts = false;

    void init(int* argc, char*** argv) {
        mpi.init(argc, argv);
    }

    void finalize() {
        mpi.finalize();
    }

    void setupGhostExchange(const Mesh<3>& mesh) {
        ghost_info = GhostExchangeInfo{};
        for (Index i = 0; i < static_cast<Index>(mesh.nodes.size()); ++i) {
            const auto& n = mesh.nodes[i];
            if (n.is_ghost) {
                ghost_info.ghost_global_ids.push_back(n.global_id);
                ghost_info.ghost_owner_ranks.push_back(n.owner_rank);
                ghost_info.recv_map[n.owner_rank].push_back(i);
            }
        }

        std::unordered_map<int, std::set<Index>> recv_set;
        for (auto& kv : ghost_info.recv_map) {
            recv_set[kv.first] = std::set<Index>(kv.second.begin(), kv.second.end());
        }

        ghost_info.send_counts.assign(mpi.size, 0);
        ghost_info.recv_counts.assign(mpi.size, 0);
        for (int r = 0; r < mpi.size; ++r) {
            if (ghost_info.recv_map.count(r)) {
                ghost_info.recv_counts[r] = static_cast<int>(ghost_info.recv_map[r].size());
            }
        }

#ifdef ENABLE_MPI
        MPI_Alltoall(ghost_info.recv_counts.data(), 1, MPI_INT,
                     ghost_info.send_counts.data(), 1, MPI_INT, mpi.comm);
#endif

        ghost_info.send_displs.assign(mpi.size, 0);
        ghost_info.recv_displs.assign(mpi.size, 0);
        for (int r = 1; r < mpi.size; ++r) {
            ghost_info.send_displs[r] = ghost_info.send_displs[r-1] + ghost_info.send_counts[r-1];
            ghost_info.recv_displs[r] = ghost_info.recv_displs[r-1] + ghost_info.recv_counts[r-1];
        }
        has_ghosts = !ghost_info.ghost_global_ids.empty();
    }

    void exchangeScalarField(ScalarField& field, Index local_field_size) {
        if (!has_ghosts) return;

        std::vector<Real> send_buf, recv_buf;
        std::vector<int> send_counts = ghost_info.send_counts;
        std::vector<int> recv_counts = ghost_info.recv_counts;
        std::vector<int> send_displs = ghost_info.send_displs;
        std::vector<int> recv_displs = ghost_info.recv_displs;

        int total_send = std::accumulate(send_counts.begin(), send_counts.end(), 0);
        send_buf.resize(total_send, 0.0);

        for (int r = 0; r < mpi.size; ++r) {
            for (int i = 0; i < send_counts[r]; ++i) {
                Index idx = send_displs[r] + i;
                if (idx < static_cast<Index>(field.data.size())) {
                    send_buf[idx] = field.data[idx];
                }
            }
        }

        mpi.allToAllV(send_buf, recv_buf, send_counts, send_displs, recv_counts, recv_displs);

        for (int r = 0; r < mpi.size; ++r) {
            auto& recv_list = ghost_info.recv_map[r];
            for (size_t i = 0; i < recv_list.size() && i < static_cast<size_t>(recv_counts[r]); ++i) {
                Index lid = recv_list[i];
                if (lid < static_cast<Index>(field.data.size())) {
                    field.data[lid] = recv_buf[recv_displs[r] + i];
                }
            }
        }
    }

    void exchangeVectorField(VectorField& field, Index local_field_size, int vec_dim = 3) {
        if (!has_ghosts) return;

        std::vector<Real> send_buf, recv_buf;
        std::vector<int> send_counts(mpi.size), recv_counts(mpi.size);
        std::vector<int> send_displs(mpi.size, 0), recv_displs(mpi.size, 0);

        for (int r = 0; r < mpi.size; ++r) {
            send_counts[r] = ghost_info.send_counts[r] * vec_dim;
            recv_counts[r] = ghost_info.recv_counts[r] * vec_dim;
        }
        for (int r = 1; r < mpi.size; ++r) {
            send_displs[r] = send_displs[r-1] + send_counts[r-1];
            recv_displs[r] = recv_displs[r-1] + recv_counts[r-1];
        }

        int total_send = std::accumulate(send_counts.begin(), send_counts.end(), 0);
        send_buf.resize(total_send, 0.0);

        for (int r = 0; r < mpi.size; ++r) {
            for (int i = 0; i < ghost_info.send_counts[r]; ++i) {
                for (int d = 0; d < vec_dim; ++d) {
                    Index idx = send_displs[r] + i * vec_dim + d;
                    Index lid = ghost_info.send_displs[r] + i;
                    if (lid < static_cast<Index>(field.data.size())) {
                        send_buf[idx] = field.data[lid][d];
                    }
                }
            }
        }

        mpi.allToAllV(send_buf, recv_buf, send_counts, send_displs, recv_counts, recv_displs);

        for (int r = 0; r < mpi.size; ++r) {
            auto& recv_list = ghost_info.recv_map[r];
            for (size_t i = 0; i < recv_list.size() && i < static_cast<size_t>(ghost_info.recv_counts[r]); ++i) {
                Index lid = recv_list[i];
                if (lid < static_cast<Index>(field.data.size())) {
                    for (int d = 0; d < vec_dim; ++d) {
                        field.data[lid][d] = recv_buf[recv_displs[r] + i * vec_dim + d];
                    }
                }
            }
        }
    }
};

} // namespace mpc
