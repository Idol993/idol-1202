#pragma once

#include "types.h"
#include "mesh.h"
#include "fields.h"
#include "parallel_manager.h"

namespace mpc {

struct LoadBalancerConfig {
    Real imbalance_tolerance = 0.1;
    Real repartition_threshold = 0.2;
    Real cell_weight_fluid = 1.0;
    Real cell_weight_structural = 2.5;
    Real cell_weight_thermal = 1.5;
    Real cell_weight_interface = 3.0;
    int migration_batch_size = 1000;
    bool use_parmetis = true;
    int graph_ubvec = 105;
    int refine_strategy = 1;
};

struct GraphData {
    std::vector<int> xadj;
    std::vector<int> adjncy;
    std::vector<int> vtxdist;
    std::vector<int> vwgt;
    std::vector<int> adjwgt;
    std::vector<int> part;
    int n_vertices = 0;
    int n_edges = 0;
};

class LoadBalancer {
public:
    LoadBalancerConfig config;
    ParallelManager* parallel = nullptr;
    GraphData current_graph;
    std::vector<int> current_partition;
    int repartition_count = 0;
    Real last_imbalance = 0;

    LoadBalancer() = default;

    void setParallelManager(ParallelManager* p) { parallel = p; }

    Real computeLoadImbalance(const Mesh<3>& mesh) {
        Real local_work = 0;
        Index nelem = static_cast<Index>(mesh.elements.size());

        for (Index i = 0; i < nelem; ++i) {
            const auto& elem = mesh.elements[i];
            if (!elem.is_active) continue;
            Real w = 1.0;
            switch (elem.domain) {
                case PhysicsDomain::FLUID: w = config.cell_weight_fluid; break;
                case PhysicsDomain::STRUCTURAL: w = config.cell_weight_structural; break;
                case PhysicsDomain::THERMAL: w = config.cell_weight_thermal; break;
                case PhysicsDomain::COUPLING_INTERFACE: w = config.cell_weight_interface; break;
            }
            w *= std::pow(2.0, elem.level);
            local_work += w;
        }

        Real global_total = local_work;
        Real global_max = local_work;
        Real global_min = local_work;
        int np = 1;

        if (parallel) {
            global_total = parallel->mpi.sumReduce(local_work);
            global_max = parallel->mpi.maxReduce(local_work);
            global_min = parallel->mpi.minReduce(local_work);
            np = parallel->mpi.size;
        }

        Real ideal = global_total / std::max(1, np);
        Real imbalance = (ideal > EPS) ? (global_max - ideal) / ideal : 0;
        last_imbalance = imbalance;
        return imbalance;
    }

    bool needsRepartitioning(const Mesh<3>& mesh) {
        Real imb = computeLoadImbalance(mesh);
        return imb > config.repartition_threshold;
    }

    void buildDualGraph(const Mesh<3>& mesh, GraphData& graph) {
        int rank = parallel ? parallel->mpi.rank : 0;
        int size = parallel ? parallel->mpi.size : 1;

        std::vector<Index> local_active;
        for (Index i = 0; i < static_cast<Index>(mesh.elements.size()); ++i) {
            const auto& elem = mesh.elements[i];
            if (elem.is_active && elem.owner_rank == rank) {
                local_active.push_back(i);
            }
        }

        int n_local = static_cast<int>(local_active.size());
        std::vector<Index> local_to_global(n_local);
        for (int i = 0; i < n_local; ++i) {
            local_to_global[i] = mesh.elements[local_active[i]].global_id;
        }

        graph.vtxdist.assign(size + 1, 0);
        if (parallel) {
            std::vector<int> local_counts(size, 0);
            local_counts[rank] = n_local;
            parallel->mpi.allGatherV(
                std::vector<Real>(local_counts.begin(), local_counts.end()),
                std::vector<Real>(),
                std::vector<int>(size, 1),
                std::vector<int>(size, 0)
            );

            std::vector<int> all_counts(size, n_local);
#ifdef ENABLE_MPI
            MPI_Allgather(&n_local, 1, MPI_INT, all_counts.data(), 1, MPI_INT, parallel->mpi.comm);
#endif
            graph.vtxdist[0] = 0;
            for (int r = 0; r < size; ++r) {
                graph.vtxdist[r + 1] = graph.vtxdist[r] + all_counts[r];
            }
        } else {
            graph.vtxdist[0] = 0;
            graph.vtxdist[1] = n_local;
        }

        graph.n_vertices = n_local;
        graph.vwgt.assign(n_local, 0);
        graph.xadj.assign(n_local + 1, 0);

        std::vector<std::vector<int>> adj_list(n_local);
        for (int li = 0; li < n_local; ++li) {
            Index eid = local_active[li];
            const auto& elem = mesh.elements[eid];

            Real w = 1.0;
            switch (elem.domain) {
                case PhysicsDomain::FLUID: w = config.cell_weight_fluid; break;
                case PhysicsDomain::STRUCTURAL: w = config.cell_weight_structural; break;
                case PhysicsDomain::THERMAL: w = config.cell_weight_thermal; break;
                case PhysicsDomain::COUPLING_INTERFACE: w = config.cell_weight_interface; break;
            }
            w *= std::pow(2.0, elem.level);
            graph.vwgt[li] = static_cast<int>(std::max(1.0, w));

            for (auto nid : elem.neighbor_ids) {
                if (nid == INVALID_ID || !mesh.elements[nid].is_active) continue;

                Index neighbor_global = mesh.elements[nid].global_id;
                int neighbor_local = -1;
                auto it = std::find(local_to_global.begin(), local_to_global.end(), neighbor_global);
                if (it != local_to_global.end()) {
                    neighbor_local = static_cast<int>(it - local_to_global.begin());
                } else {
                    neighbor_local = static_cast<int>(graph.vtxdist[mesh.elements[nid].owner_rank])
                        + neighbor_global;
                }

                if (neighbor_local >= 0) {
                    adj_list[li].push_back(neighbor_local);
                }
            }

            std::sort(adj_list[li].begin(), adj_list[li].end());
            adj_list[li].erase(std::unique(adj_list[li].begin(), adj_list[li].end()), adj_list[li].end());
            graph.xadj[li + 1] = graph.xadj[li] + static_cast<int>(adj_list[li].size());
        }

        graph.n_edges = graph.xadj.back();
        graph.adjncy.reserve(graph.n_edges);
        graph.adjwgt.reserve(graph.n_edges);

        for (int li = 0; li < n_local; ++li) {
            for (int adj : adj_list[li]) {
                graph.adjncy.push_back(adj);
                graph.adjwgt.push_back(1);
            }
        }
    }

    void runGraphPartitioning(GraphData& graph) {
        if (!parallel || !parallel->mpi.size || parallel->mpi.size == 1) {
            graph.part.assign(graph.n_vertices, 0);
            return;
        }

        if (config.use_parmetis) {
            runParMETIS(graph);
        } else {
            runGreedyPartitioning(graph);
        }
    }

    void runParMETIS(GraphData& graph) {
#ifdef ENABLE_MPI
        int rank = parallel->mpi.rank;
        int size = parallel->mpi.size;
        int ncon = 1;
        int nparts = size;
        Real itr = 1000.0;
        std::vector<Real> tpwgts(nparts * ncon, 1.0 / nparts);
        std::vector<Real> ubvec(ncon, config.graph_ubvec / 100.0);
        int options[3] = {1, config.refine_strategy, 15};
        int edgecut = 0;

        graph.part.assign(graph.n_vertices, 0);

#ifdef USE_PARMETIS
        int wgtflag = 3;
        int numflag = 0;
        ParMETIS_V3_PartKway(
            graph.vtxdist.data(), graph.xadj.data(), graph.adjncy.data(),
            graph.vwgt.data(), graph.adjwgt.data(), &wgtflag, &numflag,
            &ncon, &nparts, tpwgts.data(), ubvec.data(), options,
            &edgecut, graph.part.data(), &parallel->mpi.comm
        );
#else
        runGreedyPartitioning(graph);
#endif
#else
        graph.part.assign(graph.n_vertices, 0);
#endif
    }

    void runGreedyPartitioning(GraphData& graph) {
        int rank = parallel ? parallel->mpi.rank : 0;
        int size = parallel ? parallel->mpi.size : 1;

        graph.part.assign(graph.n_vertices, rank);

        if (size <= 1) return;

        std::vector<Real> proc_loads(size, 0);
        Real ideal_load = 0;
        for (int v = 0; v < graph.n_vertices; ++v) {
            ideal_load += graph.vwgt[v];
        }
        if (parallel) ideal_load = parallel->mpi.sumReduce(ideal_load) / size;

        for (int v = 0; v < graph.n_vertices; ++v) {
            int best_part = graph.part[v];
            Real best_gain = 0;

            for (int p = 0; p < size; ++p) {
                if (p == graph.part[v]) continue;

                Real gain = 0;
                for (int e = graph.xadj[v]; e < graph.xadj[v + 1]; ++e) {
                    int adj = graph.adjncy[e];
                    int adj_part = (adj < graph.n_vertices) ? graph.part[adj] :
                        static_cast<int>(adj / std::max(1, graph.n_vertices / size + 1));
                    if (adj_part == p) gain -= graph.adjwgt[e];
                    else if (adj_part == graph.part[v]) gain += graph.adjwgt[e];
                }

                Real load_diff = proc_loads[p] + graph.vwgt[v] - ideal_load;
                gain -= 0.1 * std::abs(load_diff);

                if (gain > best_gain) {
                    best_gain = gain;
                    best_part = p;
                }
            }

            proc_loads[graph.part[v]] -= graph.vwgt[v];
            graph.part[v] = best_part;
            proc_loads[best_part] += graph.vwgt[v];
        }
    }

    void migrateData(Mesh<3>& mesh, FieldManager& fields, const GraphData& graph,
                     std::vector<Index>& active_local_ids) {
        int rank = parallel ? parallel->mpi.rank : 0;
        int size = parallel ? parallel->mpi.size : 1;

        if (size <= 1) return;

        std::vector<int> send_counts(size, 0);
        std::vector<std::vector<Index>> send_ids(size);

        for (size_t li = 0; li < active_local_ids.size() && li < graph.part.size(); ++li) {
            int target = graph.part[li];
            if (target != rank) {
                send_counts[target]++;
                send_ids[target].push_back(active_local_ids[li]);
            }
        }

        std::vector<int> recv_counts(size, 0);
#ifdef ENABLE_MPI
        if (parallel) {
            MPI_Alltoall(send_counts.data(), 1, MPI_INT, recv_counts.data(), 1, MPI_INT, parallel->mpi.comm);
        }
#endif

        std::vector<int> send_displs(size + 1, 0), recv_displs(size + 1, 0);
        for (int r = 0; r < size; ++r) {
            send_displs[r + 1] = send_displs[r] + send_counts[r];
            recv_displs[r + 1] = recv_displs[r] + recv_counts[r];
        }

        int total_recv = recv_displs[size];
        migrateElements(mesh, fields, send_ids, recv_counts, recv_displs, graph, active_local_ids);

        repartition_count++;
    }

    void migrateElements(Mesh<3>& mesh, FieldManager& fields,
                         const std::vector<std::vector<Index>>& send_ids,
                         const std::vector<int>& recv_counts,
                         const std::vector<int>& recv_displs,
                         const GraphData& graph,
                         std::vector<Index>& active_local_ids) {
        int rank = parallel ? parallel->mpi.rank : 0;
        int size = parallel ? parallel->mpi.size : 1;

        Index nelem = static_cast<Index>(mesh.elements.size());
        Index nnodes = static_cast<Index>(mesh.nodes.size());

        std::vector<std::vector<char>> send_buffers(size);
        for (int r = 0; r < size; ++r) {
            if (r == rank) continue;
            std::ostringstream oss;
            for (auto eid : send_ids[r]) {
                if (eid >= nelem) continue;
                const auto& elem = mesh.elements[eid];
                int nn = static_cast<int>(elem.node_ids.size());
                oss.write(reinterpret_cast<const char*>(&elem.global_id), sizeof(Index));
                oss.write(reinterpret_cast<const char*>(&nn), sizeof(int));
                for (auto nid : elem.node_ids) {
                    oss.write(reinterpret_cast<const char*>(&mesh.nodes[nid].global_id), sizeof(Index));
                    for (int d = 0; d < 3; ++d) {
                        oss.write(reinterpret_cast<const char*>(&mesh.nodes[nid].coords[d]), sizeof(Real));
                    }
                }
                int domain_i = static_cast<int>(elem.domain);
                oss.write(reinterpret_cast<const char*>(&domain_i), sizeof(int));
                oss.write(reinterpret_cast<const char*>(&elem.level), sizeof(int));
                oss.write(reinterpret_cast<const char*>(&elem.volume), sizeof(Real));
                for (int d = 0; d < 3; ++d) {
                    oss.write(reinterpret_cast<const char*>(&elem.centroid[d]), sizeof(Real));
                }

                for (auto& kv : fields.fields) {
                    auto sf = std::dynamic_pointer_cast<ScalarField>(kv.second);
                    if (sf && eid < sf->size) {
                        Real v = (*sf)[eid];
                        oss.write(reinterpret_cast<const char*>(&v), sizeof(Real));
                    }
                    auto vf = std::dynamic_pointer_cast<VectorField>(kv.second);
                    if (vf && eid < vf->size) {
                        for (int d = 0; d < 3; ++d) {
                            Real v = (*vf)[eid][d];
                            oss.write(reinterpret_cast<const char*>(&v), sizeof(Real));
                        }
                    }
                }
            }
            std::string s = oss.str();
            send_buffers[r] = std::vector<char>(s.begin(), s.end());
        }

        std::vector<int> send_sizes(size), recv_sizes(size);
        for (int r = 0; r < size; ++r) send_sizes[r] = static_cast<int>(send_buffers[r].size());
#ifdef ENABLE_MPI
        if (parallel) {
            MPI_Alltoall(send_sizes.data(), 1, MPI_INT, recv_sizes.data(), 1, MPI_INT, parallel->mpi.comm);
        }
#endif

        std::vector<int> sdisp(size + 1, 0), rdisp(size + 1, 0);
        for (int r = 0; r < size; ++r) {
            sdisp[r + 1] = sdisp[r] + send_sizes[r];
            rdisp[r + 1] = rdisp[r] + recv_sizes[r];
        }

        std::vector<char> all_send(sdisp[size]);
        for (int r = 0; r < size; ++r) {
            std::copy(send_buffers[r].begin(), send_buffers[r].end(), all_send.begin() + sdisp[r]);
        }

        std::vector<char> all_recv(rdisp[size]);
#ifdef ENABLE_MPI
        if (parallel) {
            MPI_Alltoallv(all_send.data(), send_sizes.data(), sdisp.data(), MPI_CHAR,
                          all_recv.data(), recv_sizes.data(), rdisp.data(), MPI_CHAR,
                          parallel->mpi.comm);
        }
#endif

        for (int r = 0; r < size; ++r) {
            if (r == rank || recv_sizes[r] == 0) continue;
            std::istringstream iss(std::string(all_recv.begin() + rdisp[r],
                                               all_recv.begin() + rdisp[r] + recv_sizes[r]));
            while (iss.peek() != EOF) {
                Element elem;
                elem.type = ElementType::HEXAHEDRON;
                int domain_i, nn;
                iss.read(reinterpret_cast<char*>(&elem.global_id), sizeof(Index));
                iss.read(reinterpret_cast<char*>(&nn), sizeof(int));
                elem.node_ids.resize(nn);
                for (int i = 0; i < nn; ++i) {
                    Index ng;
                    Vec3 coords;
                    iss.read(reinterpret_cast<char*>(&ng), sizeof(Index));
                    for (int d = 0; d < 3; ++d) {
                        iss.read(reinterpret_cast<char*>(&coords[d]), sizeof(Real));
                    }
                    Node node;
                    node.coords = coords;
                    node.global_id = ng;
                    node.owner_rank = rank;
                    auto it = mesh.node_global_to_local.find(ng);
                    if (it != mesh.node_global_to_local.end()) {
                        elem.node_ids[i] = it->second;
                    } else {
                        Index nlid = mesh.addNode(node);
                        elem.node_ids[i] = nlid;
                    }
                }
                iss.read(reinterpret_cast<char*>(&domain_i), sizeof(int));
                elem.domain = static_cast<PhysicsDomain>(domain_i);
                iss.read(reinterpret_cast<char*>(&elem.level), sizeof(int));
                iss.read(reinterpret_cast<char*>(&elem.volume), sizeof(Real));
                for (int d = 0; d < 3; ++d) {
                    iss.read(reinterpret_cast<char*>(&elem.centroid[d]), sizeof(Real));
                }
                elem.is_active = true;
                elem.is_leaf = true;
                elem.owner_rank = rank;

                for (auto& kv : fields.fields) {
                    auto sf = std::dynamic_pointer_cast<ScalarField>(kv.second);
                    if (sf) {
                        Real v;
                        iss.read(reinterpret_cast<char*>(&v), sizeof(Real));
                        while (sf->size <= mesh.elements.size()) sf->data.push_back(0);
                        if (sf->size > 0) (*sf)[sf->size - 1] = v;
                    }
                    auto vf = std::dynamic_pointer_cast<VectorField>(kv.second);
                    if (vf) {
                        Vec3 v;
                        for (int d = 0; d < 3; ++d) {
                            iss.read(reinterpret_cast<char*>(&v[d]), sizeof(Real));
                        }
                        while (vf->size <= mesh.elements.size()) vf->data.push_back(Vec3(0.0));
                        if (vf->size > 0) (*vf)[vf->size - 1] = v;
                    }
                }

                mesh.addElement(elem);
            }
        }

        rebuildElementConnectivity(mesh);
    }

    void rebuildElementConnectivity(Mesh<3>& mesh) {
        Index nelem = static_cast<Index>(mesh.elements.size());
        for (Index i = 0; i < nelem; ++i) {
            auto& elem = mesh.elements[i];
            if (!elem.is_active) continue;
            elem.neighbor_ids.clear();

            for (Index j = 0; j < nelem; ++j) {
                if (i == j || !mesh.elements[j].is_active) continue;
                const auto& other = mesh.elements[j];

                int shared = 0;
                for (auto n1 : elem.node_ids) {
                    for (auto n2 : other.node_ids) {
                        if (n1 == n2 || mesh.nodes[n1].global_id == mesh.nodes[n2].global_id) {
                            shared++;
                            break;
                        }
                    }
                }
                int min_shared = (elem.type == ElementType::HEXAHEDRON) ? 4 : 3;
                if (shared >= min_shared) {
                    elem.neighbor_ids.push_back(j);
                }
            }
        }
    }

    int repartition(Mesh<3>& mesh, FieldManager& fields) {
        if (!parallel || parallel->mpi.size <= 1) return 0;

        GraphData graph;
        std::vector<Index> active_local;
        int rank = parallel->mpi.rank;

        for (Index i = 0; i < static_cast<Index>(mesh.elements.size()); ++i) {
            if (mesh.elements[i].is_active && mesh.elements[i].owner_rank == rank) {
                active_local.push_back(i);
            }
        }

        buildDualGraph(mesh, graph);
        runGraphPartitioning(graph);
        migrateData(mesh, fields, graph, active_local);

        current_graph = graph;
        current_partition = graph.part;
        return repartition_count;
    }

    void migrateFieldDataForAMR(Mesh<3>& mesh, FieldManager& fields,
                                const std::vector<Index>& refined_elems,
                                const std::vector<Index>& coarsened_elems) {
        for (auto& kv : fields.fields) {
            Index old_size = kv.second->size;
            Index new_size = static_cast<Index>(mesh.elements.size());
            if (new_size > old_size) kv.second->resize(new_size);
        }
    }
};

} // namespace mpc
