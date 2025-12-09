import cProfile
from unittest import TestCase
from matplotlib.cbook import safe_first_element
import NetworkToolkit as nt
import numpy as np
from NetworkToolkit.Routing.Tools import k_shortest_paths
import networkx as nx
import time
import cProfile

class TestHeuristics(TestCase):
    def test_edge_disjoint_routing(self):
        graph = nt.Database.read_topology_dataset_list("Topology_Data", "test-ILP", find_dic={}, max_count=150)[142][0]
        print("nodes: {}".format(len(graph)))
        network = nt.Network.OpticalNetwork(graph)
        # connection_requests = network.demand.create_uniform_connection_requests(1)
        connection_requests = np.zeros((len(graph),len(graph)))
        connection_requests[0][1] = 1
        connection_requests[1][0] = 1
        print("connection requests: \n{}".format(connection_requests))


        network.rwa.edge_disjoint_routing(graph, connection_requests, T=250)
    def test_FF(self):
        graph = nx.Graph()
        nodes = [1,2,3,4]
        edges = [(1,2), (2,3), (3,4), (4,1)]
        graph.add_nodes_from(nodes)
        graph.add_edges_from(edges)

        heuristic = nt.Routing.Heuristics.Heuristics(graph, 10, 32*1e9)
        rwa = {0:[[1,2,3]], 1:[[2,3,4]], 2:[[3,2,1]], 3:[[2,3,4]], 4:[]}
        W = np.zeros((len(list(graph.edges)), heuristic.channels))
        for key in rwa:
            for path in rwa[key]:
                W = heuristic.add_wavelength_path_to_W(graph, W, path, key)
        new_path = [3,2,1]
        FF = heuristic.FF_return(heuristic.graph, heuristic.channels, W, new_path)
        print("FF: {}".format(FF))
        self.assertEqual(FF, 2)

    def test_k_sp_ff(self):
        graph = nx.Graph()
        nodes = [1, 2, 3, 4]
        edges = [(1, 2), (2, 3), (3, 4), (4, 1)]
        graph.add_nodes_from(nodes)
        graph.add_edges_from(edges)
        traffic_matrix = np.ones((len(graph), len(graph)))*50
        # conn_pairs = []
        # for i in range(len(graph)):
        #     for j in range(len(graph)):
        #         if j > i:
        #             conn_pairs += [[i+1, j+1]]*int(traffic_matrix[i,j])
        # # conn_pairs = [[[i+1, j+1]]*int(traffic_matrix[i,j]) for i in range(len(graph)) for j in range(len(graph)) if j > i]
        network = nt.Network.OpticalNetwork(graph, routing_func="kSP-FF")
        start = time.perf_counter()
        rwa = network.route(traffic_matrix, e=10, k=10)
        end = time.perf_counter()
        print("time: {}s".format(end-start))
        print(rwa)

    def test_ksp_ff_multicore(self):
        graph = nx.Graph()
        nodes = [1, 2, 3, 4]
        edges = [(1, 2), (2, 3), (3, 4), (4, 1)]
        graph.add_nodes_from(nodes)
        graph.add_edges_from(edges)
        traffic_matrix = np.ones((len(graph), len(graph))) * 20
        XT_matrix = [[0, 1, 2, 3],
                     [1, 0, 2, 3],
                     [2, 2, 0, 3],
                     [3, 3, 3, 0]]
        network = nt.Network.OpticalNetwork(graph, routing_func="kSP-FF-multicore")
        start = time.perf_counter()
        rwa = network.route(traffic_matrix, e=10, k=10, cores=4, cross_talk_matrix=XT_matrix)
        end = time.perf_counter()
        print("time: {}s".format(end - start))
        print(rwa)

    def test_ksp_ff_multicore_er(self):
        graph = nx.erdos_renyi_graph(35, p=0.6)
        nx.convert_node_labels_to_integers(graph, first_label=1)
        traffic_matrix = np.ones((len(graph), len(graph))) * 10
        XT_matrix = np.random.random((5, 5))
        np.fill_diagonal(XT_matrix, 0)
        network = nt.Network.OpticalNetwork(graph, routing_func="kSP-FF-multicore")
        start = time.perf_counter()
        rwa = network.route(traffic_matrix, e=10, k=10, cores=5, cross_talk_matrix=XT_matrix)
        end = time.perf_counter()
        print("time: {}s".format(end - start))
        print(rwa)
    @staticmethod
    def test_ksp_ff_multicore_profile():
        from line_profiler import LineProfiler
        lprofiler = LineProfiler()
        graph = nx.Graph()
        nodes = [1, 2, 3, 4]
        edges = [(1, 2), (2, 3), (3, 4), (4, 1)]
        graph.add_nodes_from(nodes)
        graph.add_edges_from(edges)
        for s,d in graph.edges:
            graph[s][d]["weight"]=4
        traffic_matrix = np.ones((len(graph), len(graph))) * 50
        XT_matrix = [[0, 1, 2, 3],
                     [1, 0, 2, 3],
                     [2, 2, 0, 3],
                     [3, 3, 3, 0]]
        network = nt.Network.OpticalNetwork(graph, routing_func="FF-kSP-multicore")
        lp_wrapper=lprofiler(network.route)
        lp_wrapper(traffic_matrix, e=10, k=10, cores=4, cross_talk_matrix=XT_matrix, cross_talk_threshold=500)
        lprofiler.print_stats()
        # start = time.perf_counter()
        # # cProfile.run("network.route(traffic_matrix, e=10, k=10, cores=4, cross_talk_matrix=XT_matrix)")
        # rwa = network.route(traffic_matrix, e=10, k=10, cores=4, cross_talk_matrix=XT_matrix, cross_talk_threshold=500)
        # end = time.perf_counter()
        # print("time: {}s".format(end - start))
        # print(rwa)

    @staticmethod
    def test_ksp_ff_multicore_performance():
        # graph = nx.Graph()
        # nodes = [1, 2, 3, 4]
        # edges = [(1, 2), (2, 3), (3, 4), (4, 1)]
        # graph.add_nodes_from(nodes)
        # graph.add_edges_from(edges)
        # for s,d in graph.edges:
        #     graph[s][d]["weight"]=4

        graph = \
        nt.Database.read_topology_dataset_list("Topology_Data", "HTD-test", find_dic={"nodes": 100, 'edges': 130}, max_count=1)[0][0]

        traffic_matrix = np.ones((len(graph), len(graph)))
        # traffic_matrix = np.ones((len(graph), len(graph))) * 1000
        XT_db = [[0,-61,-144,-172,-144,-61],[-61,0,-61,-143,-172,-143],[-144,-61,0,-61,-144,-172],[-172,-143,-61,0,-61,-143],[-144,-172,-144,-61,0,-61],[-61,-143,-172,-143,-61,0]]
        cores = len(XT_db)
        XT_matrix = [[np.power(10,XT_db[i][j]/10) for j in range(cores)] for i in range(cores)]
        XT_threshold = np.power(10,-24/10)*1e10 # For 16QAM signal 21.4Gbaud, BER = 1E-3
        # XT_threshold = 1e10
        network = nt.Network.OpticalNetwork(graph, routing_func="kSP-FF-multicore")
        # print(traffic_matrix)
        xt_dict = {}
        print(cores)
        rwa, blocked_connections, blocked_conn_xt,xt_dict = network.route(traffic_matrix, k=10,e=1000, cores=cores, return_blocked=True, save_ids=False, cross_talk_matrix=XT_matrix,cross_talk_threshold=XT_threshold,
                                                random_sorting=False, return_blocked_xt=True,xt_dict=xt_dict,symetric=False)

        print(sum([len(rwa[q]) for q in range(156)]))
        print("blocked conn: {}".format(blocked_connections))
        print("blocked conn xt: {}".format(blocked_conn_xt))
        # print(rwa)
        # connections = 0
        # for wavelength in rwa:
        #     for item in rwa[wavelength]:
        #         connections += 1
        # print(connections)
        # print(traffic_matrix.sum())

    @staticmethod
    def test_ff_ksp_multicore_performance():

        # graph = nx.Graph()
        # nodes = [1, 2, 3, 4]
        # edges = [(1, 2), (2, 3), (3, 4), (4, 1)]
        # graph.add_nodes_from(nodes)
        # graph.add_edges_from(edges)
        # for s,d in graph.edges:
        #     graph[s][d]["weight"]=4
        graph = \
        nt.Database.read_topology_dataset_list("Topology_Data", "HTD-test", find_dic={"nodes": 100, 'edges': 130}, max_count=1)[0][0]

        # for s,d in graph.edges:
        #     graph[s][d]["weight"] = 1e
        # traffic_matrix = np.triu(np.ones((len(graph), len(graph))), 1)
        traffic_matrix = np.ones((len(graph), len(graph)))
        # print(traffic_matrix)
        XT_db = [[0,-61,-144,-172,-144,-61],[-61,0,-61,-143,-172,-143],[-144,-61,0,-61,-144,-172],[-172,-143,-61,0,-61,-143],[-144,-172,-144,-61,0,-61],[-61,-143,-172,-143,-61,0]]
        cores = len(XT_db)
        XT_matrix = [[np.power(10,XT_db[i][j]/10) for j in range(cores)] for i in range(cores)]
        XT_threshold = np.power(10,-24/10)*1e10 # For 16QAM signal 21.4Gbaud, BER = 1E-3
        # XT_threshold = 1e10
        network = nt.Network.OpticalNetwork(graph, routing_func="FF-kSP-multicore")
        
        rwa, blocked_connections, blocked_conn_xt, xt_dict = network.route(traffic_matrix, k=10, cores=cores, return_blocked=True,
         cross_talk_matrix=XT_matrix,cross_talk_threshold=XT_threshold, return_blocked_xt=True, random_sorting=False, xt_dict={}, symetric=False)
        # print(xt_dict)

        print(sum([len(rwa[q]) for q in range(156)]))
        print("blocked conn: {}".format(blocked_connections))
        print("blocked conn xt: {}".format(blocked_conn_xt))

    @staticmethod
    def test_ff_ksp_heuristic_dynamic():
        graph, demand_data = assemble_data({"nodes": 100, 'edges': 130}, "HTD-test", [10], [1], cores=6)
        ksp = 20
        spath = "N100E130k20.path"
        XT_db = [[0, -61, -144, -172, -144, -61], [-61, 0, -61, -143, -172, -143], [-144, -61, 0, -61, -144, -172],
                 [-172, -143, -61, 0, -61, -143], [-144, -172, -144, -61, 0, -61], [-61, -143, -172, -143, -61, 0]]
        # XT_db = [[0]]
        cores = len(XT_db)
        XT = [[np.power(10, XT_db[i][j] / 10) for j in range(cores)] for i in range(cores)]
        for i in range(cores):
            XT[i][i] = 0
        print('XT={}'.format(XT))

        XT_threshold = np.power(10, -24 / 10)  # For 16QAM signal 21.4Gbaud, BER = 1E-3
        print('XT_th={}'.format(XT_threshold))

        # methods = ["kSP-FF-multicore","FF-kSP-multicore"]
        methods = ["FF-kSP-multicore"]

        save_collection = 'Multicore network RWCA debug'

        symetric = False

        rwainfo_filename = './ff-ksp asymetric load 10 set 1 batch 1 debug.txt'
        dynamic_sim_dist(graph, demand_data, methods, collection="HTD-test", niter=400, batch_size=200,
                         epsilon=1.5 * 1e-3, ksp=ksp, spath=spath, local=True, write_local=True, write_path="results",
                         results_name="em-edp",
                         hostname="128.40.41.48", XT=XT, XT_threshold=XT_threshold,
                         port=7112, Q=156, save_collection=save_collection, symetric=symetric,
                         rwainfo_filename=rwainfo_filename)


def assemble_data(graph_query, graph_collection, loads, repeats, cores):
    print(loads)
    path = '/group/gp_ong/Network Notebooks/Ruijie/MP work/MP 100-node demand data/'
    demand_data = {set_id: {load: read_demand(load, set_id, path, cores=cores) for load in loads} for set_id in
                   repeats}
    # for set_id in repeats:
    #     for load in loads:
    #         demand_data[set_id][load] = read_demand(load, set_id)
    # demand_data = {set_id: {load: read_demand(load, set_id)} for set_id in repeats for load in loads}
    graph = \
        nt.Database.read_topology_dataset_list("Topology_Data", graph_collection, find_dic=graph_query,
                                               max_count=1)[0][
            0]
    # print(demand_data[1].keys())
    return graph, demand_data


def dynamic_sim_dist(graph, demand_data, methods, db="Topology_Data", collection=None, niter=100, batch_type='size',
                     batch_size=10, hostname="128.40.43.93", port=6380, local=False, epsilon=1e-3, ksp = 20, spath = '', XT = [0],
                     write_local=False, write_path=None, results_name=None, demand_dic=None, Q=156, XT_threshold = 0.01,
                     save_collection=None,symetric=True,rwainfo_filename=None):

    tasks = []
    for method in methods:
        for ind_i, set_id in enumerate(demand_data.keys()):
            for ind_j, load in enumerate(demand_data[set_id].keys()):
                # print(demand_data[set_id].keys())
                # print("set_ID: {} ".format(set_id))
                # print("load: {}".format(load))
                demand = demand_data[set_id][load]
                # weights = MP_weights_wavelengths(graph, Q=Q, rwa=[], gamma=1.5)
                weights = np.ones(len(graph.edges))
                for edge_ind, (s, d) in enumerate(graph.edges):
                    weights[edge_ind] *= graph[s][d]["weight"]

                dynamic_RWA(graph, demand, weights, Q, niter=niter, method=method,
                                                batch_type=batch_type, batch_size=batch_size, load=load,
                                                epsilon=epsilon, max_amount=None, print_rwa=False,
                                                set_id=set_id, ksp = ksp, spath=spath, XT = XT, XT_threshold = XT_threshold,
                                                save_collection=save_collection,symetric=symetric,rwainfo_filename=rwainfo_filename )

if __name__ == "__main__":
    # TestHeuristics.test_ksp_ff_multicore_performance()
    TestHeuristics.test_ff_ksp_multicore_performance()
    # TestHeuristics.test_ksp_ff_multicore_profile()

    # cProfile.run("TestHeuristics.test_ksp_ff_multicore_profile()")
    


