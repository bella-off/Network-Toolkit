import ray
import unittest
import NetworkToolkit as nt
import numpy as np


class TestNetworkSimulator(unittest.TestCase):
    def __init__(self):
        # super().__init__(unittest.TestCase)
        self.hostname = "128.40.41.48"
        self.port = 7112
        self.max_time = 60*30
        self.database = "testDB"
        
        ray.init(ignore_reinit_error=True)


    def test_parralel_ILP_connections(self):
        collection = "test_parralel_ILP_connections"
        graph_list = nt.Database.read_topology_dataset_list(self.database, collection, "T_c", find_dic={"nodes":{"$gte":10}}, max_count=10)
        workers = len(graph_list)
        indeces = nt.Tools.create_start_stop_list(len(graph_list), workers)
        pb = nt.Tools.ProgressBar(workers)
        actor = pb.actor
        tasks = [nt.NetworkSimulator.ILP_connections.remote(bandwidth=50e9,
                                                            db=self.database,
                                                            collection=collection,
                                                            graph_list=graph_list[indeces[ind]:indeces[ind + 1]],
                                                            max_time=self.max_time, threads=1, pb_actor=actor, fibre_num=1,
                                                            insert=False, throughput=True, blocking_rate=0.0, k=5, e=1000,
                                                            laptop_run=False, node_file_start=0.01, weighted=None, 
                                                            node_file_dir="/rdata/ong/robin/nodefiles") for ind in range(workers)]
   
        pb.print_until_done()
        ray.get(tasks)
        

    def test_parralel_ILP_multi_fibre(self):
        collection = "test_parralel_ILP_multi_fibre"
        graph_list = nt.Database.read_topology_dataset_list(self.database, collection, "T_c", find_dic={"nodes":{"$gte":10}}, max_count=10)
        workers = len(graph_list)
        indeces = nt.Tools.create_start_stop_list(len(graph_list), workers)
        pb = nt.Tools.ProgressBar(workers)
        actor = pb.actor
        tasks = [nt.NetworkSimulator.ILP_multi_fibre.remote(bandwidth=50e9,
                                                            db=self.database,
                                                            collection=collection,
                                                            graph_list=graph_list[indeces[ind]:indeces[ind + 1]],
                                                            max_time=self.max_time, threads=1, pb_actor=actor, fibre_num=1,
                                                            throughput=True, k=5, e=1000) for ind in range(workers)]
   
        pb.print_until_done()
        ray.get(tasks)

    def test_parralel_ILP_min_path(self):
        collection = "test_parralel_ILP_min_path"
        graph_list = nt.Database.read_topology_dataset_list(self.database, collection, "T_c", find_dic={"nodes":{"$gte":10}}, max_count=10)
        graph_list = [(graph, _id, np.ones((len(graph), len(graph))).tolist()) for graph, _id, T_c in graph_list]
            
        workers = len(graph_list)
        indeces = nt.Tools.create_start_stop_list(len(graph_list), workers)
        pb = nt.Tools.ProgressBar(workers)
        actor = pb.actor
        tasks = [nt.NetworkSimulator.ILP_min_path.remote(bandwidth=50e9,
                                                            db=self.database,
                                                            collection=collection,
                                                            graph_list=graph_list[indeces[ind]:indeces[ind + 1]],
                                                            max_time=self.max_time, threads=1,
                                                            throughput=True) for ind in range(workers)]
   
        pb.print_until_done()
        ray.get(tasks)

    def test_parralel_ILP_wav_req(self):
        collection = "test_parralel_ILP_wav_req"
        graph_list = nt.Database.read_topology_dataset_list(self.database, collection, find_dic={"nodes":{"$gte":10}}, max_count=10)
        workers = len(graph_list)
        indeces = nt.Tools.create_start_stop_list(len(graph_list), workers)
        pb = nt.Tools.ProgressBar(workers)
        actor = pb.actor
        tasks = [nt.NetworkSimulator.ILP_wave_req.remote(bandwidth=50e9,
                                                            db=self.database,
                                                            collection=collection,
                                                            graph_list=graph_list[indeces[ind]:indeces[ind + 1]],
                                                            max_time=self.max_time, threads=1, k=5, e=1000) for ind in range(workers)]
   
        pb.print_until_done()
        ray.get(tasks)

    def test_parralel_LP_connections_edge_bound(self):
        collection = "test_parralel_LP_connections_edge_bound"
        graph_list = nt.Database.read_topology_dataset_list(self.database, collection, "T_c", find_dic={"nodes":{"$gte":10}}, max_count=10)
        workers = len(graph_list)
        indeces = nt.Tools.create_start_stop_list(len(graph_list), workers)
        pb = nt.Tools.ProgressBar(workers)
        actor = pb.actor
        tasks = [nt.NetworkSimulator.LP_connections_edge_bound.remote(bandwidth=50e9,
                                                            db=self.database,
                                                            collection=collection,
                                                            graph_list=graph_list[indeces[ind]:indeces[ind + 1]],
                                                            max_time=self.max_time, threads=1, pb_actor=actor,
                                                            k=5, e=1000) for ind in range(workers)]
   
        pb.print_until_done()
        ray.get(tasks)

    def test_parralel_LP_connections_node_bound(self):
        collection = "test_parralel_LP_connections_node_bound"
        graph_list = nt.Database.read_topology_dataset_list(self.database, collection, "T_c", find_dic={"nodes":{"$gte":10}}, max_count=10)
        workers = len(graph_list)
        indeces = nt.Tools.create_start_stop_list(len(graph_list), workers)
        pb = nt.Tools.ProgressBar(workers)
        actor = pb.actor
        tasks = [nt.NetworkSimulator.LP_connections_node_bound.remote(bandwidth=50e9,
                                                            db=self.database,
                                                            collection=collection,
                                                            graph_list=graph_list[indeces[ind]:indeces[ind + 1]],
                                                            max_time=self.max_time, threads=1, pb_actor=actor,
                                                            k=5, e=1000) for ind in range(workers)]
        pb.print_until_done()
        ray.get(tasks)

    def test_parralel_heuristic_throughput(self):
        collection = "test_parralel_heuristic_throughput"
        graph_list = nt.Database.read_topology_dataset_list(self.database, collection, "T_c", find_dic={"nodes":{"$gte":10}}, max_count=10)
        workers = len(graph_list)
        indeces = nt.Tools.create_start_stop_list(len(graph_list), workers)
        pb = nt.Tools.ProgressBar(workers)
        actor = pb.actor
        tasks = [nt.NetworkSimulator.heuristic_throughput.remote(db="TopologyDesignDB",
                collection=collection,
                graph_list=graph_list[indeces[ind]:indeces[ind + 1]],
                route_function="FF-kSP", e=1000, k=5, m_step=500,
                channel_bandwidth=50e9,
                max_count=2, m_start=1000, fibre_num=32,
                pb_actor=actor)
                        for ind in range(workers)]
        pb.print_until_done()
        ray.get(tasks)
        
   

    def test_parralel_ILP_throughput(self):
        collection = "test_parralel_ILP_throughput"
        graph_list = nt.Database.read_topology_dataset_list(self.database, collection, "T_c", find_dic={"nodes":{"$gte":10}}, max_count=10)
        workers = len(graph_list)
        indeces = nt.Tools.create_start_stop_list(len(graph_list), workers)
        pb = nt.Tools.ProgressBar(workers)
        actor = pb.actor
        tasks = [nt.NetworkSimulator.ILP_throughput.remote(bandwidth=50e9,
                                                            db=self.database,
                                                            collection=collection,
                                                            graph_list=graph_list[indeces[ind]:indeces[ind + 1]],
                                                            max_time=self.max_time, threads=1, pb_actor=actor, fibre_num=1,
                                                            k=5, e=1000) for ind in range(workers)]
        pb.print_until_done()
        ray.get(tasks)

if __name__ == '__main__':
    # unittest.main()
    test_obj = TestNetworkSimulator()
    # test_obj.test_parralel_ILP_multi_fibre()
    # test_obj.test_parralel_ILP_min_path()
    # test_obj.test_parralel_ILP_wav_req()
    test_obj.test_parralel_LP_connections_edge_bound()
    test_obj.test_parralel_LP_connections_node_bound()
    # test_obj.test_parralel_heuristic_throughput()
    # test_obj.test_parralel_ILP_throughput()
