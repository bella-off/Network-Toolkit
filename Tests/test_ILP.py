from unittest import TestCase
import NetworkToolkit as nt
import numpy as np

class TestILP(TestCase):
    def test_maximise_uniform_bandwidth_demand(self):
        graph = nt.Database.read_topology_dataset_list("Topology_Data", "real",
                                                       find_dic={})
        graph = graph[0][0]
        network = nt.Network.OpticalNetwork(graph)
        network.rwa.maximise_uniform_bandwidth_demand()

    def test_maximise_uniform_connection_demand(self):
    
        graph_list = nt.Database.read_topology_dataset_list("testDB", "routing_test", "T_c",
                                                        find_dic={"nodes":{"$lte":30}},
                                                        node_data=False, max_count=50)
        

        nt.NetworkSimulator.parralel_ILP_connections(graph_list, db="throughputUpperBoundDB",collection="node_scaling", max_time=48*3600, workers=len(graph_list),
                                    threads=1, fibre_num=1, hostname=hostname, port=port,
                                    insert=False, bandwidth=50e9, throughput=False, blocking_rate=0,
                                    k=5)