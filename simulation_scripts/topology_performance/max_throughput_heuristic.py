import NetworkToolkit as nt
import networkx as nx
import numpy as np
import ray
import networkx as nx
import os


if __name__ == "__main__":
        collections = []
        graph_list = nt.Database.read_topology_dataset_list("testDB", "routing_test", "T_c",
                                                        find_dic={"nodes":{"$gte":5}}, node_data=True, max_count=10)
        collections += ["routing_test"]*len(graph_list)
        ray.init(ignore_reinit_error=True)

        workers = len(graph_list)
        indeces = nt.Tools.create_start_stop_list(len(graph_list), workers)
        pb = nt.Tools.ProgressBar(workers)
        actor = pb.actor

        tasks = [nt.NetworkSimulator.heuristic_throughput.remote(db="TopologyDesignDB",
                collection=collections[ind],
                graph_list=graph_list[indeces[ind]:indeces[ind + 1]],
                route_function="FF-kSP", e=1000, k=5, m_step=500,
                channel_bandwidth=50e9,
                max_count=2, m_start=1000, fibre_num=32,
                pb_actor=actor)
                        for ind in range(workers)]

        pb.print_until_done()
        ray.get(tasks)
