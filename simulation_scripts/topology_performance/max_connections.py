import NetworkToolkit as nt
import networkx as nx
import numpy as np
import ray
import networkx as nx
import os

if __name__ == "__main__":
    max_time = int(0.1*3600)
    print("running for {} hours".format(max_time/3600))
    db = "TopologyDesignDB"
    graph_list = []
    graph_list += [(graph, _id, T_c, "rl_greedy_bs_big_search_100000") for graph, _id, T_c in nt.Database.read_topology_dataset_list(db, "rl_greedy_bs_big_search_100000", "T_c", find_dic={"nodes":20}, max_count=10)]
    graph_list += [(graph, _id, T_c, "ilp_max_snr") for graph, _id, T_c in nt.Database.read_topology_dataset_list(db, "ilp_max_snr", "T_c", find_dic={"nodes":20}, max_count=10)]
    
    collections = [coll for graph, _id, T_c,coll in graph_list]
    graph_list = [(graph, _id, T_c) for graph, _id, T_c, coll in graph_list]
    
    ray.init(ignore_reinit_error=True)

    workers = len(graph_list)
    indeces = nt.Tools.create_start_stop_list(len(graph_list), workers)
    pb = nt.Tools.ProgressBar(workers)
    actor = pb.actor
#     os.system("rm -rf /rdata/ong/robin/nodefiles/*")
    tasks = [nt.NetworkSimulator.ILP_connections.remote(bandwidth=50e9,
                                          db=db,
                                          collection=collections[ind],
                                          graph_list=graph_list[indeces[ind]:indeces[ind + 1]],
                                          max_time=max_time, threads=1, pb_actor=actor, fibre_num=4,
                                          insert=False, throughput=True, blocking_rate=0.0, k=5, e=1000,
                                          laptop_run=False, node_file_start=0.01, weighted=None) for ind in range(workers)]
   
    pb.print_until_done()
    ray.get(tasks)
    