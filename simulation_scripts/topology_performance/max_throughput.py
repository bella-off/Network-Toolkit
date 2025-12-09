import NetworkToolkit as nt
import networkx as nx
import numpy as np
import ray
import os
import datetime
if __name__ == "__main__":
    max_time = int(0.1*3600)

    db = "testDB"
    graph_list = []
    
    graph_list += [(graph, _id, "routing_test") for graph, _id in nt.Database.read_topology_dataset_list(db, "routing_test", find_dic={"nodes":{"$gte":5}}, max_count=10)]
    
    collections = [coll for graph, _id, coll in graph_list]
    
    graph_list = [(graph, _id) for graph, _id, coll in graph_list]
    

    ray.init(ignore_reinit_error=True)

    workers = len(graph_list)
    indeces = nt.Tools.create_start_stop_list(len(graph_list), workers)
    pb = nt.Tools.ProgressBar(workers)
    actor = pb.actor
    # os.system("rm -rf /rdata/ong/robin/nodefiles/*")
    tasks = [nt.NetworkSimulator.ILP_throughput.remote(
        db=db,
        collection=collections[ind],
        graph_list=graph_list[indeces[ind]:indeces[ind + 1]],
        max_time=max_time, threads=5, e=1000, k=5, node_file_start=0.01, channel_bandwidth=50e9,
        actor=actor, fibre_num=4, weighted="weight", capacity_constraint=True,
        ) for ind in range(workers)]
    pb.print_until_done()
    ray.get(tasks)
    