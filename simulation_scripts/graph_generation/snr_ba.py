import NetworkToolkit as nt
import networkx as nx
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm
from datetime import datetime

def generate_snr_ba_graph(grid_graph,  E, alpha=5, actor=None):
    topology_generator = nt.Topology.Topology()
    new_graph = nx.Graph()
    while new_graph.number_of_edges() != E:
        print("trying to generate graph with E:{} and new_graph.number_of_edges:{}".format(E, new_graph.number_of_edges()))
        new_graph, node_order = topology_generator.create_real_based_grid_graph(grid_graph,
                                                                                E,
                                                                                database_name="Topology_Data",
                                                                                sequential_adding=True,
                                                                                numeric_adding=False,
                                                                                # random_start_node=True,
                                                                                centre_start_node=True,
                                                                                # first_start_node=True,
                                                                                overshoot=False,
                                                                                undershoot=True,
                                                                                remove_C1_C2_edges=True,
                                                                                # remove_unfeasible_edges=True,
                                                                                SBAG=True,
                                                                                alpha=alpha,
                                                                                max_degree=100,
                                                                                plot_sequential_graphs=False,
                                                                                print_probs=False,
                                                                                ignore_constraints=True,
                                                                                return_sequence=True
                                                                                )
    assert new_graph.number_of_edges() == E
    if actor is not None:
        actor.update.remote(1)
    return new_graph, node_order

if __name__ == "__main__":
    alpha=5
    traffic_skew=0
    alpha_list = [1,1,1,1,1]
    weight="weight"
    conn = 0.15
    graph_list = nt.Database.read_topology_dataset_list("TopologyDesignDB", "node_locations_ds_3", "index", "T_c", find_dic={"nodes":{"$lte":20}}, node_data=True)
    calculate_edge_num = lambda n, conn: ((n * (n - 1)) / 2)*conn
    for ind,(grid_graph, _id, index, T_c) in tqdm(enumerate(graph_list), total=len(graph_list)):
        T_c = nt.Demand.Demand.create_skewed_demand(grid_graph, traffic_skew).tolist()

        graph, node_order = generate_snr_ba_graph(grid_graph, int(calculate_edge_num(len(grid_graph), conn)), alpha=alpha)
        assert any([False if graph.degree[node]>=2 else True for node in graph.nodes()]) == False
        assert any([False if graph[s][d]["weight"] >= 1 else True for s,d in graph.edges()]) == False
        
        
        dwc_0_5 = nt.Tools.get_demand_weighted_cost_custom_single(graph, T_c, alpha_list, 0.5)
        
        nt.Database.insert_graph(graph, "TopologyDesignDB", "snr_ba_random_ds_3", node_data=True, use_pickle=True, snr_ba_timestamp=datetime.utcnow(), 
                                    run_by="uceeatz", index=index, T_c=T_c, dwc=dwc_0_5,
                                    traffic_skew=traffic_skew,
                                    snr_ba_input_args={"connectivity":conn, 
                                                        "E":int(calculate_edge_num(len(grid_graph), conn)),
                                                        "sequential_adding":True, 
                                                        "numeric_adding":False,
                                                        "centre_start_node":True,
                                                        "overshoot":False,
                                                        "undershoot":True,
                                                        "remove_C1_C2_edges":True,
                                                        "SBAG":True,
                                                        "alpha":alpha,
                                                        "max_degree":100,
                                                        "plot_sequential_graphs":False,
                                                        "print_probs":False,
                                                        "ignore_constraints":True,
                                                        "return_sequence":True
                                                                            },
                                    node_order=node_order)
                                    
                                                                             
