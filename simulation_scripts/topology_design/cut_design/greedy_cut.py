import NetworkToolkit as nt
import networkx as nx
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm
from datetime import datetime
from copy import deepcopy
import ray
import traceback

@ray.remote
def eval_add_edge(u, v, graph, channels=400, T_c=None):
    top = nt.Topology.Topology()
    copied_graph = deepcopy(graph)
    copied_graph.add_edge(u,v)
    copied_graph = top.assign_distances_grid(copied_graph, harvesine=True)
    if T_c == None:
        h = nt.Tools.get_h_brute_force(copied_graph)
        t = get_average_throughput_sum(copied_graph)
    else:
        T_c = np.ceil(np.array(T_c)*800)
        h, A, B = nt.Tools.get_h_brute_force_non_uniform(copied_graph, T_c)
        t = get_average_throughput_sum(copied_graph, T_c=T_c)
    obj = np.floor(channels/np.ceil(1/h))*t
    print("W: {}".format(np.floor(channels/np.ceil(1/h))))
    copied_graph.remove_edge(u,v)
    return obj

def get_average_throughput_sum(graph, k=5, weighted="weight", T_c=None):
    ksp = nt.Routing.Tools.get_k_shortest_paths_MNH(graph, e=10000, k=k, weighted=weighted)
    network = nt.Network.OpticalNetwork(graph, channel_bandwidth=50e9, fibre_num=1)
    network.physical_layer.add_wavelengths_full_occupation(network.channels)
    network.physical_layer.add_uniform_launch_power_to_links(network.channels)
    network.physical_layer.add_non_linear_NSR_to_links(channel_bandwidth=50e9, 
                                                        channels_full=network.channels)
    
    avg_T = 0
    for i, ((s,d),paths) in enumerate(ksp):
        avg_snr = np.mean([1/sum([max(graph[s][d]["NSR"]) for s,d in nt.Tools.nodes_to_edges(path)]) for path in paths])
        # print("average throughput: {}".format(2*50e9*np.log2(1+avg_snr)*1e-12))
        if T_c is not None:
            avg_T += T_c[s-1][d-1]*2*50e9*np.log2(1+avg_snr)
        else:
            avg_T += 2*50e9*np.log2(1+avg_snr)
    return avg_T

def add_edge_cut(graph, T_c, alpha, penalty_num, gamma=0.5):
    """
    Adds an edge to the given graph based on the demand-weighted cost (DWC) metric.

    Parameters:
    - graph: NetworkX graph object
        The graph to which the edge will be added.
    - T_c: float
        Normalised demand matrix used in the DWC calculation.
    - alpha: float
        The value of alpha parameter used in the DWC calculation.
    - penalty_num: list of int
        The list of penalty numbers used in the DWC calculation.

    Returns:
    - graph: NetworkX graph object
        The graph with the added edge.

    """

    

    top = nt.Topology.Topology()
    complete_graph = nx.convert_node_labels_to_integers(nx.complete_graph(len(graph)), first_label=1)
    add_edges = [edge for edge in complete_graph.edges if edge not in graph.edges]
    tasks = [eval_add_edge.remote(u, v, graph, T_c=T_c) for u,v in add_edges]
    edge_scores = ray.get(tasks)
    ind_sorted = np.argsort(edge_scores)
    graph.add_edge(*add_edges[ind_sorted[-1]])
    graph = top.assign_distances_grid(graph, harvesine=True)
    return graph

@ray.remote
def greedy_dwc(graph, ind, T_c, e_a, alpha=[1], penalty_num=1000, db=None, coll=None, name=None, node_locations=None, actor=None,
               demands=None, plotting=False, gamma=0.5):
    """
    Greedy algorithm for adding edges to a graph to achieve desired network connectivity.

    Parameters:
    - graph (Graph): The input graph.
    - T_c (float): The normalised demand matrix to use for the DWC calculation.
    - e_a (int): The number of edges to add.
    - alpha (list, optional): The list of alpha values for the penalty function. Default is [1].
    - penalty_num (int, optional): The penalty number for the penalty function. Default is 1000.

    Returns:
    - graph (Graph): The updated graph after adding the specified number of edges.
    """
    graph_new = deepcopy(graph)
    try:
        for i in range(e_a):
            graph_new = add_edge_cut(graph_new, T_c, alpha, penalty_num, gamma=gamma)
    
        if plotting:
            pos = nt.Plotting.get_pos(graph_new)
            fig = nx.draw(graph_new, pos, with_labels=True, node_size=10)
            plt.savefig("/home/uceeatz/Code/core-network-simulations/thesis/ptd/simulations/figures/greedy_dwc/greedy/greedy_n_{}_i_{}.png".format(len(graph_new), ind))
            plt.close(fig)
        if actor:
            actor.update.remote(1)
    except Exception as err:
        print('crashed')
        traceback.print_exc()
    return graph_new

def generate_snr_ba_graph(grid_graph,  E, alpha=5, actor=None):
    topology_generator = nt.Topology.Topology()
    new_graph, node_order = topology_generator.create_real_based_grid_graph(grid_graph,
                                                                            E,
                                                                            database_name="Topology_Data",
                                                                            sequential_adding=True,
                                                                            numeric_adding=False,
                                                                            # random_start_node=True,
                                                                            centre_start_node=True,
                                                                            # first_start_node=True,
                                                                            overshoot=True,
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
    if actor is not None:
        actor.update.remote(1)
    return new_graph, node_order

def generate_spatial_circle(graph):
    min_y_distance_node = lambda s, nodes, graph: nodes[np.argmin([abs(graph.nodes.data()[s]["Longitude"] - graph.nodes.data()[d]["Longitude"]) for d in nodes])]
    new_graph = nx.Graph()
    
    lat = [graph.nodes.data()[node]["Latitude"] for node in graph.nodes]
    lon = [graph.nodes.data()[node]["Longitude"] for node in graph.nodes]

    x_max, x_min, y_max, y_min = max(lat), min(lat), max(lon), min(lon) 
    
    halfway_point = max(lat) + (min(lat) - max(lat))/2
    
    nodes_l = [node for node in graph.nodes if graph.nodes.data()[node]["Latitude"]<= halfway_point]
    nodes_r = [node for node in graph.nodes if graph.nodes.data()[node]["Latitude"]> halfway_point]
    

    start_nodes_l = [np.sqrt((y_max - graph.nodes.data()[node]["Longitude"])**2 + (halfway_point - graph.nodes.data()[node]["Latitude"])**2) for node in nodes_l]
    
    start_node_l = nodes_l[np.argmin(start_nodes_l)]
    new_graph.add_node(start_node_l)
    nodes_l.remove(start_node_l)
    
    current_node = start_node_l
    for i in range(len(nodes_l)):
        next_node = min_y_distance_node(current_node, nodes_l, graph)
        new_graph.add_node(next_node)
        new_graph.add_edge(current_node, next_node)
        nodes_l.remove(next_node)
        current_node=next_node
    
    start_nodes_r = [np.sqrt((y_min - graph.nodes.data()[node]["Longitude"])**2 + (halfway_point - graph.nodes.data()[node]["Latitude"])**2) for node in nodes_r]
    
    start_node_r = nodes_r[np.argmin(start_nodes_r)]
    new_graph.add_node(start_node_r)
    new_graph.add_edge(start_node_r, current_node)
    nodes_r.remove(start_node_r)
    current_node = start_node_r
    for i in range(len(nodes_r)):
        next_node = min_y_distance_node(current_node, nodes_r, graph)
        new_graph.add_node(next_node)
        new_graph.add_edge(current_node, next_node)
        nodes_r.remove(next_node)
        current_node=next_node
    
    new_graph.add_edge(current_node, start_node_l)
    
    nx.set_node_attributes(new_graph, dict(graph.nodes.data()))
    topology_generator = nt.Topology.Topology()
    new_graph = topology_generator.assign_distances_grid(new_graph, harvesine=True)
    return new_graph

if __name__ == "__main__":
    alpha=100
    gamma=0.0
    traffic_skew=1.0
    conn = 0.15
    alpha_list = [1,1,1,1,1]
    graph_list = nt.Database.read_topology_dataset_list("TopologyDesignDB", "node_locations_ds_3", "index", "T_c", find_dic={"nodes":20}, node_data=True)
    graph_loc = graph_list[3][0]

    graph = generate_spatial_circle(graph_loc)
    pos = nt.Plotting.get_pos(graph)
    fig = nx.draw(graph, pos, with_labels=True, node_size=10)
    
    calculate_edge_num = lambda n, conn: ((n * (n - 1)) / 2)*conn
    
    spatial_circle_list = []
    for ind,(grid_graph, _id, index, T_c) in tqdm(enumerate(graph_list), total=len(graph_list), desc="creating spatial circles"):
        graph = generate_spatial_circle(grid_graph)
        T_c = nt.Demand.Demand.create_skewed_demand(graph, traffic_skew).tolist()
        spatial_circle_list.append((graph, _id, index, T_c))

    ray.init(ignore_reinit_error=True, num_cpus=80)
    
    pb = nt.Tools.ProgressBar(len(spatial_circle_list))
    actor = pb.actor
    
    tasks = [greedy_dwc.remote(graph, ind, T_c, int(calculate_edge_num(len(graph), conn)-len(graph)), alpha=alpha_list, actor=actor,
                               plotting=True, gamma=gamma) for ind, (graph, _id, index, T_c) in enumerate(spatial_circle_list)]
    pb.print_until_done()
    graphs = ray.get(tasks)
    graphs = [(graph, index, T_c) for graph, (_, _, index, T_c) in zip(graphs, spatial_circle_list)]
    
    for greedy_graph, index, T_c in tqdm(graphs, desc="writing graphs"):
        
        print("dwc: {}".format(nt.Tools.get_demand_weighted_cost_custom_single(greedy_graph, T_c, alpha_list, gamma)))
        nt.Database.insert_graph(greedy_graph, "TopologyDesignDB", "greedy_cut_ds_3", node_data=True, use_pickle=True, greedy_cut_timestamp=datetime.utcnow(), 
                                    run_by="uceeatz", index=index, T_c=T_c,  
                                    traffic_skew=traffic_skew,
                                    dwc = nt.Tools.get_demand_weighted_cost_custom_single(greedy_graph, T_c, alpha_list, gamma),
                                    cut_score=nt.Tools.get_h_brute_force(graph)*get_average_throughput_sum(greedy_graph),
                                    dwc_inputs={"alpha": alpha_list,
                                                "gamma":gamma,
                                                "dwc_function":"get_demand_weighted_cost_custom_single"})