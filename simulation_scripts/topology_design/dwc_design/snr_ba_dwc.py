import NetworkToolkit as nt
import networkx as nx
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm
from datetime import datetime
import ray

def get_average_snr(graph, k=5, weighted="weight"):
    ksp = nt.Routing.Tools.get_k_shortest_paths_MNH(graph, e=10000, k=k, weighted=weighted)
    network = nt.Network.OpticalNetwork(graph, channel_bandwidth=50e9, fibre_num=1)
    network.physical_layer.add_wavelengths_full_occupation(network.channels)
    network.physical_layer.add_uniform_launch_power_to_links()
    network.physical_layer.add_non_linear_NSR_to_links(channel_bandwidth=50e9, 
                                                        channels_full=network.channels)
    
    snr_mat = np.zeros((len(graph), len(graph)))
    for i, ((s,d),paths) in enumerate(ksp):
        
        avg_snr = np.mean([1/sum([graph[s][d]["NSR"] for s,d in nt.Tools.nodes_to_edges(path)]) for path in paths])
        snr_mat[s-1][d-1] = avg_snr
        snr_mat[d-1][s-1] = avg_snr

    return snr_mat

def calculate_dwc_distance(graph, T_c, alpha_list):
    dwc=[]
    ksp = nt.Routing.Tools.get_k_shortest_paths_MNH(graph, e=10000, k=len(alpha_list), weighted= 'weight')
    for i, ((s,d),paths) in enumerate(ksp):
        for path_i, path in enumerate(paths):
            
            dwc+=[T_c[s-1][d-1]*nt.Routing.path_cost(graph, path, weight="weight")*alpha_list[path_i]]
    # print(np.array(dwc).sum()/graph.number_of_edges())
    return np.array(dwc).sum()
def calculate_dwc_hops(graph, T_c, alpha_list):
    dwc=[]
    ksp = nt.Routing.Tools.get_k_shortest_paths_MNH(graph, e=10000, k=len(alpha_list), weighted= 'weight')
    for i, ((s,d),paths) in enumerate(ksp):
        for path_i, path in enumerate(paths):
            
            dwc+=[T_c[s-1][d-1]*nt.Routing.path_cost(graph, path)*alpha_list[path_i]]
    # print(np.array(dwc).sum()/graph.number_of_edges())
    return np.array(dwc).sum()


def dwc_physical(graph, T_c, alpha_list):
    snr_mat = get_average_snr(graph, k=len(alpha_list))
    T_c = np.array(T_c)
    T_c = T_c/np.log2(1+snr_mat)
    T_c = T_c/T_c.sum()
    dwc = calculate_dwc_distance(graph, T_c, alpha_list)
    return dwc 
    
@ray.remote
def get_dwc(graph, T_c, alpha_list, gamma):
    dwc = nt.Tools.get_demand_weighted_cost_custom_single(graph, T_c, alpha_list, gamma)
    
    
    return dwc

def evaluate_dwc_graphs(graphs, T_c, alpha_list, gamma, hard_edge_constraint=False, e_a=None):
    
    if hard_edge_constraint and e_a is not None:
        graphs = [graph for graph in graphs if graph.number_of_edges() == e_a]
    
    tasks = [get_dwc.remote(graph, T_c, alpha_list, gamma) for graph in graphs]
    dwc_list = ray.get(tasks)
    
    index_list = np.argsort(dwc_list)
    min_index = index_list[0]
    dwc = dwc_list[min_index]
    return graphs[min_index], dwc    
    

@ray.remote
def generate_snr_ba_graph(grid_graph,  E, alpha=5, actor=None):
    topology_generator = nt.Topology.Topology()
    new_graph = nx.Graph()
    while new_graph.number_of_edges() != E:
        new_graph, node_order = topology_generator.create_real_based_grid_graph(grid_graph,
                                                                                E,
                                                                                database_name="Topology_Data",
                                                                                sequential_adding=True,
                                                                                numeric_adding=False,
                                                                                # random_start_node=True,
                                                                                centre_start_node=True,
                                                                                # first_start_node=True,
                                                                                # overshoot=True,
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

@ray.remote
def generate_graphs(grid_graph, E, alpha, total_gen, T_c, alpha_list, gamma, ind, actor=None):
    tasks = [generate_snr_ba_graph.remote(grid_graph, E, alpha=alpha) for i in range(total_gen)]
    results = ray.get(tasks)
    graphs = [graph for graph, node_order in results]
    for graph in graphs:
        assert any([False if graph.degree[node]>=2 else True for node in graph.nodes()]) == False
        assert any([False if graph[s][d]["weight"] >= 1 else True for s,d in graph.edges()]) == False
    best_graph, dwc = evaluate_dwc_graphs(graphs, T_c, alpha_list, gamma=gamma, hard_edge_constraint=True, e_a=E)
    best_node_order = results[graphs.index(best_graph)][1]
    # print(best_graph)
    # exit()
    
    pos = nt.Plotting.get_pos(best_graph)
    fig = nx.draw(best_graph, pos, with_labels=True, node_size=10)
    plt.savefig("/home/uceeatz/Code/core-network-simulations/thesis/ptd/simulations/figures/snr_ba_dwc/best_generated/snr_ba_dwc_n_{}_i_{}.png".format(len(best_graph), ind))
    plt.close(fig)
    if actor is not None:
        actor.update.remote(1)
    return graphs, best_graph, best_node_order, dwc


if __name__ == "__main__":
    hostname = "128.40.41.48"
    port = 7112
    # ray.init(address='{}:{}'.format(hostname, port), _redis_password='5241590000000000', dashboard_port=8265, 
    #                 ignore_reinit_error=True)
    hostname = "128.40.41.48"
    port = 7112
    # , dashboard_port=8265, 
    
    # ray.init(ignore_reinit_error=True, num_cpus=80)
    ray.init(address='{}:{}'.format(hostname, port), _redis_password='5241590000000000',
                ignore_reinit_error=True)
    alpha_list = [1,1,1,1,1]
    gamma = 1.0
    traffic_skew=1.0
    alpha=5
    conn = 0.15
    total_gen=100
    
    dwc_input = {"gamma":gamma,
                     "dwc_function":"nt.Tools.get_demand_weighted_cost_custom_single",
                     "alpha":alpha_list}
    graph_list = nt.Database.read_topology_dataset_list("TopologyDesignDB", "node_locations_ds_3", "index", "T_c", find_dic={"nodes":{"$lte":20}}, node_data=True)
    pb = nt.Tools.ProgressBar(len(graph_list))
    actor = pb.actor
    calculate_edge_num = lambda n, conn: ((n * (n - 1)) / 2)*conn
    tasks = [generate_graphs.remote(grid_graph, int(calculate_edge_num(len(grid_graph), conn)), 
                                    alpha, total_gen, nt.Demand.Demand.create_skewed_demand(grid_graph, traffic_skew).tolist(),
                                      alpha_list, gamma, ind, actor=actor) for ind,(grid_graph, _id, index, T_c) in tqdm(enumerate(graph_list), total=len(graph_list))]
    pb.print_until_done()
    results = ray.get(tasks)
    for ind, (graphs, best_graph, best_node_order, dwc) in enumerate(results):

    
    # grid_graph = graph_list[1][0]
        nt.Database.insert_graph(best_graph, "TopologyDesignDB", "snr_ba_dwc_ds_3_best", node_data=True, use_pickle=True, snr_ba_timestamp=datetime.utcnow(), 
                                        run_by="uceeatz", index=ind, T_c=nt.Demand.Demand.create_skewed_demand(graph_list[ind][0], traffic_skew).tolist(), snr_ba_generated_num=100, dwc=dwc, node_order=best_node_order,
                                        dwc_input=dwc_input, traffic_skew=traffic_skew,
                                        snr_ba_input_args={ "connectivity":conn, 
                                                           "T_c":nt.Demand.Demand.create_skewed_demand(graph_list[ind][0], traffic_skew).tolist(),
                                                            "E":int(calculate_edge_num(len(graph_list[ind][0]), conn)),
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
                                                            "return_sequence":True,
                                                            })
        for _ind, graph in tqdm(enumerate(graphs), desc="saving dataset"):
            pos = nt.Plotting.get_pos(graph)
            fig = nx.draw(graph, pos, with_labels=True, node_size=10)
            plt.savefig("/home/uceeatz/Code/core-network-simulations/thesis/ptd/simulations/figures/snr_ba_dwc/all_generated/snr_ba_dwc_n_{}_i_{}_{}.png".format(len(graph_list[ind][0]), ind, _ind))
            plt.close(fig)
        
            nt.Database.insert_graph(graph, "TopologyDesignDB", "snr_ba_dwc_ds_3_all", node_data=True, use_pickle=True, snr_ba_timestamp=datetime.utcnow(), 
                                        run_by="uceeatz", index=ind, snr_ba_generated_ind=_ind, T_c=graph_list[ind][3], snr_ba_generated_num=100, dwc_input=dwc_input,
                                        traffic_skew=traffic_skew, 
                                        snr_ba_input_args={ "connectivity":conn, 
                                                            "E":int(calculate_edge_num(len(graph_list[ind][0]), conn)),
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
                                                            })
    
        
        
        
                                    
                                                                             
