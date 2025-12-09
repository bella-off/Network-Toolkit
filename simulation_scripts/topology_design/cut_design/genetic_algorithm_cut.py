import NetworkToolkit as nt
import networkx as nx
import numpy as np
# import copy
# import matplotlib.pyplot as plt
# import sklearn.linear_model as lm
# import sklearn
# import time
# from operator import itemgetter
from NetworkToolkit.geneticalgorithm import geneticalgorithm as ga
import ray
from tqdm import tqdm
import random
from copy import deepcopy
import matplotlib.pyplot as plt
from datetime import datetime
import traceback
# import pandas as pd
# import dask
# from scipy.stats import spearmanr as spearman
# from scipy.stats import kendalltau
# import random

def get_average_throughput_sum(graph, k=5, weighted="weight"):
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
            avg_T += 2*50e9*np.log2(1+avg_snr)
        return avg_T

class genetic_algorithm_ptd:
    '''
    Class of GA topology design
    :param N: number of nodes
    :param E: number of edges
    :param T_c: normalized traffic matrix
    :param alpha: weight list for kth shortest paths
    :param grid_graph: the graph used to decide node locations
    :param length_limit: the maximum fiber length limit
    :return dictionary: {"graph":best_solution, "objective_value":objective_value,'solution_report':solution_report}
    '''
    def __init__(self, N, T_c, alpha,grid_graph, E_a, length_limit=None, gamma=0.5, edge_limit=None, pop_size=500, iter_num=500, initial_pop="random"):
        self.E = N + E_a
        self.E_a = E_a
        self.gamma=gamma
        self.initial_pop = initial_pop
        self.edge_limit = edge_limit
        # print("self edge limit: {}".format(self.edge_limit))
        self.dimension = len(nx.to_numpy_array(grid_graph)[np.triu_indices(len(grid_graph), k=1)].flatten().tolist())
        self.N = N
        self.T_c = T_c
        self.alpha = alpha
        self.top = nt.Topology.Topology()
        self.solution_graph = None
        self.algorithm_param =  {'max_num_iteration': iter_num,
                                   'population_size':pop_size,
                                   'mutation_probability':0.1,
                                   'elit_ratio': 0.01,
                                   'crossover_probability': 0.8,
                                   'parents_portion': 0.3,
                                   'crossover_type':'uniform',
                                   'max_iteration_without_improv':None}
        self.grid_graph = grid_graph
        self.length_limit = length_limit
    
    def build_graph_from_vector(self, graph_vector):
        edges_poss = [(i + 1, j + 1) for i in range(self.N) for j in range(self.N) if j > i]
        edges = []
        for ind, item in enumerate(graph_vector):
            if item == True:
                edges.append(edges_poss[ind])
        graph = nx.Graph()
        graph.add_nodes_from(list(range(1,self.N+1)))
        graph.add_edges_from(edges)
        
        nx.set_node_attributes(graph, dict(self.grid_graph.nodes.data()))
        top = nt.Topology.Topology()
        graph = top.assign_distances_grid(graph, pythagorus=False, harvesine=True)
        nx.set_node_attributes(graph, dict(self.grid_graph.nodes.data()))
        
        return graph
    
    def check_bridges(self, graph, k=2):
        """
        Method to check that not a single edge cut can cut the given
        graph into two or more components.
        :param graph:   graph to check
        :param k:       number of edge connectivity between all components
        :return:        Boolean - True or False
        """
        bridge_components = list(nx.k_edge_components(graph, k=k))
        if len(bridge_components) > 1:
            return False
        else:
            return True

    def check_min_degree(self, graph, min_degree=2):
        """
        Method to check whether minimum degree present in graph.
        :param graph:       graph to check
        :param min_degree:  minimum degree to obey
        :return:            Boolean - True or False
        """
        for item in graph.degree:
            #   logging.debug(item)
            if item[1] < min_degree:
                return False

        return True

    def get_average_throughput_sum(self, graph, k=5, weighted="weight"):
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
            avg_T += 2*50e9*np.log2(1+avg_snr)
        return avg_T

    def objective(self, graph_vector):
        objective_value = 0
        # take vector
        # create nx.graph
        graph = self.build_graph_from_vector(graph_vector)
        edges = graph.number_of_edges()
        total_length = np.array([graph[s][d]["weight"]*80 for s,d in graph.edges]).sum()
#         print(graph.edges)
#         print(graph.nodes)
#         if nx.is_connected(graph) and len(list(graph.edges)) == self.E and self.top.check_bridges(graph) and self.top.check_min_degree(graph):
        if self.edge_limit is not None:
            if edges <= self.edge_limit and nx.is_connected(graph) and self.check_min_degree(graph) and self.check_bridges(graph):
                try:
                # objective_value = nt.Tools.get_demand_weighted_cost_custom_single(graph, self.T_c, self.alpha, self.gamma)
                    h = nt.Tools.get_h_brute_force(graph)
                    t = get_average_throughput_sum(graph)
                    objective_value = h*t
                except:
                    traceback.print_exc()
                
            else:
                objective_value += 1000
        elif self.length_limit is not None:
            if total_length <= self.length_limit:
                N = len(graph.nodes())
                E = len(graph.edges())
                alpha = E/N/(N-1)*2
                DWC_structure = nt.Tools.get_demand_weighted_cost([[graph,0]], self.T_c, self.alpha,penalty_num=1000)[0]
                DWC_distance = nt.Tools.get_demand_weighted_cost_distance([[graph, 1]], self.T_c, self.alpha)[0]
                objective_value = alpha*DWC_distance + (1-alpha)* DWC_structure
            else:
                objective_value+=1000

        return objective_value
    
    def add_random_greedy_edge(self, graph):
        complete_graph = nx.convert_node_labels_to_integers(nx.complete_graph(len(graph)), first_label=1)
        add_edges = [edge for edge in complete_graph.edges if edge not in graph.edges]
        u,v = random.choice(add_edges)
        
        graph.add_edge(u,v)
        return graph

    def pop_initial(self):
        

        initial_pop = []
        
        graph = generate_spatial_circle(self.grid_graph)
        for i in range(self.algorithm_param['population_size']):
            graph_copy = deepcopy(graph)
            for i in range(self.E_a):
                graph_copy = self.add_random_greedy_edge(graph_copy)
            initial_pop.append(graph_copy)
        

        initial_pop = [nx.to_numpy_array(graph)[np.triu_indices(len(graph), k=1)].flatten().tolist() for graph in initial_pop]
        
        return initial_pop

    def run_ga(self):
        # self.varbound = np.array([[1,self.N]]*int(self.N-2))
        self.model = ga(function=self.objective, dimension=self.dimension, variable_type='bool',
                         algorithm_parameters=self.algorithm_param, convergence_curve=False)
        if self.initial_pop == "random":
            self.model.run()
        elif self.initial_pop == "spatial_circle":
            pop = self.pop_initial()
            self.model.run(pop)
        best_solution = self.get_solution()
        objective_value = self.model.output_dict["function"]
        solution_report = self.model.report
#         print(solution_report)
        return {"graph":best_solution, "objective_value":objective_value,'solution_report':solution_report}

    def get_solution(self):
        graph_vector = self.model.output_dict["variable"]
        self.solution_graph = self.build_graph_from_vector(graph_vector)

        return self.solution_graph
    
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
    # topology_generator = nt.Topology.Topology()
    # new_graph = topology_generator.assign_distances_grid(new_graph, harvesine=True)
    return new_graph

@ray.remote
def run_ga_parralel(grid_graph, E_a, T_c, alpha, pop_size=50, iter_num=10, ind=None, plotting=False, actor=None, gamma=0.5, initial_pop="random"):
    edge_limit = len(grid_graph)+E_a
    ptd_ga = genetic_algorithm_ptd(len(grid_graph), T_c, alpha, grid_graph, E_a, edge_limit=edge_limit, 
                                   pop_size=pop_size, iter_num=iter_num, gamma=gamma,initial_pop=initial_pop)
    ga_sol = ptd_ga.run_ga()
    print(ga_sol)
    graph = ga_sol["graph"]
    print(graph)
    if plotting:
        pos = nt.Plotting.get_pos(graph)
        fig = nx.draw(graph, pos, with_labels=True, node_size=10)
        plt.savefig("/home/uceeatz/Code/core-network-simulations/thesis/ptd/simulations/figures/ga/ga_n_{}_i_{}.png".format(len(graph), ind))
        plt.close(fig)
    if actor:
        actor.update.remote(1)
    return ga_sol



if __name__ == "__main__":
    alpha=100
    conn = 0.15
    gamma = 0.0
    traffic_skew=0.0
    alpha_list = [1,1,1,1,1]
    pop_size=1000
    iter_num=500
    init_pop = "spatial_circle"
    graph_list = nt.Database.read_topology_dataset_list("TopologyDesignDB", "node_locations_ds_3", "index", "T_c", find_dic={"nodes":{"$lte":20}}, node_data=True)
    graph_loc, _id, ind, T_c = graph_list[3]
    calculate_edge_num = lambda n, conn: int(((n * (n - 1)) / 2)*conn)
    
    E_a = calculate_edge_num(len(graph_loc), conn) - len(graph_loc)
    print("E_a: {}".format(E_a))
    # ray.shutdown()
    # ray.init()
    hostname = "128.40.41.48"
    port = 7112
    ray.init(address='{}:{}'.format(hostname, port), _redis_password='5241590000000000', dashboard_port=8265, 
                ignore_reinit_error=True)
    pb = nt.Tools.ProgressBar(len(graph_list))
    actor = pb.actor
    
    tasks = [run_ga_parralel.remote(graph, calculate_edge_num(len(graph), conn) - len(graph), nt.Demand.Demand.create_skewed_demand(graph, traffic_skew).tolist(),alpha_list,pop_size=pop_size, iter_num=iter_num, actor=actor, ind=ind,
                                    plotting=True, gamma=gamma, initial_pop=init_pop) 
             for ind, (graph, _id, index, T_c) in enumerate(graph_list)]
    pb.print_until_done()
    solutions =ray.get(tasks)
    solutions = [(sol["graph"], sol["objective_value"], sol["solution_report"], index, nt.Demand.Demand.create_skewed_demand(graph, traffic_skew).tolist()) for sol, (graph, _id, index, T_c) in zip(solutions, graph_list)]
    for graph, dwc, report, index, T_c in solutions:
        

        nt.Database.insert_graph(graph, "TopologyDesignDB", "ga_cut_ds_3", node_data=True, use_pickle=True, ga_timestamp=datetime.utcnow(), 
                                    run_by="uceeatz", index=index, T_c=nt.Demand.Demand.create_skewed_demand(graph, traffic_skew).tolist(),  dwc=dwc, ga_solution_report=report,
                                    traffic_skew=traffic_skew,
                                    cut_score=nt.Tools.get_h_brute_force(graph)*get_average_throughput_sum(graph),
                                    dwc_inputs={"alpha": alpha_list,
                                                "gamma":gamma,
                                                "dwc_function":"get_demand_weighted_cost_custom_single"},
                                    ga_params={'max_num_iteration': iter_num,
                                                'population_size':pop_size,
                                                'mutation_probability':0.1,
                                                'elit_ratio': 0.01,
                                                'crossover_probability': 0.8,
                                                'parents_portion': 0.3,
                                                'crossover_type':'uniform',
                                                'max_iteration_without_improv':None, 
                                                "initial_pop":init_pop}, 
                                                )

    
