import NetworkToolkit as nt
import networkx as nx
import numpy as np
# import copy
# import matplotlib.pyplot as plt
# import sklearn.linear_model as lm
# import sklearn
# import time
# from operator import itemgetter
from geneticalgorithm_custom import geneticalgorithm as ga
import ray
from tqdm import tqdm
import random
from copy import deepcopy
import matplotlib.pyplot as plt
from datetime import datetime
import traceback
# from .. import utils
# import pandas as pd
# import dask
# from scipy.stats import spearmanr as spearman
# from scipy.stats import kendalltau
# import random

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
    def __init__(self, N, T_c, alpha,grid_graph, E_a, length_limit=None, gamma=0.5, edge_limit=None, pop_size=500, iter_num=500,
                 add_set_size=100):
        self.E = N + E_a
        self.E_a = E_a
        self.add_set_size = add_set_size
        self.gamma=gamma
        self.edge_limit = edge_limit
        # print("self edge limit: {}".format(self.edge_limit))
        self.dimension = self.add_set_size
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
        self.circle_graph = generate_spatial_circle(self.grid_graph)
        self.length_limit = length_limit

        self.add_edges = self.find_edge_set(size=self.add_set_size, gamma=self.gamma, alpha=self.alpha)
        

    def find_edge_set(self, size=100, gamma=0.5, alpha=[1.0, 0.8, 0.6, 0.4, 0.2]):
        graph = deepcopy(self.circle_graph)
        top = nt.Topology.Topology()
        
        # print("finding edge set")
        # complete_graph = nx.convert_node_labels_to_integers(nx.complete_graph(len(graph)), first_label=1)
        # add_edges = [edge for edge in complete_graph.edges if edge not in graph.edges]
        # edge_set = add_edges[:self.add_set_size]
        edge_set = []
        for i in tqdm(range(size), desc="finding edge set"):
            complete_graph = nx.convert_node_labels_to_integers(nx.complete_graph(len(graph)), first_label=1)
            add_edges = [edge for edge in complete_graph.edges if edge not in graph.edges]
            edge_dwc_scores = []
            
            for u,v in add_edges:
                graph.add_edge(u,v)
                graph = top.assign_distances_grid(graph, harvesine=True)
                # dwc_add = nt.Tools.get_demand_weighted_cost_combined_single(graph, T_c, [1])
                dwc_add = nt.Tools.get_demand_weighted_cost_custom_single(graph, self.T_c, alpha, gamma)
                graph.remove_edge(u,v)
                edge_dwc_scores.append(dwc_add)
            ind_sorted = np.argsort(edge_dwc_scores)
            graph.add_edge(*add_edges[ind_sorted[0]])
            edge_set.append(add_edges[ind_sorted[0]])
        
        return edge_set

        
    
    def build_graph_from_vector(self, graph_vector):
        add_edges_list = []
        for ind,i in enumerate(graph_vector):
            if i == 1:
                add_edges_list.append(self.add_edges[ind])
            
        
        graph = deepcopy(self.circle_graph)
        # graph.add_nodes_from(list(range(1,self.N+1)))
        graph.add_edges_from(add_edges_list)
        # print(graph.number_of_edges())
        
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
                objective_value = nt.Tools.get_demand_weighted_cost_custom_single(graph, self.T_c, self.alpha, self.gamma)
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
            
            edges = random.sample(self.add_edges, self.E_a)
            edges_ind = [self.add_edges.index(edge)for edge in edges] 
            pop_vector = [0 for i in range(self.add_set_size)]
            for ind in edges_ind:
                pop_vector[ind] = 1
            initial_pop.append(pop_vector)    
                
        
        

        # initial_pop = [nx.to_numpy_array(graph)[np.triu_indices(len(graph), k=1)].flatten().tolist() for graph in initial_pop]
        
        return initial_pop

    def run_ga(self):
        # self.varbound = np.array([[1,self.N]]*int(self.N-2))
        self.model = ga(function=self.objective, dimension=self.dimension, variable_type='bool',
                         algorithm_parameters=self.algorithm_param, convergence_curve=False)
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
    top = nt.Topology.Topology()
    new_graph = top.assign_distances_grid(new_graph, pythagorus=False, harvesine=True)
    # topology_generator = nt.Topology.Topology()
    # new_graph = topology_generator.assign_distances_grid(new_graph, harvesine=True)
    return new_graph

@ray.remote
def run_ga_parralel(grid_graph, E_a, T_c, alpha, pop_size=50, iter_num=10, ind=None, plotting=False, actor=None, add_set_size=100, 
                    gamma=0.5):
    try:
        edge_limit = len(grid_graph)+E_a
        print(edge_limit)
        ptd_ga = genetic_algorithm_ptd(len(grid_graph), T_c, alpha, grid_graph, E_a, edge_limit=edge_limit, 
                                    pop_size=pop_size, iter_num=iter_num, add_set_size=add_set_size, gamma=gamma)
        ga_sol = ptd_ga.run_ga()
        print(ga_sol)
        graph = ga_sol["graph"]
        print(graph)
        if plotting:
            pos = nt.Plotting.get_pos(graph)
            fig = nx.draw(graph, pos, with_labels=True, node_size=10)
            plt.savefig("/home/uceeatz/Code/core-network-simulations/thesis/ptd/simulations/figures/ga_greedy/ga_n_{}_i_{}.png".format(len(graph), ind))
            plt.close(fig)
        if actor:
            actor.update.remote(1)
    except Exception as err:
        traceback.print_exc()
    return ga_sol



if __name__ == "__main__":
    alpha=100
    conn = 0.15
    gamma = 1.0
    alpha_list = [1,1,1,1,1]
    graph_list = nt.Database.read_topology_dataset_list("TopologyDesignDB", "node_locations_ds_3", "index", "T_c", find_dic={"nodes":{"$lte":20}}, node_data=True, 
                                                        max_count=110)
    # graph_loc, _id, ind, T_c = graph_list[3]
    calculate_edge_num = lambda n, conn: int(((n * (n - 1)) / 2)*conn)
    
    # E_a = calculate_edge_num(len(graph_loc), conn) - len(graph_loc)
    print("graph list len: {}".format(len(graph_list)))
    # graph, calculate_edge_num(len(graph), conn) - len(graph), T_c,[1, 0.8, 0.6, 0.4, 0.2],pop_size=1000, iter_num=500
    # ptd_ga = genetic_algorithm_ptd(len(graph_loc), T_c, [1, 0.8, 0.6, 0.4, 0.2], graph_loc, 8, edge_limit=28, 
    #                                pop_size=100, iter_num=10, add_set_size=100)
    # ga_sol = ptd_ga.run_ga()
    # print(graph_loc)
    # print(ga_sol["graph"])
    # exit()
    hostname = "128.40.41.48"
    port = 7112
    ray.init(address='{}:{}'.format(hostname, port), _redis_password='5241590000000000', dashboard_port=8265, 
                ignore_reinit_error=True)
    pb = nt.Tools.ProgressBar(len(graph_list))
    actor = pb.actor
    
    tasks = [run_ga_parralel.remote(graph, calculate_edge_num(len(graph), conn) - len(graph), T_c,alpha_list,pop_size=100, iter_num=100, actor=actor, ind=ind,
                                    plotting=True, add_set_size=100, gamma=gamma) 
             for ind, (graph, _id, index, T_c) in enumerate(graph_list)]
    
    pb.print_until_done()
    solutions =ray.get(tasks)
    solutions = [(sol["graph"], sol["objective_value"], sol["solution_report"], index, T_c) for sol, (graph, _id, index, T_c) in zip(solutions, graph_list)]
    for graph, dwc, report, index, T_c in solutions:
        

        nt.Database.insert_graph(graph, "TopologyDesignDB", "ga_greedy_dwc_ds_3", node_data=True, use_pickle=True, ga_timestamp=datetime.utcnow(), 
                                    run_by="uceeatz", index=index, T_c=T_c,  dwc=dwc, ga_solution_report=report, add_set_size=50,
                                    dwc_inputs={"alpha": alpha_list,
                                                "gamma":gamma,
                                                "dwc_function":"get_demand_weighted_cost_custom_single"},
                                    ga_params={'max_num_iteration': 500,
                                                'population_size':100,
                                                'mutation_probability':0.1,
                                                'elit_ratio': 0.01,
                                                'crossover_probability': 0.8,
                                                'parents_portion': 0.3,
                                                'crossover_type':'uniform',
                                                'max_iteration_without_improv':None}, 
                                                )

    
