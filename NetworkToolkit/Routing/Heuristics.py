from .Tools import *
from ..Tools import *
# from ..c_tools import *
#from ..c_tools import *
import networkx as nx
import numpy as np
import pandas as pd
import logging
import platform

#if platform.system() != ('Windows' and 'Darwin'):
#    from archive.c_tools import *

# import Heuristics_c
logging.basicConfig(level=logging.INFO)

def to_dB(x):
    return 10*np.log10(x)
def to_norm(x):
    return (10**(x/10))
def argmin(a):
    return min(range(len(a)), key=lambda x: a[x])
reverse_path = lambda path_core: [((d, s), core) for (s, d), core in path_core[::-1]]

class Heuristics():
    def __init__(self, graph, channels, channel_bandwidth, ksp=None):
        self.graph = graph
        self.channels = channels
        self.channel_bandwidth = channel_bandwidth
        self.ksp=ksp
        self.ksp_dict = {}


    def k_SP_FF(self, traffic_matrix_connection_requests, e=0, k=1, rwa_assignment_previous=None):
        """
        Method that implements the k shortest path first fit algorithm for RWA.
        :param traffic_matrix_connection_requests: NxN matrix of connections to be established
        :param e: k+e length paths to be used
        :return: rwa assignment - dictionary
        """
        k_SP = get_k_shortest_paths_MNH(self.graph, e=e, k=k)
        LA = self.k_SP_LA(self.graph, k_SP, traffic_matrix_connection_requests)
        rwa_assignment = self.FF_WA(self.graph, LA, self.channels, self.channel_bandwidth, rwa_assignment_previous=rwa_assignment_previous)
        return rwa_assignment

    def k_sp_to_s_d_pairs_with_traffic(self, ksp, traffic_matrix_connections_requests):
        """

        :param ksp:
        :param traffic_matrix_connections_requests:
        :return:
        """
        ksp = list(map(lambda x: (x[0][0], x[0][1], x[1]), ksp))
        s_d_pairs_with_traffic = []
        for item in ksp:
            s_d_pairs_with_traffic+=[[tuple_item for tuple_item in item]] * int(traffic_matrix_connections_requests[item[0] - 1, item[1] - 1])
        # s_d_pairs_with_traffic = [[tuple_item for tuple_item in item]*int(traffic_matrix_connections_requests[item[0]-1, item[1]-1])
        #                           for item in ksp]
        # print(s_d_pairs_with_traffic)
        return s_d_pairs_with_traffic

    def get_s_d_with_traffic(self, graph, traffic_matrix_connection_requests,  connection_pairs, e=0, k=1, symetric=True,weight = None):
        """
        Method that sees wheteher a traffic matrix or connection pairs are inputted and outputs a list of source
        destination pairs with their k-shortest paths.
        :param traffic_matrix_connection_requests: numpy traffic matrix
        :param connection_pairs: list of connection pairs
        :param e: the number of hops larger than the shortest path to allow
        :param k: k shortest paths to choose
        :return: list of [[s, d, [ksp]]]
        """
        if traffic_matrix_connection_requests is not None:
            if self.ksp is None:
                k_SP = get_k_shortest_paths_MNH(graph, e=e, k=k, weight = weight)
                # print(k_SP)
                if not symetric:
                    k_SP_reverse = [(item[0][::-1], [path[::-1] for path in item[1]]) for item in k_SP]
                    k_SP = k_SP + k_SP_reverse
                    # print(k_SP)
            else:
                k_SP = self.ksp
            s_d_pairs_with_traffic = self.k_sp_to_s_d_pairs_with_traffic(k_SP, traffic_matrix_connection_requests)
        elif connection_pairs is not None:
            # k_sp_dict = {}
            # for s,d in graph.edges:
            #     k_sp_dict[(s,d)] = k_shortest_paths(self.graph, s, d, k,
            #                             weight="weight")
            #     k_sp_dict[(d,s)] = k_shortest_paths(self.graph, d, s, k,
            #                                        weight="weight")

            s_d_pairs_with_traffic = []
            for s, d in connection_pairs:  # iterate over the connection pairs
                if self.ksp is None:

                    if (s,d) in self.ksp_dict.keys():
                        k_sp = self.ksp_dict[(s,d)]  # find the k-shortest paths for the source destination pair
                    else:
                        k_sp = k_shortest_paths(self.graph, s, d, k,
                                            weight="weight")
                        self.ksp_dict[(s, d)] = k_sp
                else:
                    k_sp = self.ksp[(s,d)]
                s_d_pairs_with_traffic.append((s, d, k_sp))  # append these to the list with the kshortest paths
        return s_d_pairs_with_traffic

    def rwa_init_multicore(self, graph, previous_rwa, cores=1, symetric=True):
        """

        :param previous_rwa:
        :return:
        """
        if previous_rwa is not None:
            rwa_assignment = previous_rwa
            W_multicore = {i:np.zeros((len(list(graph.edges)), self.channels)) for i in range(cores)}
            for wavelength in rwa_assignment:
                for path in rwa_assignment[wavelength]:
                    for edge, core in path:
                        W_multicore[core] = self.add_wavelength_path_to_W(graph, W_multicore[core], edge, wavelength, symetric=symetric)



        else:
            rwa_assignment = {wavelength:[] for wavelength in range(self.channels)}
            W_multicore = {i:np.zeros((len(list(graph.edges)), self.channels)) for i in range(cores)}

        return rwa_assignment, W_multicore

    def sp_ff_paths(self, paths, W):
        """

        :param paths:
        :param W:
        :return:
        """
        path_wavelength = np.zeros((len(paths),), dtype=int)
        path_len = np.zeros((len(paths),), dtype=int)
        paths_wavelengths = []
        for index, path in enumerate(paths):  # try every path
            # path_edges = nodes_to_edges(path)
            # for item in path
            FF = self.FF_return(self.graph, self.channels, W, path)  # find wavelength
            path_wavelength[index] = FF  # find the wavelength number for FF for each path
            paths_wavelengths.append((path, FF))
            if FF > self.channels:
                # logging.debug(FF)
                # logging.debug(self.channels)
                # logging.debug(path_len)
                pass
            elif FF <= self.channels:
                path_len[index] = len(path)

        # path_wavelength = path_wavelength[np.where(path_len != 0)]
        # paths = np.asarray(item[2])[np.where(path_len != 0)]
        paths_wavelengths = np.asarray(paths_wavelengths)[np.where(path_len != 0)]
        path_len = path_len[np.where(path_len != 0)]
        return path_len, paths_wavelengths

    def edge_assignment_multicore_init(self, graph, rwa_assignment, cores=1, symetric=True):
        """

        :param rwa_assignment:
        :param cores:
        :return:
        """
        if symetric:
            edge_assignment = {(s,d):{core:[] for core in range(cores)} for s,d in graph.edges}
            edge_assignment_reverse = {(d,s):{core:[] for core in range(cores)} for s,d in graph.edges}
            edge_assignment = {**edge_assignment, **edge_assignment_reverse}
        else:
            edge_assignment = {(s,d):{core:[] for core in range(cores)} for s,d in graph.edges}



        for wavelength in rwa_assignment:
            for path in rwa_assignment[wavelength]:
                for edge, core in path:
                    # core = rwa_assignment[wavelength][path][edge]
                    if symetric:
                        edge_assignment[edge][core].append(wavelength)
                        edge_assignment[(edge[-1],edge[0])][core].append(wavelength)
                    else:
                        edge_assignment[edge][core].append(wavelength)

        # edge_assignment_vector = [[[[0]+list(map(lambda x: x+1, edge_assignment[(i,j)][core])) if (i,j) in edge_assignment.keys() and core in edge_assignment[(i,j)].keys() else [0]
        #                             for core in range(cores)]
        #                          for j in range(len(graph))] for i in range(len(graph)) ]




        return edge_assignment




    def xt_rerouting(self, graph, rwa, additional_id_info, xt_matrix, edge_assignment, xt_threshold, e=0, k=1,
                     xt_rerouting_theshold=0.75, xt_threshold_request_requirement=20, cores=1, xt_reduction_theshold=0.5,
                     weight="weight", channels=156, symetric=False):

        # Method that implements re-routing of lightpaths at a certain threshold, for a certain amount of lightpaths

        # make a list of the requests and their info
        # print(additional_id_info)
        print("rerouting")
        xt_path_list = [(_id, additional_id_info[_id]["path"], additional_id_info[_id]["wavelength"], additional_id_info[_id]["xt_acc"])
                        for _id in additional_id_info]
        # lambda method to return True if xt is 0.75 of threshold for a path
        check = lambda x: True if x[3] >= xt_rerouting_theshold*xt_threshold else False

        # filter the paths and check whether 10% of the paths are above the 0.75 threshold level and the either perform re-routing or not
        xt_path_list = list(filter(check, xt_path_list))
        if len(xt_path_list) >= xt_threshold_request_requirement:
            xt_path_list = sorted(xt_path_list, key=lambda x: x[3])[:xt_threshold_request_requirement]
        else:
            xt_path_list = sorted(xt_path_list, key=lambda x: x[3])
        for _id, path, wavelength_past, xt_acc_past in xt_path_list:
            rwa[wavelength_past].remove(path)  # remove the path from the rwa (to find a new one)
        edge_assignment = self.edge_assignment_multicore_init(graph, rwa, cores=cores,
                                                              symetric=symetric)
        # do rerouting
        for _id, path, wavelength_past, xt_acc_past in xt_path_list:
            xt_acc_flag=False # setting xt acc flag
            allocated=False
            s, d = path[0][0][0], path[-1][0][1]
            ksp = k_shortest_paths(graph, s, d, k, weight=weight) # finding the ksp paths
            for k_path in ksp:
                min_xt_value = 1000
                min_wave_value = 0
                for wavelength in range(channels):
                    chosen_cores = []
                    for so,de in nodes_to_edges(k_path):
                        occupied_cores = [core for core in range(cores) if
                                          wavelength in edge_assignment[(so, de)][core]]
                        if len(occupied_cores) == 0:
                            chosen_cores.append(0)
                        elif len(occupied_cores) == cores:
                            break
                        else:
                            chosen_cores = self.choose_core(graph, so,de, chosen_cores, xt_matrix, occupied_cores, cores=cores)
                            chosen_path = [edge for edge,core in path][:len(chosen_cores)]
                            # print(chosen_path)
                            # print(chosen_cores)
                            # print([(edge, core) for edge, core in zip(chosen_path, chosen_cores)])
                            _xt_acc = self.calculate_xt_path(
                                [(edge, core) for edge, core in zip(chosen_path, chosen_cores)], wavelength,
                                edge_assignment, xt_matrix, graph, cores=cores)

                            if _xt_acc > xt_threshold:
                                xt_acc_flag = True
                                break
                            # ------------------------------- METHOD ------------------------------- #
                            # Check the XT of the other paths with this path
                            if not self.check_other_paths_xt(graph, chosen_path, chosen_cores, rwa,
                                                             wavelength, xt_threshold, xt_matrix,
                                                             edge_assignment, cores=cores):
                                # if not check_other_paths_xt_c(graph_copy, chosen_path, chosen_cores, rwa_assignment,
                                #                                  wavelength, cross_talk_threshold, cross_talk_matrix,
                                #                                  edge_assignment, cores):
                                xt_acc_flag = True
                                break
                    if len(k_path) == len(chosen_cores) and not xt_acc_flag:
                        xt_acc_new = self.calculate_xt_path([(edge, core) for edge, core in zip(chosen_path, chosen_cores)], wavelength,
                                edge_assignment, xt_matrix, graph, cores)
                        if xt_acc_new <= xt_reduction_theshold*xt_acc_past:
                            allocated=True
                            wavelength_allocated=wavelength
                            break
                        else:
                            if min_xt_value > xt_acc_new:
                                min_xt_value = xt_acc_new
                                min_wave_value = wavelength
                                min_path_value = [(edge, core) for edge, core in zip(chosen_path, chosen_cores)]



                if allocated:
                    rwa[wavelength_allocated].append([(edge, core) for edge, core in zip(chosen_path, chosen_cores)])
                    break
                elif min_xt_value < xt_acc_past:
                    rwa[min_wave_value].append(min_path_value)
                    allocated=True
                    break
            if not allocated:
                rwa[wavelength_past].append(path)
            edge_assignment = self.edge_assignment_multicore_init(graph, rwa, cores=cores,
                                                                  symetric=symetric)



    def check_other_paths_xt(self,graph, chosen_path, chosen_cores, rwa_assignment, wavelength, xt_threshold, xt_matrix, edge_assignment, cores=1):
        # from .. import Heuristics_c
        path_core_set = rwa_assignment[wavelength]
        # path_set = [[edge for edge, core in path] for path in path_core_set]
        path_core_set = [path for path in path_core_set if
                         any(edge in chosen_path for edge, core in path)]
        for occ_path in path_core_set:
            # for edge, core in path:
            xt_acc = self.calculate_xt_path(occ_path, wavelength, edge_assignment, xt_matrix, graph, cores)
            # Heuristics_c.calculate_xt_path_c(path, wavelength, edge_assignpment, xt_matrix, graph, cores)
            # xt_acc = self.calculate_xt_path(occ_path, wavelength, edge_assignment,
            #                                 xt_matrix, graph, cores=cores)
            occ_dict = {edge: core for edge, core in occ_path}
            occ_edges = [edge for edge, core in occ_path]
            intersect = list(set(occ_edges).intersection(set(chosen_path)))
            for edge in intersect:
                edge_idx = chosen_cores[chosen_path.index(edge)]
                occ_edge_idx = occ_dict[edge]
                xt_matrix_val = xt_matrix[edge_idx][occ_edge_idx] * 80.0 * \
                                graph[edge[0]][edge[1]]["weight"]
                xt_acc += xt_matrix_val
                if xt_acc > xt_threshold:
                    return False
        return True

    def choose_core(self, graph, s, d, chosen_cores, xt_matrix, occupied_cores, cores=1):
        non_occupied_cores = set(range(cores)) ^ set(occupied_cores)
        cross_talk = [sum([xt_matrix[core][other_core] * graph[s][d]["weight"] * 80
                           for other_core in occupied_cores]) for core in non_occupied_cores]

        min_xt_ind = np.argmin(cross_talk)
        chosen_cores.append(list(non_occupied_cores)[min_xt_ind])
        return chosen_cores

    def ff_k_sp_multicore_revised(self, traffic_matrix_connection_requests=None, e=0, k=1, order_aware=False,
                                  sort_length=False, rwa_assignment_previous=None, return_blocked=False,
                                  random_sorting=False, connection_pairs=None, _ids=None, save_ids=False,
                                  cross_talk_matrix=None,
                                  cross_talk_threshold=None, cores=1, return_blocked_xt=False, xt_dict=None,
                                  symetric=True, reroute=False, lightpath_dict=None):

        print("started!!!")

        if not symetric:
            graph_copy = nx.to_directed(self.graph)
        else:
            graph_copy = self.graph
        s_d_pairs_with_traffic = self.get_s_d_with_traffic(graph_copy, traffic_matrix_connection_requests,
                                                           connection_pairs, k=k,
                                                           e=e, symetric=symetric, weight='weight')
        rwa_assignment, W_multicore = self.rwa_init_multicore(graph_copy, rwa_assignment_previous, cores=cores,
                                                              symetric=symetric)
        edge_assignment = self.edge_assignment_multicore_init(graph_copy, rwa_assignment, cores=cores,
                                                              symetric=symetric)
        if random_sorting: random.shuffle(s_d_pairs_with_traffic)
        blocked_connections = 0
        blocked_conn_xt = 0
        blocked_ids = []
        weights = [[0 for i in range(len(graph_copy))] for i in range(len(graph_copy))]
        for s, d in graph_copy.edges:
            weights[s - 1][d - 1] = graph_copy[s][d]["weight"]
        weights = np.asarray(weights, dtype=np.float64)
        if reroute and lightpath_dict is not None:
            self.debug_calculate_xt_id(lightpath_dict, edge_assignment, cross_talk_matrix, cross_talk_threshold,
                                       weights, cores=cores, graph=graph_copy)
            self.xt_rerouting(graph_copy, rwa_assignment, lightpath_dict, cross_talk_matrix, edge_assignment,
                              cross_talk_threshold,
                              e=e, k=k, cores=cores, symetric=symetric)
            additional_id_info = lightpath_dict
        else:
            # self.debug_calculate_xt_id(lightpath_dict, edge_assignment, cross_talk_matrix, cross_talk_threshold,
            #                            weights, cores=cores)
            additional_id_info = lightpath_dict

        for idx, item in enumerate(s_d_pairs_with_traffic):  # loop over all equal cost paths according to demand matrix
            for wavelength in range(self.channels):
                for path in item[2]:
                    _xt_acc = 0
                    allocated = False
                    xt_acc_flag = False
                    accumulated_xt = []
                    chosen_cores = []
                    path_edges = nodes_to_edges(path)  # find the edges in the path
                    for s, d in path_edges:
                        occupied_cores = [core for core in range(cores) if wavelength in edge_assignment[(s, d)][core]]
                        # print(occupied_cores)
                        if len(occupied_cores) == 0:
                            chosen_cores.append(0)
                        elif len(occupied_cores) == cores:
                            break
                        else:
                            non_occupied_cores = set(range(cores)) ^ set(occupied_cores)
                            cross_talk = [sum([cross_talk_matrix[core][other_core] * graph_copy[s][d]["weight"] * 80 for
                                               other_core in occupied_cores]) for core in non_occupied_cores]
                            accumulated_xt.append(min(cross_talk))
                            if sum(accumulated_xt) > cross_talk_threshold:
                                xt_acc_flag = True
                                break
                            else:
                                _xt_acc = sum(accumulated_xt)
                            # min_xt_ind = np.argmin(cross_talk)
                            min_xt_ind = argmin(cross_talk) # CHANGE FINE
                            chosen_cores.append(list(non_occupied_cores)[min_xt_ind])
                            # print(occupied_cores)
                            # print(xt_dict)
                            # pot_path = nodes_to_edges(path)
                            chosen_path = nodes_to_edges(path[:len(chosen_cores) + 1])
                            path_core_set = rwa_assignment[wavelength]

                            # path_set = [[edge for edge, core in path] for path in path_core_set]
                            path_core_set = [path for path in path_core_set if
                                             any(edge in chosen_path for edge, core in path)]
                            # if not symetric:
                            #     path_core_set = [(additional_id_info[_id]["path"], additional_id_info[_id]["xt_acc"])
                            #                      for _id in additional_id_info if
                            #                      (additional_id_info[_id]["wavelength"] == wavelength
                            #                       and any([edge in chosen_path for edge, core in
                            #                                additional_id_info[_id]["path"]]))]  # TESTING OPTIMISATION - PENDING 05/07 12:03PM
                            # else:
                            #     path_core_set = [(additional_id_info[_id]["path"], additional_id_info[_id]["xt_acc"])
                            #                      for _id in additional_id_info if
                            #                      (additional_id_info[_id]["wavelength"] == wavelength
                            #                       and (any([edge in chosen_path for edge, core in
                            #                                additional_id_info[_id]["path"]]) ))]
                            #     path_core_set += [(reverse_path(additional_id_info[_id]["path"]), additional_id_info[_id]["xt_acc"])
                            #                          for _id in additional_id_info if
                            #                          (additional_id_info[_id]["wavelength"] == wavelength
                            #                           and any([edge in chosen_path for edge, core in
                            #                                     reverse_path(additional_id_info[_id]["path"])]))]

                            # print("old path core: {} \n"
                            #       "new path core: {} \n".format(path_core_set, path_core_set_new))
                            # print(additional_id_info)
                            # print(rwa_assignment)
                            # assert path_core_set_new == path_core_set
                            for occ_path in path_core_set:
                                # for edge, core in path:
                                xt_acc = self.calculate_xt_path(occ_path, wavelength, edge_assignment,
                                                                cross_talk_matrix, graph_copy, cores=cores)
                                # print("old v new: {} ----- {}".format(xt_acc_old, xt_acc))
                                # assert round(xt_acc, 7) == round(xt_acc_old, 7)
                                occ_dict = {edge: core for edge, core in occ_path}
                                # occ_edges = [edge for edge, core in occ_path]
                                # intersect = list(set(occ_edges).intersection(set(chosen_path)))
                                intersect = list(set(occ_dict.keys()).intersection(set(chosen_path)))
                                for edge in intersect:
                                    edge_idx = chosen_cores[chosen_path.index(edge)]
                                    occ_edge_idx = occ_dict[edge]
                                    xt_matrix_val = cross_talk_matrix[edge_idx][occ_edge_idx] * 80.0 * \
                                                    graph_copy[edge[0]][edge[1]]["weight"]
                                    xt_acc += xt_matrix_val
                                    # for so, de in chosen_path:
                                    #     # print(rwa_assignment)
                                    #     # print(edge_assignment[(so,de)][core])
                                    #     occupied_cores_edge = [core for core in range(cores) if wavelength in edge_assignment[(so,de)][core]]
                                    #     # print(occupied_cores_edge)
                                    #     # print(so, de)
                                    #     for core in occupied_cores_edge:
                                    #         occ_path, xt_acc = xt_dict[((so,de), wavelength, core)]
                                    #         xt_acc = self.calculate_xt_path(occ_path, wavelength, edge_assignment, cross_talk_matrix, graph_copy, cores=cores)
                                    #         occ_dict = {edge:core for edge, core in occ_path}
                                    #         occ_edges = [edge for edge, core in occ_path]
                                    #         intersect = list(set(occ_edges).intersection(set(chosen_path)))
                                    #         for edge in intersect:
                                    #             edge_idx = chosen_cores[chosen_path.index(edge)]
                                    #             occ_edge_idx = occ_dict[edge]
                                    #             xt_matrix_val = cross_talk_matrix[edge_idx][occ_edge_idx]*80.0*graph_copy[edge[0]][edge[1]]["weight"]
                                    #             xt_acc += xt_matrix_val
                                    if xt_acc > cross_talk_threshold:
                                        xt_acc_flag = True
                                        break
                                if xt_acc_flag:
                                    break
                            if xt_acc_flag:
                                break
                        # if xt_acc_flag:
                        #     break

                    if len(path_edges) == len(chosen_cores) and not xt_acc_flag:
                        allocated = True
                        chosen_wavelength = wavelength
                        chosen_path = path

                        break

                if allocated == True:
                    break
            if allocated == False:  # block connection
                blocked_connections += 1
                if xt_acc_flag:
                    blocked_conn_xt += 1
            else:  # accept connection

                edge_core = [(edge, core) for edge, core in zip(path_edges, chosen_cores)]
                for edge, core in edge_core:
                    # if (edge, chosen_wavelength, core) == ((2, 94), 0, 0):
                    #     print("occured")
                    #     exit()
                    if symetric:
                        xt_dict[(edge, chosen_wavelength, core)] = (edge_core, sum(accumulated_xt))
                        xt_dict[((edge[1], edge[0]), chosen_wavelength, core)] = (edge_core, sum(accumulated_xt))
                    else:
                        xt_dict[(edge, chosen_wavelength, core)] = (edge_core, sum(accumulated_xt))
                    occupied_cores = [core for core in range(cores) if wavelength in edge_assignment[edge][core]]
                    for occ_core in occupied_cores:
                        occ_path, xt_acc = xt_dict[(edge, wavelength, occ_core)]

                        occ_dict = {edge: c for edge, c in occ_path}
                        occ_edges = [edge for edge, c in occ_path]
                        intersect = list(set(occ_edges).intersection(set(nodes_to_edges(chosen_path))))
                        chosen_path_edges = nodes_to_edges(chosen_path)
                        # print(chosen_path)
                        # print(intersect)
                        for i_edge in intersect:
                            xt_acc += cross_talk_matrix[chosen_cores[chosen_path_edges.index(i_edge)]][
                                          occ_dict[i_edge]] * graph_copy[i_edge[0]][i_edge[1]]["weight"] * 80.0

                        # for j_edge, _core in occ_path:
                        if symetric:
                            xt_dict[(edge, chosen_wavelength, occ_core)] = (occ_path, xt_acc)
                            xt_dict[((edge[1], edge[0]), chosen_wavelength, occ_core)] = (occ_path, xt_acc)
                        else:
                            xt_dict[(edge, chosen_wavelength, occ_core)] = (occ_path, xt_acc)

                # for edge, core in zip(path_edges, chosen_cores):
                if symetric:
                    rwa_assignment[chosen_wavelength].append(edge_core)
                    rwa_assignment[chosen_wavelength].append(reverse_path(edge_core))
                else:
                    rwa_assignment[chosen_wavelength].append(edge_core)

                # for edge, core in zip(path_edges, chosen_cores):  # add core and edges and wavelength to W matrix
                #     W_multicore[core] = self.add_wavelength_path_to_W(graph_copy, W_multicore[core], edge,
                #                                                       chosen_wavelength)
                if save_ids:
                    # if symetric:
                    additional_id_info[int(_ids[idx])] = {"path": edge_core,
                                                          "wavelength": chosen_wavelength,
                                                          "source": chosen_path[0],
                                                          "destination": chosen_path[-1],
                                                          "xt_acc": _xt_acc}
                        # additional_id_info[int(_ids[idx])] = {"path": edge_core,
                        #                                       "wavelength": chosen_wavelength,
                        #                                       "source": chosen_path[0],
                        #                                       "destination": chosen_path[-1],
                        #                                       "xt_acc": _xt_acc}



                edge_assignment = self.edge_assignment_multicore_init(graph_copy, rwa_assignment, cores=cores,
                                                                      symetric=symetric)
                # self.debug_calculate_xt_id(lightpath_dict, edge_assignment,
                #                            cross_talk_matrix,
                #                            cross_talk_threshold,
                #                            weights, cores=cores, graph=graph_copy)
                # self.debug_calculate_xt_id(additional_id_info, edge_assignment, cross_talk_matrix, cross_talk_threshold,
                #                            graph_copy, cores=cores)

        if return_blocked and not save_ids and return_blocked_xt:
            return rwa_assignment, blocked_connections, blocked_conn_xt, xt_dict
        elif return_blocked and not save_ids:
            return rwa_assignment, blocked_connections, xt_dict
        elif return_blocked and save_ids:
            return rwa_assignment, blocked_connections, additional_id_info, xt_dict
        else:
            return rwa_assignment, xt_dict

    def ff_k_sp_multicore_revised_new(self, traffic_matrix_connection_requests=None, e=0, k=1, order_aware=False,
                         sort_length=False, rwa_assignment_previous=None, return_blocked=False,
                         random_sorting=False, connection_pairs=None, _ids=None, save_ids=False, cross_talk_matrix=None,
                         cross_talk_threshold=None, cores=1, return_blocked_xt=False, symetric=True, reroute=False,
                         lightpath_dict=None, xt_dict=None):

        # print("started!!!")
        # import time
        reverse_path = lambda path_core: [((d,s), core) for (s,d), core in path_core[::-1]]
        if not symetric:
            graph_copy = nx.to_directed(self.graph)
        else:
            graph_copy = self.graph
        s_d_pairs_with_traffic = self.get_s_d_with_traffic(graph_copy, traffic_matrix_connection_requests, connection_pairs, k=k,
                                                        e=e, symetric=symetric, weight = 'weight')
        rwa_assignment, W_multicore = self.rwa_init_multicore(graph_copy, rwa_assignment_previous, cores=cores, symetric=symetric)
        # rwa_assignment = rwa_assignment_previous
        edge_assignment= self.edge_assignment_multicore_init(graph_copy, rwa_assignment, cores=cores, symetric=symetric)
        if random_sorting: random.shuffle(s_d_pairs_with_traffic)
        # weights = nx.to_numpy_matrix(graph_copy, weight='weight')
        # print(list(graph_copy.edges()))
        weights = [[0 for i in range(len(graph_copy))] for i in range(len(graph_copy))]
        for s,d in graph_copy.edges:
            weights[s-1][d-1] = graph_copy[s][d]["weight"]
        weights = np.asarray(weights, dtype=np.float64)
        # for i in range(len(graph_copy)):
        #     for j in range(len(graph_copy)):
        #         weights[i][j] = graph_copy[i+1][j+1]["weight"]
        # weights = [[float(graph_copy[i+1][j+1]["weight"]) if (i+1,j+1) or (j+1,i+1) in list(graph_copy.edges()) else 0.0
        #             for j in range(len(graph_copy))] for i in range(len(graph_copy))]
        # print(weights)

        blocked_connections = 0
        blocked_conn_xt = 0
        blocked_conn_r = 0
        # blocked_ids = []
        
        # xt_dict = {}

        if reroute and lightpath_dict is not None:
            self.debug_calculate_xt_id(lightpath_dict, edge_assignment, cross_talk_matrix, cross_talk_threshold,
                                       weights, cores=cores)
            self.xt_rerouting(graph_copy, rwa_assignment, lightpath_dict, cross_talk_matrix, edge_assignment, cross_talk_threshold,
                              e=e, k=k, cores=cores, symetric=symetric)
            additional_id_info = lightpath_dict
        else:
            self.debug_calculate_xt_id(lightpath_dict, edge_assignment, cross_talk_matrix, cross_talk_threshold,
                                       weights, cores=cores)
            additional_id_info = lightpath_dict

        for idx, item in enumerate(s_d_pairs_with_traffic):  # loop over all equal cost paths according to demand matrix
            for wavelength in range(self.channels):
                for path in item[2]:
                    _xt_acc = 0
                    allocated = False
                    xt_acc_flag = False
                    accumulated_xt = []
                    chosen_cores = []
                    path_edges = nodes_to_edges(path)  # find the edges in the path
                    for s,d in path_edges:
                        occupied_cores = [core for core in range(cores) if wavelength in edge_assignment[(s,d)][core]]
                        # print(occupied_cores)
                        if len(occupied_cores) == 0:
                            chosen_cores.append(0)
                        elif len(occupied_cores)==cores:
                            break
                        else:

                            non_occupied_cores = set(range(cores)) ^ set(occupied_cores)
                            cross_talk = [sum([cross_talk_matrix[core][other_core] * graph_copy[s][d]["weight"] * 80 for
                                               other_core in occupied_cores]) for core in non_occupied_cores]
                            accumulated_xt.append(min(cross_talk))
                            sum_acc_xt = sum(accumulated_xt)
                            if sum_acc_xt > cross_talk_threshold:
                                xt_acc_flag = True
                                break
                            else:
                                _xt_acc = sum_acc_xt
                            min_xt_ind = argmin(cross_talk) # DIFFERENCE!!!!
                            chosen_cores.append(list(non_occupied_cores)[min_xt_ind])
                            # print(occupied_cores)
                            # print(xt_dict)
                            # pot_path = nodes_to_edges(path)
                            chosen_path = nodes_to_edges(path[:len(chosen_cores) + 1])
                            # path_core_set = rwa_assignment[wavelength]
                            # path_core_set_alt = [additional_id_info[_id]["path"]
                            #                  for _id in additional_id_info if additional_id_info[_id]["wavelength"] == wavelength]
                            # print(len(path_core_set))
                            # print(len(path_core_set_alt))
                            # assert len(path_core_set) == len(path_core_set_alt)
                            path_core_set = [(additional_id_info[_id]["path"], additional_id_info[_id]["xt_acc"])
                                             for _id in additional_id_info if (additional_id_info[_id]["wavelength"] == wavelength
                                             and any([edge in chosen_path for edge, core in additional_id_info[_id]["path"]]))]
                            # path_set = [[edge for edge, core in path] for path in path_core_set]
                            # path_core_set = [(path, xt_acc) for path, xt_acc in path_core_set if
                            #                  any([edge in chosen_path for edge, core in path])]
                            for occ_path, xt_acc in path_core_set:
                                # for edge, co  re in path:
                                # time_acc_s = time.perf_counter()
                                # xt_acc_c = self.calculate_xt_path(occ_path, wavelength, edge_assignment,
                                #                                 cross_talk_matrix, graph_copy, cores=cores)
                                # time_acc_t = time.perf_counter() - time_acc_s
                                # xt_acc = self.calculate_xt_path(occ_path, wavelength, edge_assignment,
                                #                                 cross_talk_matrix, graph_copy, cores=cores)
                                # print("path: {} \n"
                                #       "wavelength: {} \n"
                                #       "cross talk matrix: {} \n"
                                #       "weights: {} \n"
                                #       "cores: {} \n".format(occ_path, wavelength, cross_talk_matrix,
                                #                             weights, cores))
                                # time_acc_c_s = time.perf_counter()
                                # xt_acc_c = calculate_xt_path_c(occ_path, wavelength, edge_assignment,
                                #                                cross_talk_matrix, weights, cores)
                                # print(xt_acc)
                                # print("xt_acc: {} - xt_acc_c: {}".format(round(xt_acc, 5), round(xt_acc, 5))
                                # assert round(xt_acc, 5) == round(xt_acc, 5)
                                
                                # time_acc_c_t = time.perf_counter() - time_acc_c_s
                                
                                
                                
                                # time.sleep(1)
                                occ_dict = {edge: core for edge, core in occ_path}
                                # occ_edges = [edge for edge, core in occ_path]
                                intersect = list(set(occ_dict.keys()).intersection(set(chosen_path)))
                                for edge in intersect:
                                    edge_idx = chosen_cores[chosen_path.index(edge)]
                                    occ_edge_idx = occ_dict[edge]
                                    xt_matrix_val = cross_talk_matrix[edge_idx][occ_edge_idx] * 80.0 * \
                                                    graph_copy[edge[0]][edge[1]]["weight"]
                                    xt_acc += xt_matrix_val
                                    # for so, de in chosen_path:
                                    #     # print(rwa_assignment)
                                    #     # print(edge_assignment[(so,de)][core])
                                    #     occupied_cores_edge = [core for core in range(cores) if wavelength in edge_assignment[(so,de)][core]]
                                    #     # print(occupied_cores_edge)
                                    #     # print(so, de)
                                    #     for core in occupied_cores_edge:
                                    #         occ_path, xt_acc = xt_dict[((so,de), wavelength, core)]
                                    #         xt_acc = self.calculate_xt_path(occ_path, wavelength, edge_assignment, cross_talk_matrix, graph_copy, cores=cores)
                                    #         occ_dict = {edge:core for edge, core in occ_path}
                                    #         occ_edges = [edge for edge, core in occ_path]
                                    #         intersect = list(set(occ_edges).intersection(set(chosen_path)))
                                    #         for edge in intersect:
                                    #             edge_idx = chosen_cores[chosen_path.index(edge)]
                                    #             occ_edge_idx = occ_dict[edge]
                                    #             xt_matrix_val = cross_talk_matrix[edge_idx][occ_edge_idx]*80.0*graph_copy[edge[0]][edge[1]]["weight"]
                                    #             xt_acc += xt_matrix_val
                                    if xt_acc > cross_talk_threshold:
                                        xt_acc_flag = True
                                        break
                                if xt_acc_flag:
                                    break
                            if xt_acc_flag:
                                break
                        # if xt_acc_flag:
                        #     break

                    if len(path_edges) == len(chosen_cores) and not xt_acc_flag:
                            allocated = True
                            chosen_wavelength = wavelength
                            chosen_path = path



                            break

                if allocated == True:
                    break
            if allocated == False: # block connection
                blocked_connections += 1
                if xt_acc_flag:
                    blocked_conn_xt += 1
                else:
                    blocked_conn_r += 1
            else: # accept connection

                edge_core = [(edge, core) for edge, core in zip(path_edges, chosen_cores)]

                # for edge, core in edge_core:
                #     # if (edge, chosen_wavelength, core) == ((2, 94), 0, 0):
                #     #     print("occured")
                #     #     exit()
                #     if symetric:
                #         xt_dict[(edge, chosen_wavelength, core)] = (edge_core, sum(accumulated_xt))
                #         xt_dict[((edge[1], edge[0]), chosen_wavelength, core)] = (edge_core, sum(accumulated_xt))
                #     else:
                #         xt_dict[(edge, chosen_wavelength, core)] = (edge_core, sum(accumulated_xt))
                #     occupied_cores = [core for core in range(cores) if wavelength in edge_assignment[edge][core]]
                #     for occ_core in occupied_cores:
                #         occ_path, xt_acc = xt_dict[(edge, wavelength, occ_core)]
                #
                #         occ_dict = {edge:c for edge, c in occ_path}
                #         occ_edges = [edge for edge, c in occ_path]
                #         intersect = list(set(occ_edges).intersection(set(nodes_to_edges(chosen_path))))
                #         chosen_path_edges = nodes_to_edges(chosen_path)
                #         # print(chosen_path)
                #         # print(intersect)
                #         for i_edge in intersect:
                #             xt_acc += cross_talk_matrix[chosen_cores[chosen_path_edges.index(i_edge)]][occ_dict[i_edge]]*graph_copy[i_edge[0]][i_edge[1]]["weight"]*80.0
                #
                #         # for j_edge, _core in occ_path:
                #         if symetric:
                #             xt_dict[(edge, chosen_wavelength, occ_core)] = (occ_path, xt_acc)
                #             xt_dict[((edge[1], edge[0]), chosen_wavelength, occ_core)] = (occ_path, xt_acc)
                #         else:
                #             xt_dict[(edge, chosen_wavelength, occ_core)] = (occ_path, xt_acc)


                # for edge, core in zip(path_edges, chosen_cores):

                if symetric:
                    rwa_assignment[chosen_wavelength].append(edge_core)
                    rwa_assignment[chosen_wavelength].append(reverse_path(edge_core))
                else:
                    rwa_assignment[chosen_wavelength].append(edge_core)


                # xt_acc = self.calculate_xt_path(edge_core, chosen_wavelength, edge_assignment,
                #                                 cross_talk_matrix, graph_copy, cores=cores)
                # print("xt-acc during calc v after: {} - {}".format(_xt_acc, xt_acc))


                # for edge, core in zip(path_edges, chosen_cores):  # add core and edges and wavelength to W matrix
                #     W_multicore[core] = self.add_wavelength_path_to_W(graph_copy, W_multicore[core], edge,
                #                                                       chosen_wavelength)
                if save_ids:
                    additional_id_info[int(_ids[idx])] = {"path": edge_core,
                                                          "wavelength": chosen_wavelength,
                                                          "source": chosen_path[0],
                                                          "destination": chosen_path[-1],
                                                          "xt_acc": _xt_acc}


                edge_assignment = self.edge_assignment_multicore_init(graph_copy, rwa_assignment, cores=cores, symetric=symetric)
                # self.debug_calculate_xt_id(additional_id_info, edge_assignment, cross_talk_matrix, cross_talk_threshold,
                #                            graph_copy, cores=cores)


        if return_blocked and save_ids and return_blocked_xt: return rwa_assignment, blocked_connections, additional_id_info, blocked_conn_xt, blocked_conn_r
        elif return_blocked and not save_ids: return rwa_assignment, blocked_connections
        elif return_blocked and save_ids: return rwa_assignment, blocked_connections, additional_id_info, xt_dict
        else: return rwa_assignment

    def debug_calculate_xt_id(self, additional_id_info, edge_assignment, cross_talk_matrix, xt_threshold, weights, cores=8, graph=None,
                              symetric=False):

        for idx in additional_id_info:
            # if symetric:
            path = additional_id_info[idx]["path"]
            wavelength = additional_id_info[idx]["wavelength"]
        # xt_acc = calculate_xt_path_c(path, wavelength, edge_assignment,
        #                                                    cross_talk_matrix, weights, cores)
            xt_acc =  self.calculate_xt_path(path, wavelength, edge_assignment,
                                                            cross_talk_matrix, graph, cores=cores)
            additional_id_info[idx]["xt_acc"] = xt_acc
            # xt_acc = 0.0
            # for edge, core in path:
            #     occupied_cores = [core for core in range(cores) if wavelength in edge_assignment[edge][core]]
            #     for occ_core in occupied_cores:
            #         xt_acc += float(cross_talk_matrix[occ_core][core]*graph[edge[0]][edge[1]]["weight"])*float(80)


            # if xt_acc > xt_threshold:
            #     if additional_id_info[idx]["threshold flag first"] is None:
            #         additional_id_info[idx]["threshold flag first"] = True
            #         additional_id_info[idx]["threshold flag id"] = list(additional_id_info.keys())[-1]
            #     else:
            #         additional_id_info[idx]["threshold flag first"] = False
            #     additional_id_info[idx]["threshold flag"] = False
            #     additional_id_info[idx]["xt acc"] = xt_acc
            # else:
            #     additional_id_info[idx]["threshold flag first"] = None
            #     additional_id_info[idx]["threshold flag"] = True
            #     additional_id_info[idx]["xt acc"] = xt_acc

    def calculate_xt_path(self, path, wavelength, edge_assignment, cross_talk_matrix, graph, cores=8):
        # xt_acc = 0.0
        # for edge, core in path:
        #     occupied_cores = [core for core in range(cores) if wavelength in edge_assignment[edge][core]]
            # print(occupied_cores)
        xt_acc = sum([float(cross_talk_matrix[occ_core][core]*graph[edge[0]][edge[1]]["weight"])*float(80) for edge, core in path for occ_core in
                       [core for core in range(cores) if wavelength in edge_assignment[edge][core]] ])
        #     for occ_core in occupied_cores:
        #         xt_acc += float(cross_talk_matrix[occ_core][core]*graph[edge[0]][edge[1]]["weight"])*float(80)
            # print(xt_acc)
        return xt_acc





    def k_sp_ff_multicore_revised(self, traffic_matrix_connection_requests=None, e=0, k=1, order_aware=False,
                         sort_length=False, rwa_assignment_previous=None, return_blocked=False,
                         random_sorting=False, connection_pairs=None, _ids=None, save_ids=False, cross_talk_matrix=None,
                         cross_talk_threshold=None, cores=1, return_blocked_xt=False, xt_dict=None, symetric=True,reroute = False,lightpath_dict=None):

        if not symetric:
            graph_copy = nx.to_directed(self.graph)
        else:
            graph_copy = self.graph
        s_d_pairs_with_traffic = self.get_s_d_with_traffic(graph_copy, traffic_matrix_connection_requests, connection_pairs, k=k,
                                                        e=e, symetric=symetric,weight = 'weight')
        rwa_assignment, W_multicore = self.rwa_init_multicore(graph_copy, rwa_assignment_previous, cores=cores, symetric=symetric)
        edge_assignment = self.edge_assignment_multicore_init(graph_copy, rwa_assignment, cores=cores, symetric=symetric)
        if random_sorting: random.shuffle(s_d_pairs_with_traffic)
        blocked_connections = 0
        blocked_conn_xt = 0
        blocked_ids = []
        additional_id_info = {}

        if reroute and lightpath_dict is not None:
            self.debug_calculate_xt_id(lightpath_dict, edge_assignment, cross_talk_matrix, cross_talk_threshold,
                                       weights, cores=cores)
            self.xt_rerouting(graph_copy, rwa_assignment, lightpath_dict, cross_talk_matrix, edge_assignment, cross_talk_threshold,
                              e=e, k=k, cores=cores, symetric=symetric)
            additional_id_info = lightpath_dict
        else:
            # self.debug_calculate_xt_id(lightpath_dict, edge_assignment, cross_talk_matrix, cross_talk_threshold,
            #                            weights, cores=cores)
            additional_id_info = lightpath_dict

        for idx, item in enumerate(s_d_pairs_with_traffic):  # loop over all equal cost paths according to demand matrix
            for path in item[2]:
                for wavelength in range(self.channels):

                    allocated = False
                    xt_acc_flag = False
                    accumulated_xt = []
                    chosen_cores = []
                    path_edges = nodes_to_edges(path)  # find the edges in the path
                    for s,d in path_edges:
                        occupied_cores = [core for core in range(cores) if wavelength in edge_assignment[(s,d)][core]]
                        # print(occupied_cores)
                        if len(occupied_cores) == 0:
                            chosen_cores.append(0)
                        elif len(occupied_cores)==cores:
                            break
                        else:
                            non_occupied_cores = set(range(cores)) ^ set(occupied_cores)
                            cross_talk = [sum([cross_talk_matrix[core][other_core] * graph_copy[s][d]["weight"] * 80 for
                                               other_core in occupied_cores]) for core in non_occupied_cores]
                            accumulated_xt.append(min(cross_talk))
                            if sum(accumulated_xt) > cross_talk_threshold:
                                xt_acc_flag = True
                                break
                            min_xt_ind = np.argmin(cross_talk)
                            chosen_cores.append(list(non_occupied_cores)[min_xt_ind])
                            # print(occupied_cores)
                            # print(xt_dict)
                            chosen_path = nodes_to_edges(path[:len(chosen_cores) + 1])
                            path_core_set = rwa_assignment[wavelength]
                            # path_set = [[edge for edge, core in path] for path in path_core_set]
                            path_core_set = [path for path in path_core_set if
                                             any(edge in chosen_path for edge, core in path)]
                            for occ_path in path_core_set:
                                xt_acc = self.calculate_xt_path(occ_path, wavelength, edge_assignment,
                                                                cross_talk_matrix, graph_copy, cores=cores)

                                occ_dict = {edge: core for edge, core in occ_path}
                                occ_edges = [edge for edge, core in occ_path]
                                intersect = list(set(occ_edges).intersection(set(chosen_path)))
                                for edge in intersect:
                                    edge_idx = chosen_cores[chosen_path.index(edge)]
                                    occ_edge_idx = occ_dict[edge]
                                    xt_matrix_val = cross_talk_matrix[edge_idx][occ_edge_idx] * 80.0 * \
                                                    graph_copy[edge[0]][edge[1]]["weight"]
                                    xt_acc += xt_matrix_val
                                    if xt_acc > cross_talk_threshold:
                                        xt_acc_flag = True
                                        break
                                if xt_acc_flag:
                                    break
                            if xt_acc_flag:
                                break
                    # if xt_acc_flag:
                    #     break




                    if len(path_edges) == len(chosen_cores) and not xt_acc_flag:
                        allocated = True
                        chosen_wavelength = wavelength
                        chosen_path = path


                        break

                if allocated == True:
                    break
            if allocated == False: # block connection
                blocked_connections += 1
                if xt_acc_flag:
                    blocked_conn_xt += 1
            else: # accept connection
                edge_core = [(edge, core) for edge, core in zip(path_edges, chosen_cores)]
                for edge, core in edge_core:
                    # if (edge, chosen_wavelength, core) == ((2, 94), 0, 0):
                    #     print("occured")
                    #     exit()
                    if symetric:
                        xt_dict[(edge, chosen_wavelength, core)] = (edge_core, sum(accumulated_xt))
                        xt_dict[((edge[1], edge[0]), chosen_wavelength, core)] = (edge_core, sum(accumulated_xt))
                    else:
                        xt_dict[(edge, chosen_wavelength, core)] = (edge_core, sum(accumulated_xt))
                    occupied_cores = [core for core in range(cores) if wavelength in edge_assignment[edge][core]]
                    for occ_core in occupied_cores:
                        occ_path, xt_acc = xt_dict[(edge, wavelength, occ_core)]
                        occ_dict = {edge:c for edge, c in occ_path}
                        occ_edges = [edge for edge, c in occ_path]
                        intersect = list(set(occ_edges).intersection(set(nodes_to_edges(chosen_path))))
                        chosen_path_edges = nodes_to_edges(chosen_path)
                        # print(chosen_path)
                        # print(intersect)
                        for i_edge in intersect:
                            xt_acc += cross_talk_matrix[chosen_cores[chosen_path_edges.index(i_edge)]][occ_dict[i_edge]]*graph_copy[i_edge[0]][i_edge[1]]["weight"]*80.0

                        # for j_edge, _core in occ_path:
                        if symetric:
                            xt_dict[(edge, chosen_wavelength, occ_core)] = (occ_path, xt_acc)
                            xt_dict[((edge[1], edge[0]), chosen_wavelength, occ_core)] = (occ_path, xt_acc)
                        else:
                            xt_dict[(edge, chosen_wavelength, occ_core)] = (occ_path, xt_acc)


                # for edge, core in zip(path_edges, chosen_cores):
                rwa_assignment[chosen_wavelength].append(edge_core)

                # for edge, core in zip(path_edges, chosen_cores):  # add core and edges and wavelength to W matrix
                #     W_multicore[core] = self.add_wavelength_path_to_W(graph_copy, W_multicore[core], edge,
                #                                                       chosen_wavelength)
                if save_ids:
                    additional_id_info[int(_ids[idx])] = {"path": edge_core,
                                                          "wavelength": chosen_wavelength,
                                                          "source": chosen_path[0],
                                                          "destination": chosen_path[-1]}
                edge_assignment = self.edge_assignment_multicore_init(graph_copy, rwa_assignment, cores=cores, symetric=symetric)
        #         self.debug_calculate_xt_id(lightpath_dict, edge_assignment,
        #                            cross_talk_matrix,
        #                            cross_talk_threshold,
        #                            weights, cores=cores, graph=graph_copy)
        # self.debug_calculate_xt_id(additional_id_info, edge_assignment, cross_talk_matrix, cross_talk_threshold,
        #                            graph_copy, cores=cores)

        if return_blocked and not save_ids and return_blocked_xt:
            return rwa_assignment, blocked_connections, blocked_conn_xt, xt_dict
        elif return_blocked and not save_ids:
            return rwa_assignment, blocked_connections, xt_dict
        elif return_blocked and save_ids:
            return rwa_assignment, blocked_connections, additional_id_info, xt_dict
        else:
            return rwa_assignment, xt_dict









    def ff_k_sp_multicore(self, traffic_matrix_connection_requests=None, e=0, k=1, order_aware=False,
                         sort_length=False, rwa_assignment_previous=None, return_blocked=False,
                         random_sorting=False, connection_pairs=None, _ids=None, save_ids=False, cross_talk_matrix=None,
                         cross_talk_threshold=None, cores=1, return_blocked_xt=False):
        """

        :param traffic_matrix_connection_requests:
        :param e:
        :param k:
        :param order_aware:
        :param sort_length:
        :param rwa_assignment_previous:
        :param return_blocked:
        :param random_sorting:
        :param connection_pairs:
        :param _ids:
        :param save_ids:
        :param cross_talk_matrix:
        :param cross_talk_threshold:
        :param cores:
        :return:
        """
        s_d_pairs_with_traffic = self.get_s_d_with_traffic(traffic_matrix_connection_requests, connection_pairs, k=k,
                                                           e=e)
        rwa_assignment, W_multicore = self.rwa_init_multicore(rwa_assignment_previous, cores=cores)
        edge_assignment = self.edge_assignment_multicore_init(rwa_assignment, cores=cores)
        if random_sorting: random.shuffle(s_d_pairs_with_traffic)
        blocked_connections = 0
        blocked_conn_xt = 0
        blocked_ids = []
        additional_id_info = {}
        for idx, item in enumerate(s_d_pairs_with_traffic):  # loop over all equal cost paths according to demand matrix

            # xt_core_sum = np.sum(cross_talk_matrix, axis=1) # find the core with min cross talk
            # cores_try_order = np.argsort(xt_core_sum) # find the argsort of min cross talk
            # logging.debug("{} connection request".format(idx))
            # logging.debug("rwa: {}".format(rwa_assignment))
            wavelength_path = []
            for path in item[2]:  # loop over all paths
                paths_blocked = 0
                path_edges = nodes_to_edges(path)  # find the edges in the path
                # logging.debug("path edges: {}".format(path_edges))
                # logging.debug("graph edges: {}".format(self.graph.edges))
                # initialise a dictionary to save the available wavelengths
                wavelength_choice = {(s, d): {core: [] for core in range(cores)} for s, d in path_edges}
                for s, d in path_edges:  # in every edge try every core
                    for core in range(cores):
                        wavelengths_available = \
                        self.FF_return(self.graph, self.channels, W_multicore[core], [s, d], return_all=True)[
                            0]  # find the available wavelengths on that edge
                        # logging.debug("W: {}".format(W_multicore[core]))
                        # logging.debug("wavelength choices: {}".format(wavelength_choice))
                        # logging.debug("wavelengths available: {}".format(wavelengths_available))
                        # logging.debug("edge assignment: {}".format(edge_assignment))
                        other_cores = {core} ^ set(range(cores))
                        # find the sum of cross talk in other cores where the wavelength is used as well
                        wavelength_choice[s, d][core] = {
                            wavelength: sum([cross_talk_matrix[other_core][core] for other_core in other_cores
                                             if wavelength in edge_assignment[(s, d)][other_core]])
                            for wavelength in wavelengths_available}
                # find the available wavelengths over all edges - first get a list of wavelengths available on all cores for each edges [[lambdas], ..., [lambdas]]
                wavelength_set_intersection = [[wavelengths for core in range(cores)
                                                for wavelengths in wavelength_choice[s, d][core]] for s, d in
                                               path_edges]
                available_wavelengths = list(
                    set.intersection(*map(set, wavelength_set_intersection)))  # find intersection over all edges
                # logging.debug("wavelength set intersection: {}".format(wavelength_set_intersection))
                # logging.debug("available wavelengths: {}".format(available_wavelengths))
                if len(available_wavelengths)>0:
                    # ff_wavelength = min(available_wavelengths)  # choose the smallest available wavelengths
                    # find ff wavelength, however considering the xt-threshold
                    ff_wavelength, chosen_cores = self.ff_wavelength_selection_w_xt_threshold(cross_talk_threshold,
                                                                                              cross_talk_matrix,
                                                                                              path_edges,
                                                                                              rwa_assignment,
                                                                                              available_wavelengths,
                                                                                              wavelength_choice,
                                                                                              cores)
                    if ff_wavelength > self.channels:
                        blocked_xt=True
                        continue
                    else:
                        wavelength_path.append((path_edges, ff_wavelength, wavelength_choice))
                else:
                    blocked_xt=False

            # Iterated through all the paths in ksp and now allocate a choice
            if len(wavelength_path) == 0 and return_blocked and save_ids:
                if blocked_xt:
                    blocked_conn_xt += 1

                blocked_connections += 1
                blocked_ids.append(_ids[idx])
                continue
            elif len(wavelength_path) == 0 and return_blocked and not save_ids:
                if blocked_xt:
                    blocked_conn_xt += 1
                blocked_connections += 1
                continue

            elif len(wavelength_path) == 0 and not return_blocked:
                return True
            else:
                index_ff = np.argsort(list(map(lambda x: x[1], wavelength_path)))[0]
                path_edges, ff_wavelength, wavelength_choice = wavelength_path[index_ff][0], wavelength_path[index_ff][1], wavelength_path[index_ff][2]

                # once done for all paths
                chosen_cores = [np.argmin([wavelength_choice[s, d][core][ff_wavelength]
                                           if ff_wavelength in wavelength_choice[s, d][core].keys() else 100
                                           for core in range(cores)]) for s, d in path_edges]
                # add cores and wavelength over path to the rwa assignment
                edge_core = [(edge, core) for edge, core in zip(path_edges, chosen_cores)]
                # for edge, core in zip(path_edges, chosen_cores):
                rwa_assignment[ff_wavelength].append(edge_core)

                for edge, core in zip(path_edges, chosen_cores):  # add core and edges and wavelength to W matrix
                    W_multicore[core] = self.add_wavelength_path_to_W(self.graph, W_multicore[core], edge,
                                                                      ff_wavelength)
                if save_ids:
                    additional_id_info[int(_ids[idx])] = {"path": edge_core,
                                                          "wavelength": ff_wavelength,
                                                          "source": path[0],
                                                          "destination": path[-1]}
        if return_blocked and not save_ids and return_blocked_xt: return rwa_assignment, blocked_connections, blocked_conn_xt
        elif return_blocked and not save_ids: return rwa_assignment, blocked_connections
        elif return_blocked and save_ids: return rwa_assignment, blocked_connections, additional_id_info
        else: return rwa_assignment

    def check_XT_threshold(self, xt_threshold, xt_matrix, path_edges, chosen_cores, ff_wavelength, rwa):
        """
        Method to check the cross-talk (xt) threshold of a path with cores and wavelength
        :param xt_threshold: Threshold not to exceed.
        :param xt_matrix:   XT matrix to be used.
        :param path_edges:  Edges of path.
        :param chosen_cores: The cores chosen along a path.
        :param ff_wavelength: The first fit wavelength.
        :param rwa: The routing and wavelength assignment.
        :return: Either true or false whether the threshold is satisfied or not.
        """
        wavelength_assignment = rwa[ff_wavelength]
        core_edge = {(s,d):{"weight":0,
                            "cores":[],
                            "xt":0} for s,d in path_edges}
        for path in wavelength_assignment:
            for edge, core in path:
                if edge in core_edge.keys():
                    core_edge[edge]["cores"].append(core)
                    core_edge[edge]["weight"] = self.graph[edge[0]][edge[1]]["weight"]
        for chosen_core, edge in zip(chosen_cores, path_edges):
            xt = 0
            for core in core_edge[edge]["cores"]:
                xt += to_norm(xt_matrix[chosen_core][core]*core_edge[edge]["weight"])
        if to_dB(xt) < xt_threshold:
            return True
        else:
            return False

    def ff_wavelength_selection_w_xt_threshold(self, xt_threshold, xt_matrix, path_edges, rwa, available_wavelengths,
                                               wavelength_choice, cores):
        """
        Method to select wavelength (FF) and cores given a xt threshold.
        :param xt_threshold: Cross-talk threshold
        :param xt_matrix: Cross-talk matrix
        :param path_edges: Edges in the path.
        :param rwa: Routing and wavelenght assignent.
        :param available_wavelengths: List of available wavelengths.
        :param wavelength_choice: Sum of cross talk in other cores where the wavelength is used as well.
        :param cores: Number of cores used.
        :return: Wavelength chosen and list of cores used on each edge.
        """
        found_wavelength = False
        for idx, ff_wavelength in enumerate(available_wavelengths):
            # ff_wavelength = min(available_wavelengths)  # choose the smallest available wavelength
            # find argmin of the XT values to find core with min XT
            # logging.debug("available wavelengths: {}".format(available_wavelengths))
            # logging.debug("core: {}".format(core))
            # logging.debug("wavelength_choice: {}".format(wavelength_choice))

            chosen_cores = [np.argmin([wavelength_choice[s, d][core][ff_wavelength]
                                       if ff_wavelength in wavelength_choice[s, d][core].keys() else 100
                                       for core in range(cores)]) for s, d in path_edges]

            # check whether the lightpath violates the xt threshold
            if not self.check_XT_threshold(xt_threshold, xt_matrix,
                                           path_edges, chosen_cores,
                                           ff_wavelength, rwa) \
                    and idx != len(available_wavelengths) + 1:
                continue
            elif not self.check_XT_threshold(xt_threshold, xt_matrix,
                                             path_edges, chosen_cores,
                                             ff_wavelength, rwa) \
                    and idx == len(available_wavelengths) + 1:
                break
            else:
                found_wavelength = True
                break
        if not found_wavelength:
            return self.channels + 1, chosen_cores
        else:
            return ff_wavelength, chosen_cores




    def k_sp_ff_multicore(self, traffic_matrix_connection_requests=None, e=0, k=1, order_aware=False,
                        sort_length=False, rwa_assignment_previous=None, return_blocked=False,
                        random_sorting=False, connection_pairs=None, _ids=None, save_ids=False, cross_talk_matrix=None,
                        cross_talk_threshold=None, cores=1, return_blocked_xt=False):
        """
        Method that implements the kSP-FF heuristic for multicore fibres.
        :param traffic_matrix_connection_requests:  Matrix of traffic requests
        :param e:   len(shortest path) + e is the max length allowed by paths
        :param k:   k for k shortest paths
        :param order_aware: whether order aware
        :param sort_length:
        :param rwa_assignment_previous: previous routing and wavelength assignment
        :param return_blocked:  whether to return the blocked connections
        :param random_sorting:  whether to randomise the connection matrix
        :param connection_pairs:    a list of connection pairs (replaces the matrix)
        :param _ids:    ids of the requests
        :param save_ids:    whether to save additional id info
        :return:    rwa, blocked connections, additional id info (depending whether to return blocked connections
        or addiotnal id or just rwa info)
        """

        s_d_pairs_with_traffic = self.get_s_d_with_traffic(traffic_matrix_connection_requests, connection_pairs, k=k,
                                                           e=e)
        rwa_assignment, W_multicore = self.rwa_init_multicore(rwa_assignment_previous, cores=cores)
        edge_assignment = self.edge_assignment_multicore_init(rwa_assignment, cores=cores)
        if random_sorting: random.shuffle(s_d_pairs_with_traffic)
        blocked_connections = 0
        blocked_conn_xt = 0
        blocked_ids = []
        additional_id_info = {}
        for idx, item in enumerate(s_d_pairs_with_traffic):  # loop over all equal cost paths according to demand matrix
            # xt_core_sum = np.sum(cross_talk_matrix, axis=1) # find the core with min cross talk
            # cores_try_order = np.argsort(xt_core_sum) # find the argsort of min cross talk
            # logging.debug("{} connection request".format(idx))
            # logging.debug("rwa: {}".format(rwa_assignment))
            for ind, path in enumerate(item[2]):  # loop over all paths
                path_edges = nodes_to_edges(path)  # find the edges in the path
                # logging.debug("path edges: {}".format(path_edges))
                # logging.debug("graph edges: {}".format(self.graph.edges))
                # initialise a dictionary to save the available wavelengths
                wavelength_choice = {(s, d): {core: [] for core in range(cores)} for s, d in path_edges}
                for s, d in path_edges:  # in every edge try every core
                    for core in range(cores):

                        wavelengths_available = \
                        self.FF_return(self.graph, self.channels, W_multicore[core], [s, d], return_all=True)[
                            0]

                        # if core==5:
                        #     print("wavelengths available: {}".format(len(wavelengths_available)))
                        #     print("{}-{}".format(s,d))
                        #     print("core: {}".format(core))
                        # find the available wavelengths on that edge
                        # logging.debug("W: {}".format(W_multicore[core]))
                        # logging.debug("wavelength choices: {}".format(wavelength_choice))
                        # logging.debug("wavelengths available: {}".format(wavelengths_available))
                        # logging.debug("edge assignment: {}".format(edge_assignment))
                        other_cores = {core} ^ set(range(cores))
                        # find the sum of cross talk in other cores where the wavelength is used as well
                        wavelength_choice[s, d][core] = {
                            wavelength: sum([cross_talk_matrix[other_core][core] for other_core in other_cores
                                             if wavelength in edge_assignment[(s, d)][other_core]])
                            for wavelength in wavelengths_available}
                # find the available wavelengths over all edges - first get a list of wavelengths available on all cores for each edges [[lambdas], ..., [lambdas]]
                wavelength_set_intersection = [[wavelengths for core in range(cores)
                                                for wavelengths in wavelength_choice[s, d][core]] for s, d in
                                               path_edges]
                available_wavelengths = list(
                    set.intersection(*map(set, wavelength_set_intersection)))  # find intersection over all edges
                # logging.debug("wavelength set intersection: {}".format(wavelength_set_intersection))
                # logging.debug("available wavelengths: {}".format(available_wavelengths))

                # print("len available wavelengths: {}".format(len(available_wavelengths)))
                if len(available_wavelengths) == 0:
                    # print("ind+1: {} len(item[2]: {}".format(ind+1, len(item[2])))
                    if return_blocked and len(item[2]) == ind + 1 and save_ids:
                        blocked_connections += 1
                        blocked_ids.append(_ids[idx])
                        break
                    elif len(item[2]) == ind + 1 and return_blocked==True and save_ids == False:

                        blocked_connections += 1
                        break
                    elif len(item[2]) == ind + 1 and not return_blocked:
                        return True
                    else:
                        continue
                else:
                    # find ff wavelength, however considering the xt-threshold
                    ff_wavelength, chosen_cores = self.ff_wavelength_selection_w_xt_threshold(cross_talk_threshold, cross_talk_matrix, path_edges,
                                                                                rwa_assignment, available_wavelengths, wavelength_choice,
                                                                                cores)
                    if ff_wavelength > self.channels and return_blocked and len(item[2]) == ind + 1 and save_ids:
                        blocked_connections += 1
                        blocked_ids.append(_ids[idx])
                        blocked_conn_xt +=1
                        break
                    elif ff_wavelength > self.channels and len(item[2]) == ind + 1 and return_blocked==True and save_ids == False:
                        blocked_connections += 1
                        blocked_conn_xt +=1
                        break
                    elif ff_wavelength > self.channels and len(item[2]) == ind + 1 and not return_blocked:
                        return True
                    elif ff_wavelength > self.channels and len(item[2]) != ind + 1:
                        continue
                    elif ff_wavelength <= self.channels:
                        # add cores and wavelength over path to the rwa assignment
                        edge_core = [(edge, core) for edge, core in zip(path_edges, chosen_cores)]
                        # for edge, core in zip(path_edges, chosen_cores):
                        rwa_assignment[ff_wavelength].append(edge_core)

                        for edge, core in edge_core:  # add core and edges and wavelength to W matrix
                            W_multicore[core] = self.add_wavelength_path_to_W(self.graph, W_multicore[core], edge,
                                                                            ff_wavelength)
                        # print("updated rwa and W matrix")
                        # print(W_multicore)
                        # time.sleep(0.5)
                        if save_ids:
                            additional_id_info[int(_ids[idx])] = {"path": edge_core,
                                                                "wavelength": ff_wavelength,
                                                                "source": path[0],
                                                                "destination": path[-1]}

                        break

        if return_blocked and not save_ids and return_blocked_xt:
            return rwa_assignment, blocked_connections, blocked_conn_xt
        elif return_blocked and not save_ids:
            return rwa_assignment, blocked_connections
        elif return_blocked and save_ids:
            return rwa_assignment, blocked_connections, additional_id_info

        else:
            return rwa_assignment

    def k_SP_FF_revised(self, traffic_matrix_connection_requests=None, e=0, k=1, order_aware=False,
                        sort_length=False, rwa_assignment_previous=None, return_blocked=False,
                        random_sorting=False, connection_pairs=None, _ids=None, save_ids=False):
        """
        :param traffic_matrix_connection_requests:
        :param e:
        :param k:
        :param order_aware:
        :param sort_length:
        :param rwa_assignment_previous:
        :param return_blocked:
        :param random_sorting:
        :param connection_pairs:
        :param _ids:
        :param save_ids:
        :param multicore:
        :param cross_talk_matrix:
        :param cross_talk_threshold:
        :return:
        """
        if traffic_matrix_connection_requests is not None:
            if self.ksp is None:
                k_SP = get_k_shortest_paths_MNH(self.graph, e=e, k=k)
            else:
                k_SP= self.ksp
            s_d_pairs_with_traffic=self.k_sp_to_s_d_pairs_with_traffic(k_SP, traffic_matrix_connection_requests)
            # s_d_pairs = k_SP  # assign equal cost paths
            # s_d_pairs = list(
            #     map(lambda x: (x[0][0], x[0][1], x[1]), s_d_pairs))  # converting s-d pairs without tuple for sd
            # s_d_pairs = np.asarray(s_d_pairs)  # taking as numpy array - quicker
            # s_d_pairs_with_traffic = np.zeros(
            #     (3,))  # creating numpy array for s-d based on traffic matrix
            # for item in s_d_pairs:  # create traffic based s_d array
            #     s_d_pairs_item = np.tile(item, (int(traffic_matrix_connection_requests[item[0] - 1, item[1] - 1]),
            #                                     1))  # repeating the s-d pairs based on demand matrix
            #     s_d_pairs_with_traffic = np.vstack(
            #         (s_d_pairs_with_traffic, s_d_pairs_item))  # stacking this on to the final s-d with traffic array
            # s_d_pairs_with_traffic = np.delete(s_d_pairs_with_traffic, 0,
            #                                    0)  # delete the first zero item (initialised element)
            # print(len(s_d_pairs_with_traffic))
            # print(s_d_pairs_with_traffic_test)
            # exit()
        elif connection_pairs is not None:
            s_d_pairs_with_traffic = []
            for s,d in connection_pairs: # iterate over the connection pairs
                # if (s, d) == (94, 21):
                #     print(rwa_assignment_previous)
                k_sp = k_shortest_paths(self.graph, s, d, k, weight="weight")  # find the k-shortest paths for the source destination pair
                # k_sp = list(islice(nx.all_simple_paths(self.graph, source=s, target=d), k))
                # k_sp = []
                # print(k_sp)
                s_d_pairs_with_traffic.append((s,d, k_sp)) # append these to the list with the kshortest paths




        current_path = np.zeros((len(s_d_pairs_with_traffic), 3),
                                object)  # initialise array to hold the path for a s-d connection request
        if rwa_assignment_previous is not None:
            rwa_assignment = rwa_assignment_previous
            W = np.zeros((len(list(self.graph.edges)), self.channels))
            for key in rwa_assignment:
                for path in rwa_assignment[key]:
                    W = self.add_wavelength_path_to_W(self.graph, W, path, key)  # altering the W matrix to add the wavelength

        else:
            rwa_assignment = {i: [] for i in range(self.channels)}
            W = np.zeros((len(list(self.graph.edges)), self.channels))
        if random_sorting: random.shuffle(s_d_pairs_with_traffic)
        blocked_connections = 0
        blocked_ids = []
        additional_id_info = []
        # print(len(s_d_pairs_with_traffic))
        for idx, item in enumerate(s_d_pairs_with_traffic):  # loop over all equal cost paths according to demand matrix
            path_wavelength = np.zeros((len(item[2]),),
                                       dtype=int)  # intialise array for wavelength number of each path
            path_len = np.zeros((len(item[2]),),
                                       dtype=int)
            paths_wavelengths = []

            for index, path in enumerate(item[2]):

                FF = self.FF_return(self.graph, self.channels, W, path)
                path_wavelength[index] = FF  # find the wavelength number for FF for each path
                paths_wavelengths.append((path, FF))
                if FF > self.channels:
                    logging.debug(FF)
                    logging.debug(self.channels)
                    logging.debug(path_len)
                    pass
                elif FF <= self.channels:
                    path_len[index] = len(path)
            if (item[0], item[1]) == (85, 96):
                logging.debug(paths_wavelengths)
                logging.debug(path_len)
                logging.debug(len(path_len))
                logging.debug(sorted(item[2], key=lambda x: len(x)))
                logging.debug(nx.dijkstra_path(self.graph, 85, 96, weight="test"))
                _paths = nx.all_simple_paths(self.graph, source=item[0], target=item[1], cutoff=14)
                logging.debug(list(_paths))
            # indeces = np.argsort(path_len)[np.where(path_len!=0)]

            path_wavelength = path_wavelength[np.where(path_len!=0)]
            indices = np.where(path_len != 0)[0]
            paths = [item[2][i] for i in indices]  # 保持为列表，因为路径长度不同
            paths_wavelengths = [paths_wavelengths[i] for i in indices]  # 保持为列表，因为路径长度不同
            path_len = path_len[np.where(path_len!=0)]


            logging.debug(path_len)
            logging.debug(path_wavelength)
            if len(path_len) == 0:
                # print("blocked")
                if return_blocked:
                    blocked_connections += 1
                    blocked_ids.append(_ids[idx])
                    continue
                else:
                    return True

            index_array = np.argsort(path_len)  # sort and return index of sort
            # index_min = index_array[0]  # find min index
            index_min = index_array[0]



            # current_path[idx, 0] = item[0]  # source
            # current_path[idx, 1] = item[1]  # destination
            # current_path[idx, 2] = paths[index_min]  # set index of path with lowest wavelength returned
            rwa_assignment[paths_wavelengths[index_min][1]].append(
                paths_wavelengths[index_min][0])  # adding path to wavelength dictionary
            if save_ids:
                additional_id_info.append({"id":int(_ids[idx]), "path":[int(node) for node in paths_wavelengths[index_min][0]], "wavelength":int(paths_wavelengths[index_min][1]),
                                                 "source":int(paths_wavelengths[index_min][0][0]), "destination":int(paths_wavelengths[index_min][0][-1])})
            assert len(paths[index_min]) == min(path_len)
            W = self.add_wavelength_path_to_W(self.graph, W, paths_wavelengths[index_min][0],
                                              paths_wavelengths[index_min][1])  # altering the W matrix to add the wavelength
        if return_blocked and not save_ids:
            check_rwa_validity(rwa_assignment)
            return rwa_assignment, blocked_connections
        elif return_blocked and save_ids:
            check_rwa_validity(rwa_assignment)
            return rwa_assignment, blocked_connections, additional_id_info
        else:
            return rwa_assignment



    def k_SP_baroni_FF(self, traffic_matrix_connection_requests, e=0, k=1, rwa_assignment_previous=None):
        """
        Method to do the lightpath assignement with k-SP baroni style and the wavelength with first fit.

        :param traffic_matrix_connection_requests: The number NxN array that holds the traffic connection requests.
        :return: rwa assignment - dictionary
        """
        k_SP = get_k_shortest_paths_MNH(self.graph, e=e, k=k)
        LA = self.static_optimised_baroni_MNH_LA(self.graph, traffic_matrix_connection_requests, k_SP, e=e)
        rwa_assignment = self.FF_WA(self.graph, LA, self.channels, self.channel_bandwidth, rwa_assignment_previous=rwa_assignment_previous)
        return rwa_assignment


    def k_SP_CA_FF(self, traffic_matrix_connection_requests, e=0, k=1):
        """
        Method to do the lightpath assignment with k-shortest-paths congestion-aware and the wavelength assignment with first fit.
        :param traffic_matrix_connection_requests: The number NxN array that holds the traffic connection requests.
        :return: rwa dictionary - dictionary
        """
        k_SP = get_k_shortest_paths_MNH(self.graph, e=e, k=k)
        LA = self.kSP_CA_LA(self.graph, k_SP, traffic_matrix_connection_requests)
        rwa_assignment = self.FF_WA(self.graph, LA, self.channels, self.channel_bandwidth)
        return rwa_assignment

    def FF_kSP(self, traffic_matrix_connection_requests, e=0, k=1, order_aware=False, sort_length=False,
               rwa_assignment_previous=None, return_blocked=False, random_sorting=False, connection_pairs=None,
               _ids=None, save_ids=False):
        """
        This method implements a first fit k shortest paths algorithm for a optical transport network. Call a k-shortest path method before calling this method.

        :param traffic_matrix_connection_requests: The number NxN array that holds the traffic connection requests.
        :return: rwa assignment - assigns light paths and wavelengths to global variables that can then be accessed.
        :rtype: dictionary
        """
        if connection_pairs is None:
            k_SP = get_k_shortest_paths_MNH(self.graph, e=e, k=k)
            
            s_d_pairs = k_SP  # assign equal cost paths
            s_d_pairs = list(
                map(lambda x: (x[0][0], x[0][1], x[1]), s_d_pairs))  # converting s-d pairs without tuple for sd
            # print(s_d_pairs)
            s_d_pairs = np.asarray(s_d_pairs)  # taking as numpy array - quicker
            s_d_pairs_with_traffic = np.zeros(
                (3,))  # creating numpy array for s-d based on traffic matrix TODO: better way to do this? -07/02/2020
            for item in s_d_pairs:  # create traffic based s_d array
                s_d_pairs_item = np.tile(item, (int(traffic_matrix_connection_requests[item[0] - 1, item[1] - 1]),
                                                1))  # repeating the s-d pairs based on demand matrix
                s_d_pairs_with_traffic = np.vstack(
                    (s_d_pairs_with_traffic, s_d_pairs_item))  # stacking this on to the final s-d with traffic array
            s_d_pairs_with_traffic = np.delete(s_d_pairs_with_traffic, 0,
                                               0)  # delete the first zero item (initialised element) TODO: better way to do this? -07/02/2020
        else:
            print("hello 1")
            s_d_pairs_with_traffic = []
            for s,d in connection_pairs:
                k_sp = k_shortest_paths(self.graph, s, d, k, weight="weight")
                s_d_pairs_with_traffic.append((s,d, k_sp))
        current_path = np.zeros((len(s_d_pairs_with_traffic), 3),
                                object)  # initialise array to hold the path for a s-d connection request
        if rwa_assignment_previous is not None:
            rwa_assignment = rwa_assignment_previous
            W = np.zeros((len(list(self.graph.edges)), self.channels))
            for key in rwa_assignment:
                for path in rwa_assignment[key]:
                    W = self.add_wavelength_path_to_W(self.graph, W, path, key)  # altering the W matrix to add the wavelength
        else:
            rwa_assignment = {i: [] for i in range(self.channels)}
            W = np.zeros((len(list(self.graph.edges)), self.channels))
        if random_sorting: random.shuffle(s_d_pairs_with_traffic)
        blocked_connections = 0
        additional_id_info = []
        for idx, item in enumerate(s_d_pairs_with_traffic):  # loop over all equal cost paths according to demand matrix
            path_wavelength = np.zeros((len(item[2]),), dtype=int)  # intialise array for wavelength number of each path
            paths_wavelengths = []

            for index, path in enumerate(item[2]):
                FF = self.FF_return(self.graph, self.channels, W, path)
                path_wavelength[index] = FF  # find the wavelength number for FF for each path
                paths_wavelengths.append((path, FF))
            index_array = np.argsort(path_wavelength)  # sort and return index of sort
            index_min = index_array[0]  # find min index
            if path_wavelength[index_min] == self.channels + 1:
                # print("blocked")
                if return_blocked:
                    blocked_connections += 1
                    continue
                else:
                    return True
            current_path[idx, 0] = item[0]  # source
            current_path[idx, 1] = item[1]  # destination
            current_path[idx, 2] = item[2][index_min]  # set index of path with lowest wavelength returned
            rwa_assignment[path_wavelength[index_min]].append(
                item[2][index_min])  # adding path to wavelength dictionary
            if save_ids:
                additional_id_info.append(
                    {"id": int(_ids[idx]), "path": [int(node) for node in paths_wavelengths[index_min][0]],
                     "wavelength": int(paths_wavelengths[index_min][1]),
                     "source": int(paths_wavelengths[index_min][0][0]),
                     "destination": int(paths_wavelengths[index_min][0][-1])})
            assert paths_wavelengths[index_min] == (item[2][index_min], path_wavelength[index_min])
            assert path_wavelength[index_min] == min(path_wavelength)
            W = self.add_wavelength_path_to_W(self.graph, W, item[2][index_min],
                                              path_wavelength[index_min])  # altering the W matrix to add the wavelength


        if return_blocked and not save_ids:
            check_rwa_validity(rwa_assignment)
            return rwa_assignment, blocked_connections
        elif return_blocked and save_ids:
            check_rwa_validity(rwa_assignment)
            return rwa_assignment, blocked_connections, additional_id_info
        else:
            return rwa_assignment

    def k_SP_LA(self, graph, k_SP, traffic_matrix_connection_requests):
        """
        Method for the lightpath assignment after the k-shortest path scheme.
        :param graph:                               Graph to use - nx.Graph()
        :param k_SP:                                list of k-shortest paths - list returned from Tools.get_k_shortest_paths_MNH(graph, e=e)
        :param traffic_matrix_connection_requests:  NxN numpy array that gives the connection requests for the scheme to assign. - nparray
        :return:                                    Lightpaths - list
        """
        s_d_pairs = k_SP.copy()
        s_d_pairs = list(
            map(lambda x: (x[0][0], x[0][1], x[1]), s_d_pairs))  # converting s-d pairs without tuple for sd

        s_d_pairs = np.asarray(s_d_pairs)  # taking as numpy array
        s_d_pairs_with_traffic = np.zeros(
            (3,))  # creating numpy array for s-d based on traffic matrix TODO: better way to do this? -07/02/2020
        for item in s_d_pairs:
            s_d_pairs_item = np.tile(item, (int(traffic_matrix_connection_requests[item[0] - 1, item[1] - 1]),
                                            1))  # repeating the s-d pairs based on demand matrix

            s_d_pairs_with_traffic = np.vstack(
                (s_d_pairs_with_traffic, s_d_pairs_item))  # stacking this on to the final s-d with traffic array

        s_d_pairs_with_traffic = np.delete(s_d_pairs_with_traffic, 0,
                                           0)  # delete the first zero item (initialised element) TODO: better way to do this? -07/02/2020
        current_path = np.zeros((len(s_d_pairs_with_traffic), 3),
                                object)  # initialise array to hold the path for a s-d connection request

        for index, item in enumerate(s_d_pairs_with_traffic):  # loop over all equal cost paths

            logging.debug(item)

            len_paths = list(map(lambda x: len(x), item[2]))
            MNH_path = item[2][0]  # find MNH path in equal cost paths
            assert len(MNH_path) == min(len_paths)
            current_path[index, 0] = item[0]
            current_path[index, 1] = item[1]

            current_path[index, 2] = MNH_path
        return current_path

    def kSP_CA_LA(self, graph, k_SP, traffic_matrix_connection_requests):
        """
        This method assigns the lightpaths for MNH weighting and congestion awareness.
        :param graph:                               Graph to use - nx.Graph()
        :param k_SP:                                List of k shortest paths - list
        :param traffic_matrix_connection_requests:  NxN numpy array that gives the connection requests for the scheme to assign. - nparray
        :return:                                    List of light paths - list
        """

        s_d_pairs = k_SP.copy()
        s_d_pairs = list(
            map(lambda x: (x[0][0], x[0][1], x[1]), s_d_pairs))  # converting s-d pairs without tuple for sd
        s_d_pairs = np.asarray(s_d_pairs)  # taking as numpy array
        s_d_pairs_with_traffic = np.zeros(
            (3,))  # creating numpy array for s-d based on traffic matrix TODO: better way to do this? -07/02/2020
        for item in s_d_pairs:
            s_d_pairs_item = np.tile(item, (int(traffic_matrix_connection_requests[item[0] - 1, item[1] - 1]),
                                            1))  # repeating the s-d pairs based on demand matrix
            s_d_pairs_with_traffic = np.vstack(
                (s_d_pairs_with_traffic, s_d_pairs_item))  # stacking this on to the final s-d with traffic array
        s_d_pairs_with_traffic = np.delete(s_d_pairs_with_traffic, 0,
                                           0)  # delete the first zero item (initialised element) TODO: better way to do this? -07/02/2020
        current_path = np.zeros((len(s_d_pairs_with_traffic), 3),
                                object)  # initialise array to hold the path for a s-d connection request
        for index, item in enumerate(s_d_pairs_with_traffic):  # loop over all equal cost paths
            len_paths = list(map(lambda x: len(x), item[2]))
            MNH_path = item[2][0]  # find MNH path in equal cost paths
            assert len(MNH_path) == min(len_paths)
            current_path[index, 0] = item[0]
            current_path[index, 1] = item[1]
            current_path[index, 2] = MNH_path
            add_congestion(graph, MNH_path)  # add congestion for the best SNR path
        while True:  # loop over all source destination pairs until no more subs can be made
            subbed = False  # variable to keep track of if anything was able to be substituted
            random.shuffle(s_d_pairs)
            for index, item in enumerate(s_d_pairs_with_traffic):  # loop over all source destination equal cost paths
                for path in item[2]:  # loop over all possible paths in that source destination pair
                    logging.debug("path: {}".format(path))
                    replace = check_congestion(graph, current_path[index, 2],
                                                    path)  # check if path should be replaced
                    if replace:
                        remove_congestion(graph, current_path[index, 2])  # remove 1 congestion from all previous links
                        add_congestion(graph, path)  # add 1 congestion to all new links
                        current_path[index, 2] = path  # set new current path
                        subbed = True  # smth was substituted
                    else:
                        pass
            if not subbed:
                logging.debug("not subbed")
                break  # break if nothing was subbed
        self.lightpath_routes_consecutive_single = current_path
        self.lightpath_routes_consecutive = current_path
        return current_path
    def phase2_baroni_LA(self, graph, Z):
            current_path = np.zeros((len(Z), 3),
                                object)  # initialise array to hold the path for a s-d connection request

            # Phase II: initial path assignment
            # print(len(Z))
            delta_A = [[0 for k in range(len(Z[z][2]))] for z in range(len(Z))]

            for ind_z, z in enumerate(Z):
                MAX_load = np.inf
                PATH_load = np.inf
                for ind_k, k in enumerate(z[2]):
                    M_load = get_most_loaded_path_link_cong(graph, k)
                    P_load = get_sum_congestion_path(graph, k)
                    # print("M_load-MAX_load: {}-{} P_load-PATH_load: {}-{}".format(M_load, MAX_load, P_load, PATH_load))
                    # print("k: {}".format(k))
                    if M_load < MAX_load or (M_load == MAX_load and P_load < PATH_load):
                        MAX_load = M_load
                        PATH_load = P_load
                        p_star = k
                        # print("p_star: {}".format(p_star))
                        current_path[ind_z][0] = k[0]
                        current_path[ind_z][1] = k[-1]
                        current_path[ind_z][2] = k
                        # current_path[ind_z][3] = z[3]
                    else:
                        current_path[ind_z][0] = k[0]
                        current_path[ind_z][1] = k[-1]
                        current_path[ind_z][2] = z[2][0]
                        # current_path[ind_z][3] = z[3]
                # print("list index: {}".format(z[1].index(current_path[z[0][0] - 1][z[0][1] - 1])))
                delta_A[ind_z][z[2].index(current_path[ind_z][2])] = 1
                add_congestion(graph, current_path[ind_z][2])
            return delta_A, current_path

    def static_optimised_baroni_MNH_LA(self, graph, traffic_matrix_connection_requests, k_SP, e=5):
        """
        This method implements the optimised baroni MNH lightpath assignment. Call k-shortest path algorithm before for the self.equal_cost_path variable to be available.
        It will assign a lightpath assignment to a single uniform demand between every node pair in the graph.
        :param graph:   Graph to use - nx.Graph()
        :param k_SP:    List of k-shortest paths - list
        :param e:       Len(MNH) + e to allow for finding new k-shortest paths - int
        :return:        List of lightpaths - list
        :rtype: list
        """
        current_path = [[0 for i in range(nx.number_of_edges(graph))] for j in
                        range(nx.number_of_edges(graph))]
        Z = get_connection_requests_k_shortest_paths(k_SP, traffic_matrix_connection_requests)
        Z = sorted(Z, reverse=True, key=lambda x: len(x[2][0]))
        current_path = np.zeros((len(Z), 3),
                                object)  # initialise array to hold the path for a s-d connection request

        # Phase II: initial path assignment
        # print(len(Z))
        delta_A, current_path = self.phase2_baroni_LA(graph, Z)

        # Phase III: subsequent optimisation
        delta_C = 0
        # print("delta_C: {} and delta_A: {}".format(delta_C, delta_A))
        Z = np.asarray([[Z[i][0], Z[i][1], Z[i][2], i] for i in range(len(Z))])
        import copy
        index = 0
        while delta_C != delta_A:
            index += 1
            if index == 1000:
                break

            delta_C = copy.deepcopy(delta_A)


            X = copy.deepcopy(Z)
            X = sorted(Z, reverse=True, key=lambda x: (len(x[2][0]), random.random()))
            # print("Z: {}".format(Z))
            # print("X: {}".format(X))
            for ind_z, z in enumerate(X):
                delta_C[z[3]][z[2].index(current_path[z[3]][2])] = 0
                remove_congestion(graph, current_path[z[3]][2])
                current_path[z[3]][2] = []
                MAX_load = np.inf
                PATH_load = np.inf

                for k in z[2]:
                    M_load = get_most_loaded_path_link_cong(graph, k)
                    P_load = get_most_loaded_path_link(graph, k)
                    if M_load < MAX_load or (M_load == MAX_load and P_load < PATH_load):
                        MAX_load = M_load
                        PATH_load = P_load
                        p_star = k
                        current_path[z[3]][2] = k
                    else:
                        current_path[z[3]][2] = z[2][0]
                #      print("delta_C: {} and delta_A: {}".format(delta_C, delta_A))
                # print("z index: {} k index: {}".format(Z.index(z), z[1].index(current_path[z[0][0] - 1][z[0][1] - 1])))
                # print("shape of delta A: {}".format(np.shape(delta_A[7])))
                # print(delta_A)
                delta_C[z[3]][z[2].index(current_path[z[3]][2])] = 1
                add_congestion(graph, current_path[z[3]][2])
        #    print("delta_C: {} and delta_A: {}".format(delta_C, delta_A))

        #  for z in Z:
        #     print("S-D: {}-{}".format(z[0][0], z[0][1]))
        #      print("current path: {}".format(current_path[z[0][0]-1][z[0][1]-1]))
        # print(current_path)
        #  print("max cong: {}".format(self.get_max_cong(self.RWA_graph)))
        # s_d_pairs = list(map(lambda x: x[0], k_SP))
        # # logging.debug("lightpath routes: {}".format(current_path[0][3]))
        # self.lightpath_routes = current_path
        # self.SD_pairs = s_d_pairs
        # paths = []
        # for edge in self.SD_pairs:
        #     path = self.lightpath_routes[edge[0] - 1][edge[1] - 1]
        #     cost = path_cost(graph, path, weight=True)
        #     paths.append((edge, cost, path))
        # paths = sorted(paths, key=sort_length, reverse=True)
        # return paths
        return current_path

    def static_baroni_simple_SNR_LA(self, graph, k_SP, iter=100000,
                                    initial_demand=True):
        """
        Deprecated -  update
        This method assigns lightpaths given SNR weighting and also congestion awareness.
        :param initial_demand:
        :param iter: limit for the iteration of to try and ease the congestion on highly congested links
        :return: None
        """
        from ..PhysicalLayer import  PhysicalLayer
        pl = PhysicalLayer(self.graph,self.channels, self.channel_bandwidth)
        pl.add_wavelengths_full_occupation(channels_full=self.channels)
        pl.add_uniform_launch_power_to_links(self.channels)
        pl.add_non_linear_NSR_to_links(channels_full=self.channels,
                                       channel_bandwidth=self.channel_bandwidth)
        SNR_list = pl.get_SNR_k_SP(self.channels, k_SP)

        avg_congestion = []
        equal_cost_paths = k_SP
        current_path = [[[] for i in range(nx.number_of_edges(graph))] for i in
                        range(nx.number_of_edges(graph))]
        for ind, item in enumerate(equal_cost_paths):  # loop over all equal cost paths
            # logging.debug(item)
            best_SNR_path = item[1][SNR_list[ind][1].index(min(SNR_list[ind][1]))] # find best SNR path in equal cost paths
            # best_SNR_path = item[1][-1]
            current_path[item[0][0] - 1][
                item[0][1] - 1] = best_SNR_path  # assign this as initial lightpath for source destination pair
            add_congestion(graph, best_SNR_path)  # add congestion for the best SNR path
            subbed = False
        for i in range(0, iter):  # loop over all source destination pairs until no more subs can be made
            subbed = False  # variable to keep track of if anything was able to be substituted
            for item in equal_cost_paths:  # loop over all source destination equal cost paths
                for path in item[1]:  # loop over all possible paths in that source destination pair

                    replace = check_congestion(graph, current_path[item[0][0]][item[0][
                        1]],
                                                    path)  # check if path should be replaced
                    if replace:

                        remove_congestion(graph, current_path[item[0][0]][
                                                   item[0][
                                                       1]])  # remove 1 congestion from all previous links
                        add_congestion(graph, path)  # add 1 congestion to all new links
                        current_path[item[0][0]][item[0][1]] = path  # set new current path

                        link = get_most_loaded_path_link(path)

                        subbed = True  # smth was substituted
                    else:
                        pass
            if not subbed:
                break  # break if nothing was subbed
            avg_congestion.append(get_average_congestion())
        df = pd.DataFrame(avg_congestion)
        df.to_csv(path_or_buf="Data\htest.csv")

        s_d_pairs = list(map(lambda x: x[0], equal_cost_paths))

        self.lightpath_routes = current_path
        self.SD_pairs = s_d_pairs
        paths = []
        for edge in self.SD_pairs:
            path = self.lightpath_routes[edge[0]][edge[1]]
            cost = path_cost(graph, path, weight=True)
            paths.append((edge, cost, path))
        paths = sorted(paths, key=sort_cost, reverse=True)
        if initial_demand:
            self.lightpath_routes_consecutive = paths
        self.lightpath_routes_consecutive_single = paths


    def add_wavelength_path_to_W(self, graph, W, path, wavelength, symetric=True):
        """
        Method to add a wavelength to a W matrix
        :param graph:       Graph to use - nx.Graph()
        :param W:           W matrix to add to - ndarray
        :param path:        Path to add the wavelength to - list
        :param wavelength:  Wavelength to add to - int
        :return:            The new W matrix - ndarray
        """
        graph_edges = list(graph.edges())
        path_edges = nodes_to_edges(path)
        for index, (s,d) in enumerate(graph_edges):
            if symetric:
                if (s,d) in path_edges or (d,s) in path_edges:
                    W[index, wavelength] = 1
            else:
                if (s,d) in path_edges:
                    W[index, wavelength] = 1
        return W

    def FF_return(self, graph, channels, W, path, return_all=False):
        """
        Method to return the first available wavelength for a path W: ExChannes matrix and a path.
        :param graph:       Graph to use - nx.Graph()
        :param channels:    Amount of Channels to use - int
        :param W:           Exchange matrix - ndarray
        :param path:        Path to find wavelength for - list
        :return:            Wavelength for path - int
        """
        P = np.zeros((len(list(graph.edges)), 1))  # path vector, Ex1, 1 if path includes edge, 0 if not
        graph_edges = list(graph.edges())
        path_edges = nodes_to_edges(path)
        for index, (s,d) in enumerate(graph_edges):  # creating path vector
            if (s,d) in path_edges or (d,s) in path_edges:
                P[index] = 1

        a = np.einsum('ij,ij->j', W, P)  # finding vector multiplication and then column sum
        #print(a)
        indeces = np.where(a == 0)  # only when the column sum is 0 means its a valid wavelength
        # print("graph edges: {}".format(graph_edges))
        # print("P: {}".format(P))
        # print("W: {}".format(W))
        # print("path: {}".format(path))
        # print("a: {}".format(a))
        # print("indeces: {}".format(indeces))
        # print(np.multiply(W, P))
        # print(np.sum(np.multiply(W, P), axis=1))
        try:
            if not return_all:
                min_wave = np.min(indeces)  # if no available wavelength it crashes
            else:
                min_wave = indeces
        except Exception as err:
            # print("ERROR: {}".format(err))
            return channels + 1  # return the +1 argument and handle externally
        return min_wave  # otherwise return the wavelength

    def FF_WA(self, graph, LA, channels, channel_bandwidth, rwa_assignment_previous=None):
        """
        Method to assign wavelengths for all paths previously assigned.
        :param graph:               Graph to use - nx.Graph()
        :param LA:                  Lightpath assignment - list
        :param channels:            Amount of channels available - int
        :param channel_bandwidth:   Channel bandwidth available - float
        :return:                    Wavelength assignment dictionary - dict
        """
        if rwa_assignment_previous is not None:
            rwa_assignment = rwa_assignment_previous
            W = np.zeros((len(list(self.graph.edges)), self.channels))
            for key in rwa_assignment:
                for path in rwa_assignment[key]:
                    W = self.add_wavelength_path_to_W(self.graph, W, path,
                                                      key)  # altering the W matrix to add the wavelength
            # print("W: {}".format(np.shape(W)))
        else:
            rwa_assignment = {i: [] for i in range(channels)}
            W = np.zeros((len(list(graph.edges)), channels))  # initialise W matrix

        for item in LA:  # loop over all lightpaths
            path = item[2]  # path of lightpath
            P = np.zeros((len(list(graph.edges)), 1))  # find the path vector P
            graph_edges = list(graph.edges())
            path_edges = nodes_to_edges(path)
            for index, item in enumerate(graph_edges):
                if item in path_edges or item[::-1] in path_edges:
                    P[index] = 1

            a = np.einsum('ij,ij->j', W,
                          P)  # find the column vector element wise multiplication and then the column vector sum
            indeces = np.where(a == 0)  # when the column vetor sum is 0 then it is a valid wavelength
            try:
                min_wave = np.min(indeces)
            except:
                #print("blocked")
                return True
            rwa_assignment[min_wave].append(path)
            for index, item in enumerate(graph_edges):
                if item in path_edges or item[::-1] in path_edges:
                    W[index, min_wave] = 1
        return rwa_assignment

    def edge_disjoint_routing(self, graph, connection_requests, T=8):
        connection_requests_list = []
        # current_path = self.k_SP_LA(graph, k_SP, connection_requests)
        # graph = update_congestion(graph, LA=current_path)
        # # current_path = [[[] for i in range(nx.number_of_edges(graph))] for i in
        # #                 range(nx.number_of_edges(graph))]
        # s_d_pairs = get_connection_requests_k_shortest_paths(k_SP, connection_requests)
        # graph.graph["current paths"] = current_path
        # graph.graph["connection requests"] = connection_requests
        # graph.graph["k-SP M"] = s_d_pairs

        for i in range(len(connection_requests)):
             for j in range(len(connection_requests)):
                if j > i:
                    for con in range(int(connection_requests[i, j])):
                        connection_requests_list.append((i, j))
        mu_len = len(connection_requests_list)
        num_nodes = len(graph)
        print(list(graph.nodes))
        edges = list(graph.edges)
        print(edges)
        # C = np.zeros((num_nodes, num_nodes))
        # for i in range(num_nodes):
        #     for j in range(num_nodes):
        #         if (i,j) in edges or (j, i) in edges:
        #             C[i,j] = graph[i][j]

        I = [[0 for i in range(num_nodes)] for j in range(num_nodes)]
        I_mu = np.asarray([np.asarray([np.asarray([0 for mu in range(mu_len)]) for i in range(num_nodes)]) for j in range(
                num_nodes)])
        lam = np.zeros((num_nodes, mu_len))
        for mu, item in enumerate(connection_requests_list):
            lam[item[0], mu] = 1
            lam[item[1], mu] = -1



        C_graph = nx.to_numpy_array(graph, weight="weight")
        C = np.zeros((num_nodes, num_nodes, 2*mu_len+1))
        for i in range(num_nodes):
            for j in range(num_nodes):
                for mu in range(2*mu_len+1):
                    if mu != 0:
                        C[i,j,mu] = C_graph[i,j]
                    else:
                        C[i, j, mu] = 0
        print(C)
        # exit()
        E_1 = np.zeros((num_nodes, num_nodes, 2*mu_len+1))
        E = np.random.rand(num_nodes, num_nodes, 2*mu_len+1)*0.1+3

        for t in range(T):
            if t == 0:
                pass
            else:

                d_t = self.calculate_convergence_variable(graph, E, E_1, C)

                E = np.copy(E_1)
                print("d_t: {}".format(d_t))
            if t == 150:
                exit()
            # cycle through time steps
            for node_i in graph.nodes:
                self.calculate_E_t_1(graph, node_i, E, E_1, C, t)

            # print("E(t+1) = {}".format(E_1))


            # for (i, j) in graph.edges:
            #     delta_i = list(graph.neighbors(i)) # neighbors of i without j
            #     delta_i.remove(j)
            #     for source, destination, paths in M:
            #         minimisation = []
            #         minimisation_paths = []
            #         for l in delta_i:
            #             graph_ijl_nodes = deepcopy(delta_i)
            #             graph_ijl_nodes.remove(i)
            #             graph_ijl_nodes.remove(l)
            #             graph_ijl = nx.complete_graph(graph_ijl_nodes)
            #             q_min = self.evaluate_q_min(graph, graph_ijl, (j,l))
            #             E_t, path = self.evaluate_min_cost(graph, (l, i), source, destination, paths)
            #             minimisation.append(q_min+E_t)
            #             minimisation_paths.append(path)
            #         minimised = np.argmin(minimisation)
            #         min_path = minimisation_paths[minimised]
            #         graph = remove_congestion(graph, graph.graph["current paths"][source-1][destination-1])
            #         graph = add_congestion(graph, min_path)
            #         graph.graph["current paths"][source-1][destination-1] = min_path
            #         cost = self.evaluate_edge_cost(graph, (i, j))

    def get_delta_i_minus(self, graph, i, _list):
        delta_i = list(graph.neighbors(i))
        for item in _list:
            delta_i.remove(item)
        return delta_i

    def calculate_convergence_variable(self, graph, E, E_1, C):
        M = int((np.shape(E)[2]-1)/2)
        d_t=0
        for i, j in graph.edges:
            mu_ijt = np.min(E[i-1,j-1,:]+E[i-1,j-1,:]-C[i-1,j-1, :])
            mu_ijt1 = np.min(E_1[i-1,j-1,:]+E_1[i-1,j-1,:]-C[i-1,j-1, :])
            print("delta_1: {}".format(mu_ijt))
            print("delta_2: {}".format(mu_ijt1))
            delta = mu_ijt1-mu_ijt

            d_t += 1-delta
        return d_t

    def calculate_E_t_1(self, graph, node_i, E, E_1, C, t):
        M = int((np.shape(E)[2]-1)/2)
        i = node_i - 1
        # for every node in the graph
        if nx.degree(graph, node_i) == 2:
            for node_j in graph.neighbors(node_i):
                j = node_j - 1
                for mu in range(np.shape(E)[2]):
                    L = self.get_delta_i_minus(graph, node_i, [node_j])
                    E_tli = []
                    for l in L:
                        # print("E[{},{},{}]: {}".format(l, i, mu, E[l-1, i, mu]))
                        # print(E[szszaeal-1,i])

                        E_tli.append(E[l - 1, i, mu])
                    E_tli = np.asarray(E_tli)
                    # print("min: {}".format(np.min(np.add(E_tli, q_min)) + C[i, j, mu]))
                    C[i, j, mu] = self.calculate_reinforcement_param(E, C, 0.002, i, mu, i, j)
                    E_1[i, j, mu] = E_tli[0] + C[i, j, mu]
        elif nx.degree(graph, node_i) == 3:
            for node_j in graph.neighbors(node_i):
                j = node_j - 1
                for mu in range(np.shape(E)[2]):
                    L = self.get_delta_i_minus(graph, node_i, [node_j])
                    E_tli = []
                    for l in L:
                        # print("E[{},{},{}]: {}".format(l, i, mu, E[l-1, i, mu]))
                        # print(E[l-1,i])

                        E_tli.append(E[l - 1, i, mu])
                    E_tli = np.asarray(E_tli)
                    # print("min: {}".format(np.min(np.add(E_tli, q_min)) + C[i, j, mu]))
                    C[i, j, mu] = self.calculate_reinforcement_param(E, C, 0.002, i, mu, i, j)
                    E_1[i, j, mu] = np.min(E_tli) + C[i, j, mu]
        else:
            graph_i = self.create_graph_i(graph, node_i)

            # calculating the weights of the graph_i
            for node_k, node_l in graph_i.edges:
                k = node_k - 1
                l = node_l - 1
                Q_edge = E[k, i, 0] + E[l, i, 0] - np.min(np.add(E[k, i, 1:M+1], E[l, i, M+1:]))
                print("E[k, i, 0] = {}".format(E[k, i, 0]))
                print("E[l, i, 0] = {}".format(E[l, i, 0]))
                print("E[k, i] = {}".format(E[k, i, 1:M+1]))
                print("E[i, l] = {}".format(E[i, l, M+1:]))
                # print("min(np.add(E[k, i], E[i, l]) = {}".format(np.min(np.add(E[k, i], E[i, l]))))
                print("Q edge: {}".format(Q_edge))
                graph_i[node_k][node_l]["weight"] = Q_edge

            for node_j in graph.neighbors(node_i):
                j = node_j - 1
                q_min = self.calculate_q_min(graph, graph_i, node_i, node_j, E)

                for mu in range(np.shape(E)[2]):
                    L = self.get_delta_i_minus(graph, node_i, [node_j])
                    E_tli = []
                    for l in L:
                        # print("E[{},{},{}]: {}".format(l, i, mu, E[l-1, i, mu]))
                        # print(E[l-1,i])

                        E_tli.append(E[l - 1, i, mu])
                    E_tli = np.asarray(E_tli)
                    # print("min: {}".format(np.min(np.add(E_tli, q_min)) + C[i, j, mu]))
                    C[i,j,mu] = self.calculate_reinforcement_param(E, C, 0.2, t, mu, i, j)
                    E_1[i, j, mu] = np.min(np.add(E_tli, q_min)) + C[i, j, mu]
                    if mu == 0:
                        print("E_t[0]:{}".format(E[i, j, mu]))
                        print("E_t_1[0]:{}".format(np.min(np.add(E_tli, q_min)) + C[i, j, mu]))

    def calculate_q_min(self, graph, graph_i, i, j, E):

        q_min = []
        L = self.get_delta_i_minus(graph, i, [j])
        for l in L:
            graph_ijl = self.create_graph_ijl(graph, i, j, l)
            for e1, e2 in graph_ijl.edges:
                graph_ijl[e1][e2]["weight"] = graph_i[e1][e2]["weight"]

            # M = nx.matching.max_weight_matching(graph_ijl)
            # M = nx.matching.maximal_matching(graph_ijl)

            M = nx.max_weight_matching(graph_ijl)

            # M_i = nx.matching.max_weight_matching(graph_i)
            print("M: {}".format(M))
            print("weights: {}".format([graph_ijl[e1][e2]["weight"] for e1,e2 in graph_ijl.edges()]))
            # print("M_i: {}".format(M_i))
            print("degree i: {}".format(nx.degree(graph, i)))
            print("nodes ijl: {}".format(list(graph_ijl.nodes)))
            print("edges ijl: {}".format(list(graph_ijl.edges)))
            M_weights = []
            for e1, e2 in M:
                M_weights.append(graph_ijl[e1][e2]["weight"])
            # print("Mjl: {}".format(M_weights))
            try:
                M_jl = np.max(M_weights)
            except:
                # M_weights = []
                # for e1, e2 in M:
                #     M_weights.append(graph_i[e1][e2]["weight"])
                # M_jl = np.max(M_weights)
                M_jl = 0

            # M_jl = np.max(M_weights)

            # print("M_jl: {}".format(M_jl))

            set_k = self.get_delta_i_minus(graph, i, [j, l])
            e_sum = 0
            for _k in set_k:
                e_sum += E[_k-1, i-1, 0]
            q_min_jl = -M_jl + e_sum
            q_min.append(q_min_jl)
        return np.asarray(q_min)

    def create_graph_i(self, graph, i):
        graph_i_nodes = list(graph.neighbors(i))
        graph_i = nx.complete_graph(graph_i_nodes)
        return graph_i

    def create_graph_ijl(self, graph, i, j, l):
        graph_ijl_nodes = list(graph.neighbors(i))
        graph_ijl_nodes.remove(j)
        graph_ijl_nodes.remove(l)
        graph_ijl = nx.complete_graph(graph_ijl_nodes)
        return graph_ijl

    def calculate_reinforcement_param(self, E, C, p, t, mu, i, j):
        gamma_t = t*p
        h_ijt = E[i,j,mu]+ E[i, j,mu] - C[i,j, mu]
        c_t_1 = C[i,j, mu] + gamma_t* h_ijt
        return c_t_1

    def evaluate_min_cost(self, graph, edge, source, destination, paths):
        cost_list = []

        remove_congestion(graph, graph.graph["current paths"][source-1][destination-1])
        for path in paths:
            add_congestion(graph, path)
            cost_list.append(graph[edge[0]][edge[1]]["congestion"])
            remove_congestion(graph, path)
        min_cost_ind = np.argmin(cost_list)
        return cost_list[min_cost_ind], paths[min_cost_ind]

    def evaluate_q_min(self, graph, graph_ijl, edge):

        M = nx.matching.max_weight_matching(graph_ijl)



    def evaluate_edge_cost(self, graph, edge):
        pass
