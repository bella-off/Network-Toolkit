cimport numpy as np
from libcpp.map cimport map
from libcpp.vector cimport vector
from libcpp.utility cimport pair

cpdef float calculate_xt_path_c(vector[pair[pair[int, int], int]] path, int wavelength,  dict edge_assignment,
                                 vector[vector[float]] cross_talk_matrix,  np.ndarray[np.npy_float64, ndim=2] weights, int cores):
    #vector[pair[pair[int, int], int]]  vector[vector[float]]
    # print(weights[50,50])
    cdef float xt_acc = 0.0
    cdef int size = len(path)
    for i in range(size):
        # edge = path[i].first
        # cdef int core = path[i][1]
    # for edge, core in path:
    #     for _core in range(cores):
            # if wavelength in edge_assignment[path[i].first][_core]:
            #     xt_acc +=cross_talk_matrix[_core][path[i].second] *weights[path[i].first.first-1, path[i].first.second-1]*80

        occupied_cores = [_core for _core in range(cores) if wavelength in edge_assignment[path[i].first][_core]]
        for occ_core in occupied_cores:
                xt_acc += cross_talk_matrix[occ_core][path[i].second] *weights[path[i].first.first-1, path[i].first.second-1]*80

        # for _core in range(cores):
        #     length = len(edge_assignment[path[i].first][_core])
        #     for wavelength_occ in edge_assignment[path[i].first][_core]:
        #         # print("wavelength: {}".format(edge_assignment[path[i].first][_core][j]))
        #         if wavelength == wavelength_occ and path[i].second != _core:
        #             # print("path: {}".format(path))
        #             # print("other core: {}".format(_core))
        #             # print("path core: {}".format(path[i].second))
        #             # print("xt_acc: {}".format(xt_acc))
        #             # print("edge: {}->{}".format(path[i].first.first - 1, path[i].first.second - 1))
        #             # print("weights:{}".format(weights[
        #             #     path[i].first.first - 1, path[i].first.second - 1]))
        #             # print("adding xt: {}".format(cross_talk_matrix[_core][path[i].second] * weights[
        #             #     path[i].first.first - 1, path[i].first.second - 1] * 80))
        #             # print("cross talk: {}".format(cross_talk_matrix[_core][path[i].second]))
        #             # print("weights: {}".format(weights[path[i].first.first-1, path[i].first.second-1]))
        #             xt_acc += cross_talk_matrix[_core][path[i].second]*weights[path[i].first.first-1, path[i].first.second-1]*80
            # occupied_cores = [_core for _core in range(cores) if wavelength in edge_assignment[edge][_core]]
        # print(cross_talk_matrix)
        #     for occ_core in occupied_cores:
        #         xt_acc += cross_talk_matrix[occ_core][core ] *weights[edge[0]][edge[1]]*80
    # print(xt_acc)
    return xt_acc


# cpdef list choose_core_c(object graph, int s, int d, list chosen_cores, list xt_matrix, list occupied_cores, int cores):
#     cdef list non_occupied_cores = list(set(range(cores)) ^ set(occupied_cores))
#     cross_talk = [sum([xt_matrix[core][other_core] * graph[s][d]["weight"] * 80
#                        for other_core in occupied_cores]) for core in non_occupied_cores]
#
#     min_xt_ind = np.argmin(cross_talk)
#     chosen_cores.append(list(non_occupied_cores)[min_xt_ind])
#     return chosen_cores


# cpdef check_other_paths_xt_c(object graph, list chosen_path, list chosen_cores, dict rwa_assignment, int wavelength,
#                            float xt_threshold, list xt_matrix, dict edge_assignment, int cores):
#     # from .. import Heuristics_c
#     path_core_set = rwa_assignment[wavelength]
#     # path_set = [[edge for edge, core in path] for path in path_core_set]
#     path_core_set = [path for path in path_core_set if
#                      any(edge in chosen_path for edge, core in path)]
#     for occ_path in path_core_set:
#         # for edge, core in path:
#         xt_acc = calculate_xt_path_c(occ_path, wavelength, edge_assignment, xt_matrix, graph, cores)
#         # Heuristics_c.calculate_xt_path_c(path, wavelength, edge_assignpment, xt_matrix, graph, cores)
#         # xt_acc = self.calculate_xt_path(occ_path, wavelength, edge_assignment,
#         #                                 xt_matrix, graph, cores=cores)
#         occ_dict = {edge: core for edge, core in occ_path}
#         occ_edges = [edge for edge, core in occ_path]
#         intersect = list(set(occ_edges).intersection(set(chosen_path)))
#         for edge in intersect:
#             edge_idx = chosen_cores[chosen_path.index(edge)]
#             occ_edge_idx = occ_dict[edge]
#             xt_matrix_val = xt_matrix[edge_idx][occ_edge_idx] * 80.0 * \
#                             graph[edge[0]][edge[1]]["weight"]
#             xt_acc += xt_matrix_val
#             if xt_acc > xt_threshold:
#                 return False
#     return True