cpdef float calculate_xt_path_c(list path, int wavelength, dict edge_assignment, list cross_talk_matrix, object graph, int cores):
    cdef double xt_acc = 0.0
    for edge, core in path:
        occupied_cores = [core for core in range(cores) if wavelength in edge_assignment[edge][core]]
        for occ_core in occupied_cores:
            xt_acc += float(cross_talk_matrix[occ_core][core ] *graph[edge[0]][edge[1]]["weight"] ) *float(80)
    return xt_acc


