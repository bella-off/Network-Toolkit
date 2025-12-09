import c_tools
import networkx as nx
path = [((1,2),4)]
graph = nx.Graph()
graph.add_edge(1,2)
wavelength = 1
edge_assignment = {(1,2):{core:[0]for core in range(2)}}
print(edge_assignment)
# edge_assignment[(1,2)][3] = [0]
xt_matrix = [[0,1],[1,0]]
cores = 2

print(c_tools.calculate_xt_path_c(path, wavelength, edge_assignment, xt_matrix, graph, cores))

# list path, int wavelength, dict edge_assignment, list cross_talk_matrix, object graph, int cores