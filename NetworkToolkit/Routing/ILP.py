# from .. import Tools
import copy
from ..PhysicalLayer import PhysicalLayer
import networkx as nx
import math
import numpy as np
from cffi import FFI
ffi = FFI()
CData = ffi.CData
from tqdm import tqdm
import traceback
from ..Routing import Tools

class ILP():
    def __init__(self, graph, channels, channel_bandwidth):
        self.graph = graph
        self.channels = channels
        self.channel_bandwidth = channel_bandwidth

        self.SNR_list = None


    def maximise_uniform_set_demands(self):
        pass

    def minimise_congestion(self, T, e=0, k=1, solver_name="GRB", max_time=1000):
        import mip.model as mip
        k_SP = Tools.get_k_shortest_paths_MNH(self.graph, e=e, k=k)  # k shortest paths
        W = self.channels  # number of wavelengths
        K = len(k_SP)  # number of node pairs
        E = len(list(self.graph.edges()))  # number of edges
        edges = list(self.graph.edges)  # list of edges

        # ILP object model
        ILP = mip.Model('ILP', solver_name=solver_name)
        ILP.verbose = 0

        # Variables
        delta_i = [[[1 if (edges[_e] in Tools.nodes_to_edges(k_SP[i][1][k]) or (edges[_e][1], edges[_e][0]) in
                           Tools.nodes_to_edges(k_SP[i][1][k])) else 0 for
                     _e in range(E)] for k in range(len(k_SP[i][1]))] for i in range(
            len(k_SP))]

        delta = [[[ILP.add_var(var_type="B") for w in range(W)] for p in range(
            len(k_SP[k][1]))] for k in range(K)]
        epsilon = [ILP.add_var(var_type="I") for e in range(E)]
        # print("T: {}".format(T))
        # print("kSP: {}".format(k_SP))
        T_c = [T[z[0][0] - 1, z[0][1] - 1] for z in k_SP]
        # print("T_c: {}".format(T_c))

        # u_w = [ILP.add_var(var_type=mip.BINARY) for w in range(W)]

        # ILP.objective = mip.minimize(np.mean([mip.xsum(u_w[w] for w in range(W))] for e in E]))
        ILP.objective = mip.minimize(mip.xsum(epsilon[e] for e in range(E)))

        # Constraint 1
        for _e in range(E):
            for w in range(W):
                ILP.add_constr(mip.xsum(delta[i][k][w] * delta_i[i][k][_e] for i in range(len(k_SP)) for k in range(len(k_SP[i][1]))) <= 1)

        # constraint 2:
        for z in range(K):
            ILP.add_constr(mip.xsum(delta[z][k][w] for k in range(len(k_SP[z][1])) for w in range(W)) == T_c[z])

        # constraint 3:
        for e in range(E):
            ILP.add_constr(epsilon[e] >= mip.xsum(delta[z][k][w] * delta_i[z][k][e] for z in range(K) for k in range(
                len(
                k_SP[z][1])) for w in range(W)))
        # Optimise
        ILP.emphasis = 2
        ILP.optimize(max_seconds=max_time)
        if ILP.num_solutions:
            print("objective values: {}".format(ILP.objective_values))
        rwa_assignment = self.convert_delta_to_rwa_assignment(delta, k_SP, W)
        # print(ILP.objective_values)
        # print(rwa_assignment)
        if len(ILP.objective_values) < 1:
            return True
        return rwa_assignment
    def maximise_throughput(self,T, e=0, k=1, solver_name="GRB", max_time=1000):

        import mip.model as mip
        k_SP = Tools.get_k_shortest_paths_MNH(self.graph, e=e, k=k, weighted='weight')  # k shortest paths
        W = self.channels  # number of wavelengths
        K = len(k_SP)  # number of node pairs
        E = len(list(self.graph.edges()))  # number of edges
        edges = list(self.graph.edges)  # list of edges
        # Add estimate of worst case SNR for every path found (full occupation)
        # pl = PhysicalLayer(self.graph, self.channels, self.channel_bandwidth)
        # pl.add_wavelengths_full_occupation(channels_full=self.channels)
        # pl.add_uniform_launch_power_to_links(self.channels)
        # pl.add_non_linear_NSR_to_links(channels_full=self.channels,
        #                                channel_bandwidth=self.channel_bandwidth)

        # ILP object model
        ILP = mip.Model('ILP', solver_name=solver_name)
        ILP.verbose = 0

        # Variables
        # SNR_list = pl.get_SNR_k_SP(self.channels, k_SP)
        SNR_list = self.SNR_list
        C = [[float(self.channel_bandwidth*np.log2(1+SNR_list[i][1][k])) for k in range(
                                len(SNR_list[i][1]))] for i in range(len(SNR_list))]

        delta_i = [[[1 if (edges[_e] in Tools.nodes_to_edges(k_SP[i][1][k]) or (edges[_e][1], edges[_e][0]) in
                           Tools.nodes_to_edges(k_SP[i][1][k])) else 0 for
                     _e in range(E)] for k in range(len(k_SP[i][1]))] for i in range(
            len(k_SP))]

        delta = [[[ILP.add_var(var_type="B") for w in range(W)] for p in range(
            len(k_SP[k][1]))] for k in range(K)]
        # print("T: {}".format(T))
        # print("kSP: {}".format(k_SP))
        T_c = [T[z[0][0] - 1, z[0][1] - 1] for z in k_SP]
        # print("T_c: {}".format(T_c))

        # u_w = [ILP.add_var(var_type=mip.BINARY) for w in range(W)]

        ILP.objective = mip.maximize(mip.xsum(C[i][k]*delta[i][k][w] for i in range(K) for k in range(len(k_SP[i][
                                                                                                              1]))
                                              for w in range(W)))

        # Constraint 1
        for _e in range(E):
            for w in range(W):
                ILP.add_constr(mip.xsum(delta[i][k][w] * delta_i[i][k][_e] for i in range(
                    len(k_SP)) for k in range(len(k_SP[i][1]))) <= 1)

        # # constraint 2:
        # for z in range(K):
        #     for k in range(0, len(k_SP[z][1])):
        #         for w in range(W):
        #             ILP.add_constr(u_w[w] >= delta[z][k][w])
        #             ILP.add_constr(u_w[w] <= 1)
        #             # ILP += u_w[w] <= 1

        # constraint 3:
        for z in range(K):
            ILP.add_constr(mip.xsum(delta[z][k][w] for k in range(len(k_SP[z][1])) for w in range(W)) == T_c[z])

        # Optimise
        ILP.emphasis = 2
        ILP.optimize(max_seconds=max_time)
        # if ILP.num_solutions:
        #     print("objective values: {}".format(ILP.objective_values))
        rwa_assignment = self.convert_delta_to_rwa_assignment(delta, k_SP, W)
        # print(ILP.objective_values)
        # print(rwa_assignment)
        if len(ILP.objective_values) < 1:
            return True
        return rwa_assignment
    def maximise_throughput_unchanged(self,T, e=0, k=1, solver_name="GRB", max_time=1000, snr_profile=None, min_snr=None):

        import mip.model as mip
        k_SP = Tools.get_k_shortest_paths_MNH(self.graph, e=e, k=k, weighted='weight')  # k shortest paths
        W = self.channels  # number of wavelengths
        K = len(k_SP)  # number of node pairs
        E = len(list(self.graph.edges()))  # number of edges
        edges = list(self.graph.edges)  # list of edges
        # Add estimate of worst case SNR for every path found (full occupation)
        # pl = PhysicalLayer(self.graph, self.channels, self.channel_bandwidth)
        # pl.add_wavelengths_full_occupation(channels_full=self.channels)
        # pl.add_uniform_launch_power_to_links(self.channels)
        # pl.add_non_linear_NSR_to_links(channels_full=self.channels,
        #                                channel_bandwidth=self.channel_bandwidth)

        # ILP object model
        ILP = mip.Model('ILP', solver_name=solver_name)
        ILP.verbose = 0

        # Variables
        # SNR_list = pl.get_SNR_k_SP(self.channels, k_SP)
        SNR_list = self.SNR_list
        C = [[float(self.channel_bandwidth*np.log2(1+SNR_list[i][1][k])) for k in range(
                                len(SNR_list[i][1]))] for i in range(len(SNR_list))]

        delta_i = [[[1 if (edges[_e] in Tools.nodes_to_edges(k_SP[i][1][k]) or (edges[_e][1], edges[_e][0]) in
                           Tools.nodes_to_edges(k_SP[i][1][k])) else 0 for
                     _e in range(E)] for k in range(len(k_SP[i][1]))] for i in range(
            len(k_SP))]

        delta = [[[ILP.add_var(var_type="B") for w in range(W)] for p in range(
            len(k_SP[k][1]))] for k in range(K)]
        # print("T: {}".format(T))
        # print("kSP: {}".format(k_SP))
        T_c = [T[z[0][0] - 1, z[0][1] - 1] for z in k_SP]
        # print("T_c: {}".format(T_c))

        # u_w = [ILP.add_var(var_type=mip.BINARY) for w in range(W)]

        ILP.objective = mip.maximize(mip.xsum(C[i][k]*delta[i][k][w] for i in range(K) for k in range(len(k_SP[i][
                                                                                                              1]))
                                              for w in range(W)))

        # Constraint 1
        for _e in range(E):
            for w in range(W):
                ILP.add_constr(mip.xsum(delta[i][k][w] * delta_i[i][k][_e] for i in range(
                    len(k_SP)) for k in range(len(k_SP[i][1]))) <= 1)

        # # constraint 2:
        # for z in range(K):
        #     for k in range(0, len(k_SP[z][1])):
        #         for w in range(W):
        #             ILP.add_constr(u_w[w] >= delta[z][k][w])
        #             ILP.add_constr(u_w[w] <= 1)
        #             # ILP += u_w[w] <= 1

        # constraint 3:
        for z in range(K):
            ILP.add_constr(mip.xsum(delta[z][k][w] for k in range(len(k_SP[z][1])) for w in range(W)) == T_c[z])

        # Optimise
        ILP.emphasis = 2
        ILP.optimize(max_seconds=max_time)
        # if ILP.num_solutions:
        #     print("objective values: {}".format(ILP.objective_values))
        rwa_assignment = self.convert_delta_to_rwa_assignment(delta, k_SP, W)
        # print(ILP.objective_values)
        # print(rwa_assignment)
        if len(ILP.objective_values) < 1:
            return True
        return rwa_assignment


    def maximise_throughput2(self,T, e=0, k=1, solver_name="GRB", max_time=500, snr_profile=None, min_snr=None,
                             threads=10,
                             node_file_dir="/scratch/datasets/gurobi/nodefiles",
                             node_file_start=0.1,
                             blocking_rate=0.01,
                             emphasis=2, max_gap=1e-4, max_solutions=100):

        import mip.model as mip
        import mip as MIP
        k_SP_double = Tools.get_k_shortest_paths_MNH(self.graph, e=e, k=k, weighted='weight')  # k shortest paths
        k_SP = k_SP_double
        # for i in range(1, len(self.graph) + 1):
        #     for j in range(1, len(self.graph) + 1):
        #         if i == j:
        #             pass
        #         elif i < j:
        #             pass
        #         else:
        #             k_SP[(i, j)] = k_SP_double[(i, j)]
        # for z in k_SP:
        #     for path in (k_SP[z]):
        #         for s, d in Tools.nodes_to_edges(path):
        #             if (s, d) not in self.graph.edges and (d, s) not in self.graph.edges:
        #                 print("path not valid")
        #             assert (s, d) in self.graph.edges or (d, s) in self.graph.edges

        W = self.channels  # number of wavelengths
        K = len(k_SP)  # number of node pairs
        E = len(list(self.graph.edges()))  # number of edges
        edges = list(self.graph.edges)  # list of edges
        # Add estimate of worst case SNR for every path found (full occupation)
        # pl = PhysicalLayer(self.graph, self.channels, self.channel_bandwidth)
        # pl.add_wavelengths_full_occupation(channels_full=self.channels)
        # pl.add_uniform_launch_power_to_links(self.channels)
        # pl.add_non_linear_NSR_to_links(channels_full=self.channels,
        #                                channel_bandwidth=self.channel_bandwidth)

        # ILP object model
        ILP = mip.Model('ILP', solver_name=solver_name)
        ILP.verbose = 0
        ILP.threads = threads
        ILP.solver.set_dbl_param("NodeFileStart", node_file_start)

        def set_str_param(param: str, value: str):
            MIP.gurobi.ffi.cdef("""int GRBsetstrparam(GRBenv *env, const char *paramname, const char *value); """,
                                override=True)

            # print(MIP.gurobi.grblib)
            GRBsetstrparam = MIP.gurobi.grblib.GRBsetstrparam
            env = MIP.gurobi.GRBgetenv(ILP.solver._model)
            # error = GRBsetdblparam(env, param.encode("utf-8"), float(value))
            error = GRBsetstrparam(env, param.encode("utf-8"), value.encode("utf-8"))
            if error != 0:
                raise MIP.gurobi.ParameterNotAvailable(
                    "Error setting gurobi double param {}  to {}".format(param, value)
                )

        if node_file_dir != None:
            set_str_param("NodeFileDir", node_file_dir)

        # Variables
        # SNR_list = pl.get_SNR_k_SP(self.channels, k_SP)
        SNR_list = self.create_snr_list(k_SP_double, snr_profile)

        C = []
        for i in range(len(SNR_list)):
            C_temp = []
            for k, snr_vals in enumerate(SNR_list[i][1]):
                C_temp_temp = []
                for w in range(len(snr_vals)):
                    C_temp_temp.append(float(2 * self.channel_bandwidth * np.log2(1 + SNR_list[i][1][k][w])))
                C_temp.append(C_temp_temp)
            C.append(C_temp)
        # C = copy.deepcopy(SNR_list)
        # for i in C:
        #     for k, path in enumerate(SNR_list[i]):
        #         C_temp_temp = []
        #         for w in range(W):
        #             C_temp_temp.append(float(2 * self.channel_bandwidth * np.log2(1 + SNR_list[i][k][w])))
        #         C[i][k] = C_temp_temp

        # C = [[float(self.channel_bandwidth*np.log2(1+SNR_list[i][1][k])) for k in range(
        #                         len(SNR_list[i][1]))] for i in range(len(SNR_list))]

        delta_i = [[[1 if (edges[_e] in Tools.nodes_to_edges(k_SP[i][1][k]) or (edges[_e][1], edges[_e][0]) in
                           Tools.nodes_to_edges(k_SP[i][1][k])) else 0 for
                     _e in range(E)] for k in range(len(k_SP[i][1]))] for i in range(
            len(k_SP))]

        delta = [[[ILP.add_var(var_type="B") for w in range(W)] for p in range(
            len(k_SP[k][1]))] for k in range(K)]
        # print("T: {}".format(T))
        # print("kSP: {}".format(k_SP))
        # T_c = [T[z[0][0] - 1, z[0][1] - 1] for z in k_SP]
        T_c = [T[z[0][0]-1][z[0][1]-1] for z in k_SP]
        # T_c = [200*1e12 for z in k_SP]
        # print("T_c: {}".format(T_c))

        # u_w = [ILP.add_var(var_type=mip.BINARY) for w in range(W)]

        _C = ILP.add_var(var_type="I")

        # Constraint 1
        for _e in range(E):
            for w in range(W):
                ILP.add_constr(mip.xsum(delta[i][k][w] * delta_i[i][k][_e] for i in range(
                    len(k_SP)) for k in range(len(k_SP[i][1]))) <= 1)

        if blocking_rate != 0:
            t_c_np = np.asarray(T)
            edge_wave_dict = {edge: [0 for w in range(W)] for edge in self.graph.edges}
            edge_wave_dict_reverese = {(d, s): [0 for w in range(W)] for (s, d) in self.graph.edges}
            edge_wave_dict = {**edge_wave_dict, **edge_wave_dict_reverese}
            # # print("operating on blocking: {}".format(blocking_rate))
            # for i, (s, d) in enumerate(k_SP.keys()):
            #     # ILP.add_constr(mip.xsum(delta[i][k][w] for k in range(
            #     #     len(k_SP[(s, d)])) for w in range(W)) >= M * T_c[s - 1][d - 1], "M1")
            #     ILP.add_constr(mip.xsum(delta[i][k][w] * C[i][k][w] for k in range(
            #         len(k_SP[(s, d)])) for w in range(W)) <= _C * T[s - 1][d - 1], "M1")
            for i, k in enumerate(k_SP):
                ILP.add_constr(mip.xsum(delta[i][k][w] * C[i][k][w] for k in range(len(k[1])) for w in range(W)) <= _C *
                               T[k[0][0] - 1][k[0][1] - 1], "M1")

            # ILP.add_constr(
            # mip.xsum(M * T_c[s - 1][d - 1] for z, (s, d) in enumerate(k_SP.keys())) - mip.xsum(
            #     delta[z][k][w] for z, (s, d) in enumerate(k_SP.keys()) for k, path in enumerate(k_SP[(s, d)])
            #     for w in range(W)) <= blocking_rate * mip.xsum(
            #     M * T_c[s - 1][d - 1] for z, (s, d) in enumerate(k_SP.keys())))
            # ILP.add_constr(
            #     mip.xsum(_C * T[s - 1][d - 1] for z, (s, d) in enumerate(k_SP.keys())) - mip.xsum(
            #         delta[z][k][w] * C[z][k][w] for z, (s, d) in enumerate(k_SP.keys()) for k, path in enumerate(k_SP[(s, d)])
            #         for w in range(W)) <= blocking_rate * mip.xsum(
            #         _C * T[s - 1][d - 1] for z, (s, d) in enumerate(k_SP.keys())))
            ILP.add_constr(
                mip.xsum(_C * T[k[0][0] - 1][k[0][1] - 1] for z, k in enumerate(k_SP)) - mip.xsum(
                    delta[z][k][w] * C[z][k][w] for z, k_ in enumerate(k_SP) for k, path in
                    enumerate(k_[1])
                    for w in range(W)) <= blocking_rate * mip.xsum(
                    _C * T[k[0][0] - 1][k[0][1] - 1] for z, k in enumerate(k_SP)))

        # # constraint 2:
        # for z in range(K):
        #     for k in range(0, len(k_SP[z][1])):
        #         for w in range(W):
        #             ILP.add_constr(u_w[w] >= delta[z][k][w])
        #             ILP.add_constr(u_w[w] <= 1)
        #             # ILP += u_w[w] <= 1

        # constraint 3:

        # for z in range(K):
        #     # ILP.add_constr(mip.xsum(delta[z][k][w] for k in range(len(k_SP[z][1])) for w in range(W)) == T_c[z])
        #     ILP.add_constr(mip.xsum(delta[z][k][w] for k in range(len(k_SP[z][1])) for w in range(W)) >= T_c[z])

        # Optimise
        ILP.add_constr(_C >= 0)
        #TODO====================================
        # ILP.objective = mip.maximize(mip.xsum())
        ILP.objective = mip.maximize(mip.xsum(
            delta[z][k][w] for z, k_ in enumerate(k_SP) for k, path in enumerate(k_[1]) for w in
            range(W)))
        ILP.sense = "MAX"
        ILP.emphasis = emphasis
        ILP.max_solutions = max_solutions
        ILP.max_mip_gap = max_gap
        # print("optimising 1...single fibre")
        status = ILP.optimize(max_seconds=max_time)
        # ILP.emphasis = 2
        # ILP.optimize(max_seconds=max_time)
        # # if ILP.num_solutions:
        # #     print("objective values: {}".format(ILP.objective_values))
        rwa_assignment = self.convert_delta_to_rwa_assignment(delta, k_SP, W, dict_data=True)
        # print(ILP.objective_values)
        # print(rwa_assignment)
        if len(ILP.objective_values) < 1:
            return True
        return rwa_assignment


    def create_snr_list(self, ksp, snr_profile_):
        snr_list_out = copy.deepcopy(ksp)
        for i, node_pairs in enumerate(ksp):
            snr_node_pair = []
            for k, path in enumerate(node_pairs[1]):
                snr_temp = []
                for w in snr_profile_:
                    snr_temp.append(self.get_snr(path, w))
                snr_node_pair.append(snr_temp)
            snr_list_out[i] = list(snr_list_out[i])
            snr_list_out[i][1] = snr_node_pair
            snr_list_out[i] = tuple(snr_list_out[i])
        return snr_list_out
    def create_snr_list2(self, ksp, snr_profile_):
        snr_list_out = copy.deepcopy(ksp)
        for i, node_pairs in enumerate(ksp):
            snr_node_pair = []
            for k, path in enumerate(ksp[node_pairs]):
                snr_temp = []
                for w in snr_profile_:
                    snr_temp.append(self.get_snr(path, w))
                snr_node_pair.append(snr_temp)
            snr_list_out[node_pairs] = list(snr_list_out[node_pairs])
            snr_list_out[node_pairs] = snr_node_pair
            # snr_list_out[node_pairs] = tuple(snr_list_out[node_pairs])
        return snr_list_out

    def create_snr_list_max_cap(self, ksp, snr_profile_):
        snr_list_out = copy.deepcopy(ksp)
        for i, node_pairs in enumerate(ksp):
            snr_node_pair = []
            for k, path in enumerate(node_pairs[1]):
                snr_temp = []
                for w in snr_profile_:
                    snr_temp.append(self.get_snr(path, w))
                snr_node_pair.append(min(snr_temp))
            snr_list_out[i] = list(snr_list_out[i])
            snr_list_out[i][1] = snr_node_pair
            snr_list_out[i] = tuple(snr_list_out[i])
        return snr_list_out

    def create_snr_list_unchanged(self, ksp, snr_profile_):
        snr_list_out = copy.deepcopy(ksp)
        for i, node_pairs in enumerate(ksp):
            snr_node_pair = []
            for k, path in enumerate(node_pairs[1]):
                snr_temp = []
                for w in snr_profile_:
                    snr_temp.append(self.get_snr(path, w))
                snr_node_pair.append(snr_temp)
            snr_list_out[i] = list(snr_list_out[i])
            snr_list_out[i][1] = snr_node_pair
            snr_list_out[i] = tuple(snr_list_out[i])
        return snr_list_out


    def minimise_wavelengths_used(self,T, e=0, k=1, solver_name="GRB", max_time=1000):
        """
        Method to route a connection request matrix via ILP with minimum amount of wavelengths used.

        :return: rwa_assignment, objective_values
        """
        import mip.model as mip
        from mip import Model, MAXIMIZE, CBC, INTEGER, OptimizationStatus
        k_SP = Tools.get_k_shortest_paths_MNH(self.graph, e=e, k=k) # k shortest paths
        W = self.channels  # number of wavelengths
        K = len(k_SP)  # number of node pairs
        E = len(list(self.graph.edges()))  # number of edges
        edges = list(self.graph.edges)  # list of edges

        # ILP object model
        ILP = mip.Model('ILP', solver_name=solver_name)
        ILP.verbose = 0

        # Variables
        delta_i = [[[1 if (edges[_e] in Tools.nodes_to_edges(k_SP[i][1][k]) or (edges[_e][1], edges[_e][0]) in
                           Tools.nodes_to_edges(k_SP[i][1][k])) else 0 for
                     _e in range(E)] for k in range(len(k_SP[i][1]))] for i in range(
            len(k_SP))]

        delta = [[[ILP.add_var(var_type="B") for w in range(W)] for p in range(
            len(k_SP[k][1]))] for k in range(K)]
        # print("T: {}".format(T))
        # print("kSP: {}".format(k_SP))
        T_c = [T[z[0][0]-1, z[0][1]-1] for z in k_SP]
        # print("T_c: {}".format(T_c))

        u_w = [ILP.add_var(var_type="B") for w in range(W)]

        ILP.objective = mip.minimize(mip.xsum(u_w[w] for w in range(W)))

        # Constraint 1
        for _e in range(E):
            for w in range(W):
                ILP.add_constr(mip.xsum(delta[i][k][w] * delta_i[i][k][_e] for i in range(
                    len(k_SP)) for k in range(len(k_SP[i][1]))) <= 1)

        # constraint 2:
        for z in range(K):
            for k in range(0, len(k_SP[z][1])):
                for w in range(W):
                    ILP.add_constr(u_w[w] >= delta[z][k][w])
                    ILP.add_constr(u_w[w] <= 1)
                    # ILP += u_w[w] <= 1

        # constraint 3:
        for z in range(K):
            ILP.add_constr(mip.xsum(delta[z][k][w] for k in range(len(k_SP[z][1])) for w in range(W)) == T_c[z])

        # Optimise
        ILP.emphasis = 2
        ILP.optimize(max_seconds=max_time)
        # if ILP.num_solutions:
        #     print("objective values: {}".format(ILP.objective_values))
        rwa_assignment = self.convert_delta_to_rwa_assignment(delta, k_SP, W)
        # print(ILP.objective_values)
        # print(rwa_assignment)
        if len(ILP.objective_values) <1:
            return True
        return rwa_assignment

    def maximise_connection_demand_multi_fibre(self, T_c=None, e=1, k=5,
                                    solver_name="GRB", max_time=1000, _id=0, node_file_start=0.1, threads=10,
                                    emphasis=2, max_gap=1e-4, max_solutions=100,
                                    node_file_dir="/scratch/datasets/gurobi/nodefiles", blocking_rate=0, fibres=6, 
                                    xt_matrix=None, xt_thresh=None, ccc=False, InS=False):
            import mip.model as mip
            import mip as MIP
            # print("graph edges: {}".format(self.graph.edges))
            # print("k: {}".format(k))
            # print("edges: {}".format(self.graph.number_of_edges()))
            if type(self.graph) == nx.classes.multigraph.MultiGraph:
                # print("multi graph!")
                multi_graph = self.graph
                k_SP_double = Tools.get_k_shortest_paths_MNH(self.graph, e=e, k=k, data_dict=True, multigraph=multi_graph, fibres=fibres, ccc=ccc, InS=InS, parralel=False)
                k_SP = {}
                for i in range(1, len(self.graph) + 1):
                    for j in range(1, len(self.graph) + 1):
                        if i == j:
                            pass
                        elif i < j:
                            pass
                        else:
                            k_SP[(i, j)] = k_SP_double[(i, j)]
                for z in k_SP:
                    for path in (k_SP[z]):
                        for s,d,f in path:
                            if (s,d,f) not in self.graph.edges and (d,s,f) not in self.graph.edges:
                                print("path not valid")
                            assert (s,d,f) in self.graph.edges or (d,s, f) in self.graph.edges
                # print("found paths!")
            else:
                # print("not multi graph")
                multi_graph = nx.MultiGraph()
                multi_graph.add_nodes_from(list(self.graph.nodes))
                # print(multi_graph.)
                for f in range(fibres):
                    multi_graph.add_edges_from(list(self.graph.edges))

                # print("calculating ksp")
                k_new = fibres**int(nx.diameter(multi_graph))*k
                # print("k new: {}".format(k_new))
                # print(nx.average_shortest_path_length(multi_graph))
                k_SP_double = Tools.get_k_shortest_paths_MNH(self.graph, e=e, k=k, data_dict=True, multigraph=multi_graph, fibres=fibres, ccc=ccc, InS=InS)
                # print("found paths!")
            # print(k_SP_double)
                k_SP = {}
                for i in range(1, len(self.graph)+1):
                    for j in range(1, len(self.graph)+1):
                        if i == j:
                            pass
                        elif i < j:
                            pass
                        else:
                            k_SP[(i,j)] = k_SP_double[(i,j)]
            # print(k_SP)
            # print("calculated ksp")
            k = min([len(k_SP[z]) for z in k_SP.keys()])
            k_index = np.argmin([len(k_SP[z]) for z in k_SP.keys()])

            W = self.channels  # number of wavelengths
            Z = len(k_SP.keys())  # number of node pairs
            E = len(list(self.graph.edges))  # number of edges
            K = k
            E_m = len(list(multi_graph.edges()))
            edges = list(self.graph.edges)  # list of edges
            edges_m = list(multi_graph.edges)
            print("E: {}".format(E))
            print("E_m: {}".format(E_m))
            print("edges: {}".format(edges))
            print("edges_m: {}".format(edges_m))

            # print("graph edges: {}".format(self.graph.edges))
            # print("k: {}".format(k))
            # print("number of edges (multi): {}".format(E_m))
            # print("number of edges (single): {}".format(E))
            k_SP_keys = list(k_SP.keys())
            # print("s-d: {}-{}".format(k_SP_keys[0][0], k_SP_keys[0][1]))
            # print("number of node pairs: {}".format(len(k_SP)))
            # print("node pairs: {}".format(k_SP.keys()))
            # print("number of paths available: {}".format(len(k_SP[k_SP_keys[k_index]])))
            print("paths available: {}".format(k_SP[k_SP_keys[k_index]]))

            try:


                # ILP object model
                ILP = mip.Model('ILP', solver_name=solver_name)
                ILP.verbose = 0
                ILP.threads = threads
                ILP.solver.set_dbl_param("NodeFileStart", node_file_start)

                # ILP.solver._model.setParam("NodeFileDir", "/scratch/datasets/gurobi/nodefiles")
                # gurobi.setParam("NodeFileStart", node_file_start)
                def set_str_param(param: str, value: str):
                    MIP.gurobi.ffi.cdef("""int GRBsetstrparam(GRBenv *env, const char *paramname, const char *value); """,
                                        override=True)

                    # print(MIP.gurobi.grblib)
                    GRBsetstrparam = MIP.gurobi.grblib.GRBsetstrparam
                    env = MIP.gurobi.GRBgetenv(ILP.solver._model)
                    # error = GRBsetdblparam(env, param.encode("utf-8"), float(value))
                    error = GRBsetstrparam(env, param.encode("utf-8"), value.encode("utf-8"))
                    if error != 0:
                        raise MIP.gurobi.ParameterNotAvailable(
                            "Error setting gurobi double param {}  to {}".format(param, value)
                        )

                set_str_param("NodeFileDir", node_file_dir)


                # Variables and Constants
                delta = [[[ILP.add_var(var_type="B") for w in range(W)] for k in range(len(k_SP[z]))] for z in k_SP.keys()]



                # delta_i = [[[1 if ((edges_m[_e][0],edges_m[_e][1], edges_m[_e][2]) in k_SP[sd][k] or (edges_m[_e][1],edges_m[_e][0], edges_m[_e][2]) in
                #                 k_SP[sd][k]) else 0 for _e in range(E_m) ] for k in range(len(k_SP[sd]))] for sd in k_SP.keys()]

                delta_i = [[[1 if (edges[_e][0], edges[_e][1], edges[_e][2]) in k_SP[sd][k] or (
                    edges[_e][1], edges[_e][0], edges[_e][2]) in k_SP[sd][k]
                             else 0 for _e in range(E)] for k in range(len(k_SP[sd]))] for sd in k_SP.keys()]
                print(delta_i[0][1][8])


                M = ILP.add_var(var_type="I")
                d_ob = ILP.add_var(var_type="I")

            except Exception as err:
                print(err)

            # Constraint 1
            constraints = []
            if blocking_rate != 0:
                try:
                    print("operating on blocking: {}".format(blocking_rate))
                    for i, (s,d) in enumerate(k_SP.keys()):
                        constraints.append(ILP.add_constr(mip.xsum(delta[i][k][w] for k in range(
                            len(k_SP[(s,d)])) for w in range(W)) >= M*T_c[s-1][d-1], "M1"))
                        constraints.append(ILP.add_constr(mip.xsum(delta[i][k][w] for k in range(
                            len(k_SP[(s, d)])) for w in range(W)) <= M * T_c[s - 1][d - 1] +0.9999, "M2"))


                except Exception as err:
                    print(err)

                print("set blocking constraint")
            else:
                print("using zero blocking")
                for i, (s,d) in enumerate(k_SP.keys()):
                    ILP.add_constr(mip.xsum(delta[i][k][w] for k in range(
                        len(k_SP[(s,d)])) for w in range(W)) <= M*T_c[s-1][d-1]+0.9999)
                for i, (s,d) in enumerate(k_SP.keys()):
                    ILP.add_constr(mip.xsum(delta[i][k][w] for k in range(
                        len(k_SP[(s,d)])) for w in range(W)) >= M*T_c[s-1][d-1])


            # Constraint 2

            for _e in range(E):
                for w in range(W):
                    ILP.add_constr(mip.xsum(delta[z][k][w] * delta_i[z][k][_e] for z, (s,d) in
                        enumerate(k_SP.keys()) for k in range(len(k_SP[(s,d)]))) <= 1)

            # Constraint 3
            try:
                ILP.add_constr(M >= 0)
                ILP.add_constr(d_ob >= 0)

            # Objective

                # print("setting objective")
                # print(M)
                # print(d_ob)
                ILP.objective = mip.maximize(mip.xsum(delta[z][k][w] for z, (s,d) in enumerate(k_SP.keys()) for k, path in enumerate(k_SP[(s,d)]) for w in range(W)))
                # print(M+d_ob)
                ILP.sense = "MAX"
            except Exception as err:
                print(err)

            # Optimise
            try:

                ILP.emphasis = emphasis
                ILP.max_solutions = max_solutions
                ILP.max_mip_gap = max_gap
                print("optimising 1...")
                status = ILP.optimize(max_seconds=max_time)
                print("optimisation 1 finished...")
                print("status: {}".format(status))
                for _e in range(E):
                    for w in range(W):
                        w_constraint = sum([delta[z][k][w].x * delta_i[z][k][_e] for z, (s, d) in
                                            enumerate(k_SP.keys()) for k in range(len(k_SP[(s, d)]))])
                        if w_constraint > 1:
                            print("edge: {}".format(_e))
                            print("wavelength: {}".format(w))
                            # print()
                        assert w_constraint <= 1
                # removing original constraints
                if blocking_rate != 0:
                    M = M.x
                    print("M: {}".format(M))
                    ILP = mip.Model('ILP', solver_name=solver_name)
                    ILP.verbose = 0
                    ILP.threads = threads
                    ILP.solver.set_dbl_param("NodeFileStart", node_file_start)
                    delta = [[[ILP.add_var(var_type="B") for w in range(W)] for k in range(len(k_SP[z]))] for z in
                             k_SP.keys()]
                    # delta_i = [[[1 if ((edges_m[_e][0], edges_m[_e][1], edges_m[_e][2]) in k_SP[sd][k] or (
                    #             edges_m[_e][1], edges_m[_e][0], edges_m[_e][2]) in
                    #                                k_SP[sd][k]) else 0 for _e in range(E_m)] for k in range(len(k_SP[sd]))] for sd
                    #                        in k_SP.keys()]
                    delta_i = [[[1 if (edges[_e][0], edges[_e][1], edges[_e][2]) in k_SP[sd][k] or (
                            edges[_e][1], edges[_e][0], edges[_e][2]) in k_SP[sd][k]
                          else 0 for _e in range(E)] for k in range(len(k_SP[sd]))] for sd in k_SP.keys()]





                    edge_wave_dict = {edge: [0 for w in range(W)]for edge in self.graph.edges}
                    edge_wave_dict_reverese  = {(d,s,f): [0 for w in range(W)] for (s,d,f) in self.graph.edges}
                    edge_wave_dict = {**edge_wave_dict, **edge_wave_dict_reverese}
                    # print(ILP.num_rows)


                    # print(ILP.num_rows)

                    # M=5096

                    t_c_np = np.asarray(T_c)
                    # print(t_c_np*M)
                    # number_of_allocated_connections = sum(
                    #     [delta[z][k][w].x for z, (s, d) in enumerate(k_SP.keys()) for k, path in enumerate(k_SP[(s, d)])
                    #      for w in range(W)])
                    # print("allocated connections: {}".format(number_of_allocated_connections))
                    # M = ILP.add_var(var_type="I")
                    D = ILP.add_var(var_type="I")
                    C_z = [ILP.add_var(var_type="I")for z, (s,d) in enumerate(k_SP.keys())]
                    E_con = ILP.add_var(var_type="I")

                    for z,(s,d) in enumerate(k_SP.keys()):
                        ILP.add_constr(C_z[z] >= (M+D)*T_c[s-1][d-1])
                        ILP.add_constr(C_z[z] <= (M + D) * T_c[s - 1][d - 1] +0.9999)
                    ILP.add_constr(E_con <= blocking_rate*mip.xsum(C_z[z] for z, (s,d) in enumerate(k_SP.keys())))
                    ILP.add_constr(E_con >= blocking_rate * mip.xsum(C_z[z] for z, (s, d) in enumerate(k_SP.keys())) -0.9999)

                    for z, (s, d) in enumerate(k_SP.keys()):
                        ILP.add_constr(mip.xsum(delta[z][k][w] for k in range(
                            len(k_SP[(s, d)])) for w in range(W)) >= M * T_c[s - 1][d - 1])
                        ILP.add_constr(mip.xsum(delta[z][k][w] for k in range(
                            len(k_SP[(s, d)])) for w in range(W)) <= C_z[z])
                    ILP.add_constr(
                        mip.xsum(C_z[z] for z, (s,d) in enumerate(k_SP.keys())) - mip.xsum(delta[z][k][w] for z, (s,d) in enumerate(k_SP.keys()) for k, path in enumerate(k_SP[(s,d)]) for w in range(W))
                                 <= E_con)
                    for _e in range(E):
                        for w in range(W):
                            ILP.add_constr(mip.xsum(delta[z][k][w] * delta_i[z][k][_e] for z, (s, d) in
                                                    enumerate(k_SP.keys()) for k in range(len(k_SP[(s, d)]))) <= 1)

                    # ILP.add_constr(
                    #     mip.xsum((M + D) * T_c[s - 1][d - 1] for z, (s, d) in enumerate(k_SP.keys())) - mip.xsum(
                    #         delta[z][k][w] for z, (s, d) in enumerate(k_SP.keys()) for k, path in
                    #         enumerate(k_SP[(s, d)]) for w in range(W))
                    #     >= blocking_rate * mip.xsum(
                    #         (M + D) * T_c[s - 1][d - 1] for z, (s, d) in enumerate(k_SP.keys()))*0.9
                    # )

                    ILP.objective = mip.maximize(mip.xsum(delta[z][k][w] for z, (s,d) in enumerate(k_SP.keys()) for k, path in enumerate(k_SP[(s,d)]) for w in range(W)))+D

                    print("optimising 2...")
                    ILP.emphasis = emphasis
                    ILP.max_solutions = max_solutions
                    ILP.max_mip_gap = max_gap
                    status = ILP.optimize(max_seconds=max_time)
                    print("optimisation 2 finished...")
                    print("status: {}".format(status))


                    print("objective: {}".format(ILP.objective_values))
                    for _e in range(E):
                        for w in range(W):
                            w_constraint = sum([delta[z][k][w].x * delta_i[z][k][_e] for z, (s, d) in
                                                    enumerate(k_SP.keys()) for k in range(len(k_SP[(s, d)]))])
                            if w_constraint > 1:
                                print("edge: {}".format(_e))
                                print("wavelength: {}".format(w))
                                # print()
                            assert  w_constraint<=1
                    rwa_assignment = self.convert_delta_to_rwa_assignment_mcf(delta, k_SP, W)
                    traffic_allocated = np.zeros((14,14))
                    for wave in rwa_assignment:
                        for path in rwa_assignment[wave]:
                            source = path[0][0]-1
                            dest = path[-1][1]-1
                            traffic_allocated[source,dest] += 1
                            traffic_allocated[dest, source] += 1
                            for (s,d,f) in path:
                                edge_wave_dict[(s,d,f)][wave] =1
                                edge_wave_dict[(d, s, f)][wave] = 1
                    connections_requested = t_c_np * (M+D.x)
                    connections_blocked = connections_requested-traffic_allocated
                    blocked_lower_bound = np.floor(blocking_rate*t_c_np * (M+D.x))
                    # d_var_matrix = np.zeros((14,14))
                    # for z, (s,d) in enumerate(k_SP.keys()):
                    #     d_var_matrix[s-1, d-1] = T_c[s-1][d-1]*d_var[z].x
                    #     d_var_matrix[d - 1, s - 1] = T_c[d - 1][s - 1] * d_var[z].x
                    connections_assigned = sum(
                        [1 for wavelength in rwa_assignment.keys() for path in rwa_assignment[wavelength]])
                    # M_print = M
                    # d_print = d_ob.x
                    #
                    print("d: {}".format(D.x))
                    print("M: {}".format(M))
                    print("traffic allocated: {}".format(traffic_allocated) )
                    print("connections assigned: {}".format(traffic_allocated.sum()))
                    print("connections requested: {}".format(connections_requested))
                    print("connections requested: {}".format(connections_requested.sum()))
                    print("connections blocked: {}".format(connections_blocked))
                    print("connections blocked: {}".format(connections_blocked.sum()))
                    print("blocked lower bound: {}".format(blocked_lower_bound))
                    print("blocked lower bound: {}".format(E_con.x))
                    data = {"rwa": rwa_assignment,
                            "objective": ILP.objective_values[0],
                            "status": status,
                            "gap": ILP.gap,
                            "paths": k_SP,
                            "connections assigned": connections_assigned,
                            "load": (M+D.x)*t_c_np,
                            "M":M,
                            "D":D.x
                            }
                    rwa_check =Tools.check_rwa_validity_multi(self.graph, rwa_assignment)
                    print("rwa valid: {}".format(rwa_check))
                    print("rwa[0]: {}".format(rwa_assignment[0]))
                    assert rwa_check == True
                    return data
                else:
                    rwa_assignment = self.convert_delta_to_rwa_assignment_mcf(delta, k_SP, W)
                    connections_assigned = sum(
                        [1 for wavelength in rwa_assignment.keys() for path in rwa_assignment[wavelength]])
                # print("dvar: {}".format(d_var_matrix))
                # print("{} <= {}".format(connections_blocked.sum(), blocked_lower_bound.sum()))
                # print("d: {}".format(d_ob.x))
                # print("connections assigned: {}".format(connections_assigned))
                # number_of_connections_requested = sum([(M_print+d_ob.x) * T_c[s-1][d-1] for z, (s,d) in enumerate(k_SP.keys())])
                # print("connections requested: {}".format(number_of_connections_requested))
                # print(sum([(M_print+d_ob.x) * T_c[s-1][d-1]+0.9999 for z, (s,d) in enumerate(k_SP.keys())])*blocking_rate)
                # delta_int = [[[delta[z][k][w] ]]]
                # for z, (s,d) in enumerate(k_SP.keys()):
                #     print("hello1")
                #     for k, path in enumerate(k_SP[(s,d)]):
                #         print("hello2")
                #         for w in range(W):
                #             print("hello3")
                #             print(delta_int[z][k][w])
                    # sum([delta_int[z][k][w] for k, path in tqdm(enumerate(k_SP[z])) for w in range(W)])
                # connections_blocked = [sum([delta_int[z][k][w]  for w in range(W) for k, path in enumerate(k_SP[(s,d)])]) for z, (s,d) in enumerate(k_SP.keys())]
                # print(len(connections_blocked))
                # print(sum([delta[z][k][w].x for z, (s,d) in enumerate(k_SP.keys()) for k, path in enumerate(k_SP[(s,d)]) for w in range(W)]))
                # print(sum([(M_print+d_ob) * T_c[s-1][d-1] + 0.9999 for z, (s,d) in enumerate(k_SP.keys())]))
                # print(sum([M_print * T_c[s - 1][d - 1] for z, (s, d) in enumerate(k_SP.keys())]))
                # number_of_blocked_connections = sum([(M_print+d_print) * T_c[s-1][d-1] - sum([delta[z][k][w].x  for w in range(W) for k, path in enumerate(k_SP[(s,d)])]) for z, (s,d) in enumerate(k_SP.keys())])
                # number_of_allocated_connections = sum([delta[z][k][w].x for z, (s,d) in enumerate(k_SP.keys()) for k, path in enumerate(k_SP[(s,d)]) for w in range(W)])
                # - mip.xsum(delta[z][k][w] for k, path in enumerate(k_SP[z]) for w in range(W)) for z, (s,d) in enumerate(k_SP.keys())
                
                
                # print("blocked connections: {}".format(number_of_blocked_connections))
                # print("allocated connections: {}".format(number_of_allocated_connections))
                # print(edge_wave_dict)
                # print(rwa_assignment)

                    data = {"rwa": rwa_assignment,
                            "objective": ILP.objective_values[0],
                            "status": status,
                            "gap": ILP.gap,
                            "paths":k_SP,
                            "connections assigned": connections_assigned,
                            "load":0}
            except Exception as err:
                traceback.print_exc()

            return data
    
    def maximise_throughput_p(self, T_c=None, e=1, k=5,
                              solver_name="GRB", max_time=1000, _id=0, node_file_start=0.1, threads=10,
                                   emphasis=2, max_gap=1e-4, max_solutions=100, blocking_rate=0,
                                   node_file_dir="/scratch/datasets/gurobi/nodefiles", 
                                   edge_bound=False):
        import mip.model as mip
        import mip as MIP
        k_SP_double = Tools.get_k_shortest_paths_MNH(self.graph, k=k, data_dict=True)
        k_SP = {}
        for i in range(1, len(self.graph) + 1):
            for j in range(1, len(self.graph) + 1):
                if i == j:
                    pass
                elif i < j:
                    pass
                else:
                    k_SP[(i, j)] = k_SP_double[(i, j)]
        for z in k_SP:
            for path in (k_SP[z]):
                for s, d in Tools.nodes_to_edges(path):
                    if (s, d) not in self.graph.edges and (d, s) not in self.graph.edges:
                        print("path not valid")
                    assert (s, d) in self.graph.edges or (d, s) in self.graph.edges
        
        K = k

        # ILP object model
        ILP = mip.Model('ILP', solver_name=solver_name)
        ILP.verbose = 0
        ILP.threads = threads
        ILP.solver.set_dbl_param("NodeFileStart", node_file_start)

        def set_str_param(param: str, value: str):
            MIP.gurobi.ffi.cdef("""int GRBsetstrparam(GRBenv *env, const char *paramname, const char *value); """,
                                override=True)

            # print(MIP.gurobi.grblib)
            GRBsetstrparam = MIP.gurobi.grblib.GRBsetstrparam
            env = MIP.gurobi.GRBgetenv(ILP.solver._model)
            # error = GRBsetdblparam(env, param.encode("utf-8"), float(value))
            error = GRBsetstrparam(env, param.encode("utf-8"), value.encode("utf-8"))
            if error != 0:
                raise MIP.gurobi.ParameterNotAvailable(
                    "Error setting gurobi double param {}  to {}".format(param, value)
                )

        set_str_param("NodeFileDir", node_file_dir)

        # variables
        p_sdk = [[[ILP.add_var(var_type="C") for k in range (K)] for d in range(len(self.graph))] for s in range(len(self.graph))] # probability of path k taken beween s and d
        theta_star = ILP.add_var(var_type="C") # max throughput variable
        # constants
        W = self.channels  # number of wavelengths
        delta_n = [self.graph.degree[n+1] for n in range(len(self.graph))] # degree of node n
        I_nsdk = np.zeros((len(self.graph), len(self.graph), len(self.graph), K))
        for n in range(len(self.graph)):
            node = n+1
            for s_d_ind,(s,d) in enumerate(k_SP_double):
                for ind_p, path in enumerate(k_SP_double[(s,d)]):
                    if node in path:
                        I_nsdk[n, s-1, d-1, ind_p] = 1
        if edge_bound:
            print("initialising edge bound")
            I_esdk = np.zeros((len(self.graph),len(self.graph), len(self.graph), len(self.graph), K))
            for e1, e2 in self.graph.edges:
                for s_d_ind, (s,d) in enumerate(k_SP_double):
                    for ind_p, path in enumerate(k_SP_double[(s,d)]):
                        path_edges = Tools.nodes_to_edges(path)
                        if (e1, e2) in path_edges or (e2, e1) in path_edges:
                            I_esdk[e1-1, e2-1, s-1, d-1, ind_p]=1
                        # I_nsdk[n, d-1, s-1, ind_p] = 1
        # I_nsdk = I_nsdk.tolist()
        # I_nsdk = [[[[1 if node in path else 0 for path in k_SP_double[(s+1,d+1)] ] for d in range(len(self.graph)) if d!=s] for s in range(len(self.graph)) ] for node in self.graph.nodes] # Indicator function - whether n is on path k between s and d
        t_sd = [[T_c[s,d] for d in range(len(self.graph))] for s in range(len(self.graph))] # traffic entry between s and d
        
        # constraint 1 - p_sdk values have to be between 0 and 1
        for s in range(len(self.graph)):
            for d in range(len(self.graph)):
                for k in range(K):
                    if d!=s:
                        k_len = len(k_SP_double[(s+1,d+1)])
                        if k_len <= k:
                            # print("s, d, k: {}, {}, {}".format(s,d,k))
                            ILP.add_constr(p_sdk[s][d][k] == 0)    
                        # else:
                            ILP.add_constr(p_sdk[s][d][k] >= 0)
                            ILP.add_constr(p_sdk[s][d][k] <= 1)

        # constraint 2 - sum_k for all s and d has to sum to 1
        for s in range(len(self.graph)):
            for d in range(len(self.graph)):
                # if d > s:
                if d != s:
                    ILP.add_constr(mip.xsum(p_sdk[s][d][k] for k in range(K)) == 1)

        # constraint 3 - theta_star is bounded by the total resources over the transit and nodal traffic depending on the p_sdk variable
        # for n in range(len(self.graph)):
        #     print("delta_n: {}".format(delta_n[n]))
        #     for s in range(len(self.graph)):
                

        #     #     if s != n:
        #     #         print("t_sd[n][d]: {}".format(t_sd[n][d]))


        #         for d in range(len(self.graph)):
            
        #             for k in range(K):
        #                 if d>s and n != s and n!=d:
        #                     print("n, s, d, k - {}, {}, {}, {}".format(n, s, d, k))
        
        for n in range(len(self.graph)):
            # a = mip.xsum(t_sd[s][d]*I_nsdk[n,s,d,k]*p_sdk[s][d][k] for k in range(K) for d in range(len(self.graph)) for s in range(len(self.graph)) if d>s and n!=s and n!=d)
            nodal_traffic = sum([t_sd[n][d] for d in range(len(self.graph)) if n != d])
            nodal_resources = delta_n[n]*W
            const = nodal_traffic/nodal_resources
            a = mip.xsum((2*t_sd[s][d]*I_nsdk[n,s,d,k]*p_sdk[s][d][k])/nodal_resources for k in range(K) for d in range(len(self.graph)) for s in range(len(self.graph)) if d>s and n!=s and n!=d)
            a.add_const(const)
    
            ILP.add_constr( a <= theta_star)
            # ILP.add_constr((mip.xsum((delta_n[n]*W)/((t_sd[s][d]*I_nsdk[n][s][d][k]*p_sdk[s][d][k]) for k in range(K) for d in range(len(self.graph)) for s in range(len(self.graph)) if d>s and n!=s and n!=d  + sum([t_sd[n][d] for d in range(len(self.graph)) if d!=n]))) 
            #                                ) >= theta_star
            # )
        if edge_bound:
            for edge in self.graph.edges:
                e1, e2 = edge[0]-1, edge[1]-1
                ILP.add_constr(mip.xsum(t_sd[s][d]*I_esdk[e1, e2, s, d, k]*p_sdk[s][d][k]/W for k in range(K) for d in range(len(self.graph)) for s in range(len(self.graph)) if d>s)<= theta_star)
        ILP.add_constr(theta_star>=0)
        # objective - maximise theta_star for all nodes
        ILP.objective = mip.minimize(theta_star)
        # ILP.sense = "MAX"
        # Optimise
        ILP.emphasis = 2
        ILP.max_solutions = max_solutions
        ILP.max_mip_gap = max_gap
        status = ILP.optimize(max_seconds=max_time)

        # return LP data
        
        p_sdk=[[[p_sdk[s][d][k].x for k in range(k)] for d in range(len(self.graph))] for s in range(len(self.graph))]
        
        p_sdk_dict = {(s+1,d+1): [p_sdk[s][d][k] for k in range(k)] for d in range(len(self.graph)) for s in range(len(self.graph)) if d>s}
        # print(p_sdk_dict)
        # print(I_nsdk)
        transit_traffic = lambda n: 2*np.sum([sum([ sum([ t_sd[s][d] * I_nsdk[n,s,d,k]*p_sdk[s][d][k] for k in range(k) if n != s and n != d
                                                            and d>s]) for d in range(len(self.graph))]) for s in range(len(self.graph))])
        nodal_traffic = lambda n: np.sum([t_sd[n][d] for d in range(len(self.graph)) if d != n])
        theta_upper_bound = [(self.graph.degree[node] * W)/(transit_traffic(node-1) + nodal_traffic(node-1)) for node in self.graph.nodes]
        theta_upper_bound = np.min(theta_upper_bound)

        if edge_bound:
            edge_traffic = lambda e1, e2: np.sum([sum([ sum([ t_sd[s][d] * I_esdk[e1, e2, s, d, k]*p_sdk[s][d][k] for k in range(k) if d>s]) for d in range(len(self.graph))]) for s in range(len(self.graph))])
            theta_upper_bound = [(W)/(edge_traffic(e1-1, e2-1)) for (e1, e2) in self.graph.edges]
            theta_upper_bound = np.min(theta_upper_bound)
        # print("theta_upper_bou    /nd: {}".format(theta_upper_bound))
        data = {
                "status": status,
                "gap": ILP.gap,
                "p_sdk": p_sdk,
                # "p_sdk": [[[p_sdk[s][d][k].x for k in range(k)if d>s] for d in range(len(self.graph))] for s in range(len(self.graph))],
                "theta_star":theta_upper_bound}
        return data

    def maximise_connection_demand_mcf(self, T_c=None, e=1, k=5,
                                   solver_name="GRB", max_time=1000, _id=0, node_file_start=0.1, threads=10,
                                   emphasis=2, max_gap=1e-4, max_solutions=100,
                                   node_file_dir="/scratch/datasets/gurobi/nodefiles", blocking_rate=0, cores=6, 
                                   xt_matrix=None, xt_thresh=None):
        import mip.model as mip
        import mip as MIP
        multi_graph = nx.MultiGraph()
        multi_graph.add_nodes_from(list(self.graph.nodes))
        # print(multi_graph.)
        for c in range(cores):
            multi_graph.add_edges_from(list(self.graph.edges))

        print("calculating ksp")
        k_SP_double = Tools.get_k_shortest_paths_MNH(multi_graph, e=e, k=k, data_dict=True, multigraph=True)
        k_SP = {}
        for i in range(1, len(self.graph)+1):
            for j in range(1, len(self.graph)+1):
                if i == j:
                    pass
                elif i < j:
                    pass
                else:
                    k_SP[(i,j)] = k_SP_double[(i,j)]
        print("calculated ksp")
        W = self.channels  # number of wavelengths
        Z = len(k_SP.keys())  # number of node pairs
        E = len(list(self.graph.edges()))  # number of edges
        K = k
        E_m = len(list(self.graph.edges()))
        edges = list(self.graph.edges)  # list of edges
        edges_m = list(multi_graph.edges)

        # ILP object model
        ILP = mip.Model('ILP', solver_name=solver_name)
        ILP.verbose = 1
        ILP.threads = threads
        ILP.solver.set_dbl_param("NodeFileStart", node_file_start)

        # ILP.solver._model.setParam("NodeFileDir", "/scratch/datasets/gurobi/nodefiles")
        # gurobi.setParam("NodeFileStart", node_file_start)
        def set_str_param(param: str, value: str):
            MIP.gurobi.ffi.cdef("""int GRBsetstrparam(GRBenv *env, const char *paramname, const char *value); """,
                                override=True)

            # print(MIP.gurobi.grblib)
            GRBsetstrparam = MIP.gurobi.grblib.GRBsetstrparam
            env = MIP.gurobi.GRBgetenv(ILP.solver._model)
            # error = GRBsetdblparam(env, param.encode("utf-8"), float(value))
            error = GRBsetstrparam(env, param.encode("utf-8"), value.encode("utf-8"))
            if error != 0:
                raise MIP.gurobi.ParameterNotAvailable(
                    "Error setting gurobi double param {}  to {}".format(param, value)
                )

        set_str_param("NodeFileDir", node_file_dir)
        


        delta = [[[ILP.add_var(var_type="B") for w in range(W)] for k in range(len(k_SP[z]))] for z in tqdm(k_SP.keys(), desc="adding delta", total=Z)]

        # for sd in k_SP.keys():
        #     for k in range(len(k_SP[sd])):
        #         for c in range(cores):
        #             for _e in range(E):
        #                 print((edges[_e][0],edges[_e][1], c))
        #                 print(k_SP.keys())
        #                 print(sd)
        #                 print(k)
        #                 print(k_SP[sd][k])


        delta_i = [[[[1 if ((edges[_e][0],edges[_e][1], c) in k_SP[sd][k] or (edges[_e][1],edges[_e][0], c) in
                           k_SP[sd][k]) else 0
                     for c in range(cores)] for _e in range(E) ] for k in range(len(k_SP[sd]))] for sd in tqdm(k_SP.keys(), desc="adding delta_i",total=Z)]


        delta_mult = [[[[[ILP.add_var(var_type="B") for w in range(W)] for k in range(len(k_SP[z_1]))]
                        for k_t in range(len(k_SP[z_2]))] for z_1 in k_SP.keys()] for z_2 in tqdm(k_SP.keys(), desc="adding delta_mult", total=Z)]
        for i_2, z_2 in tqdm(enumerate(k_SP.keys()), desc="adding nonlinear constraints", total = Z):
            for i_1, z_1 in enumerate(k_SP.keys()):
                for k_t in range(len(k_SP[z_2])):
                    for k in range(len(k_SP[z_1])):
                        for w in range(W):
                            ILP += delta_mult[i_2][i_1][k_t][k][w] <= delta[i_2][k_t][w]
                            ILP += delta_mult[i_2][i_1][k_t][k][w] <= delta[i_1][k][w]
                            ILP += delta_mult[i_2][i_1][k_t][k][w] >= delta[i_1][k][w] + delta[i_2][k_t][w] -1


        M = ILP.add_var(var_type="I")

        # Constraint 1

        for i, (s,d) in enumerate(k_SP.keys()):
            ILP.add_constr(mip.xsum(delta[i][k][w] for k in range(
                len(k_SP[(s,d)])) for w in range(W)) <= M*T_c[s-1][d-1]+0.9999)
        for i, (s,d) in enumerate(k_SP.keys()):
            ILP.add_constr(mip.xsum(delta[i][k][w] for k in range(
                len(k_SP[(s,d)])) for w in range(W)) >= M*T_c[s-1][d-1])

        # print("constraint 1")
        # Constraint 2
        for w in tqdm(range(W), desc="adding XT constraint"):
            for ind, z in enumerate(k_SP.keys()):
                for k in range(len(k_SP[z])):
                    ILP+=mip.xsum(delta_mult[i][ind][k_t][k][w] * delta_i[ind][k][_e][c_1] * delta_i[i][k_t][_e][c_2] * xt_matrix[c_1][c_2]
                                            for i, (s,d) in enumerate(k_SP.keys()) for k_t in range(len(k_SP[(s,d)])) for c_1 in range(cores) for c_2 in range(cores) for _e in range(E)
                                             if ((s,d), k_t) != (z, k) and c_1!=c_2) <= xt_thresh
        # print("constraint 2")
                    # for i, (s, d) in enumerate(k_SP.keys()):
                    #     for _e in range(E):
                    #         for c_2 in range(cores):
                    #             for c_1 in range(cores):
                    #                 for k_t in range(len(k_SP[(s, d)])):
                    #
                    #
                    #                     print("delta k: {}".format(delta[i][k][w]))
                    #                     print("delta_i k: {}".format(delta_i[i][k][_e][c_1]))
                    #                     print("delta k_t: {}".format(delta[i][k_t][w]))
                    #                     print("delta_i k_t: {}".format(delta_i[i][k_t][_e][c_2]))
                    #                     print("xt matrix: {}".format(xt_matrix[c_1][c_2]))
                    # ILP.add_constr(mip.xsum(delta[i][k][w] * delta_i[i][k][_e][c_1] *delta[i][k_t][w] * delta_i[i][k_t][_e][c_2] * xt_matrix[c_1][c_2]
                    #                         for k_t in range(len(k_SP[(s,d)])) for c_1 in range(cores) for c_2 in range(cores) for _e in range(E)
                    #                for i, (s,d) in enumerate(k_SP.keys())  if k_t != k) < xt_thresh)

        # Constraint 3
        for c in range(cores):
            for _e in range(E):
                for w in range(W):
                    ILP.add_constr(mip.xsum(delta[i][k][w] * delta_i[i][k][_e][c] for i, (s,d) in
                        enumerate(k_SP.keys()) for k in range(len(k_SP[(s,d)]))) <= 1)

        # Constraint 4
        ILP.add_constr(M >= 0)

        # Objective
        ILP.objective = M
        ILP.sense = "MAX"

        # Optimise
        ILP.emphasis = emphasis
        ILP.max_solutions = max_solutions
        ILP.max_mip_gap = max_gap
        status = ILP.optimize(max_seconds=max_time)
        print("solving")
        rwa_assignment = self.convert_delta_to_rwa_assignment_mcf(delta, k_SP, W)

        data = {"rwa": rwa_assignment,
                "objective": ILP.objective_values[0],
                "status": status,
                "gap": ILP.gap}

        return data
        



    def maximise_connection_demand(self, T_c=None, e=1, k=5,
                                   solver_name="GRB", max_time=1000, _id=0, node_file_start=0.1, threads=10,
                                   emphasis=2, max_gap=1e-4, max_solutions=100, blocking_rate=0, weighted='weight',
                                   node_file_dir="/scratch/datasets/gurobi/nodefiles", channels=100, fibre_num=1):
        """

        :param e:
        :param k:
        :param solver_name:
        :param max_time:
        :param _id:
        :param node_file_start:
        :param threads:
        :return:
        """
        try:
            import mip.model as mip
            import mip as MIP
            # Find k shortest paths for the graph given e
            k_SP_double = Tools.get_k_shortest_paths_MNH(self.graph, e=e, k=k, data_dict=True, weighted=weighted)
            k_SP = {}
            for i in range(1, len(self.graph) + 1):
                for j in range(1, len(self.graph) + 1):
                    if i == j:
                        pass
                    elif i < j:
                        pass
                    else:
                        k_SP[(i, j)] = k_SP_double[(i, j)]
            for z in k_SP:
                for path in (k_SP[z]):
                    for s, d in Tools.nodes_to_edges(path):
                        if (s, d) not in self.graph.edges and (d, s) not in self.graph.edges:
                            print("path not valid")
                        assert (s, d) in self.graph.edges or (d, s) in self.graph.edges
            

            W = channels*fibre_num  # number of wavelengths
            K = len(k_SP.keys())  # number of node pairs
            E = len(list(self.graph.edges()))  # number of edges
            edges = list(self.graph.edges)  # list of edges

            # ILP object model
            ILP = mip.Model('ILP', solver_name=solver_name)
            ILP.verbose = 0
            ILP.threads = threads
            ILP.solver.set_dbl_param("NodeFileStart", node_file_start)

            # ILP.solver._model.setParam("NodeFileDir", "/scratch/datasets/gurobi/nodefiles")
            # gurobi.setParam("NodeFileStart", node_file_start)
            def set_str_param(param: str, value: str):
                MIP.gurobi.ffi.cdef("""int GRBsetstrparam(GRBenv *env, const char *paramname, const char *value); """,
                                    override=True)

                # print(MIP.gurobi.grblib)
                GRBsetstrparam = MIP.gurobi.grblib.GRBsetstrparam
                env = MIP.gurobi.GRBgetenv(ILP.solver._model)
                # error = GRBsetdblparam(env, param.encode("utf-8"), float(value))
                error = GRBsetstrparam(env, param.encode("utf-8"), value.encode("utf-8"))
                if error != 0:
                    raise MIP.gurobi.ParameterNotAvailable(
                        "Error setting gurobi double param {}  to {}".format(param, value)
                    )
            if node_file_dir != None:
                set_str_param("NodeFileDir", node_file_dir)
            

            # Variables
            delta = [[[ILP.add_var(var_type="B") for w in range(W)] for k in range(len(k_SP[z]))] for z in k_SP.keys()]

            delta_i = [[[1 if ((edges[_e][0], edges[_e][1]) in Tools.nodes_to_edges(k_SP[sd][k]) or (
                        edges[_e][1], edges[_e][0]) in Tools.nodes_to_edges(k_SP[sd][k]))
                        else 0 for _e in range(E)] for k in range(len(k_SP[sd]))] for sd in k_SP.keys()]

            M = ILP.add_var(var_type="I")




            # Constraint 1
            for _e in range(E):
                for w in range(W):
                    ILP.add_constr(mip.xsum(delta[z][k][w] * delta_i[z][k][_e] for z, (s,d) in enumerate(
                        k_SP.keys()) for k, path in enumerate(k_SP[(s,d)])) <= 1)

            # Constraint 2 - Replace ceiling function with +0.9999
            if blocking_rate != 0:
                t_c_np = np.asarray(T_c)
                edge_wave_dict = {edge: [0 for w in range(W)] for edge in self.graph.edges}
                edge_wave_dict_reverese = {(d, s): [0 for w in range(W)] for (s, d) in self.graph.edges}
                edge_wave_dict = {**edge_wave_dict, **edge_wave_dict_reverese}
                
                for i, (s, d) in enumerate(k_SP.keys()):
                    
                    ILP.add_constr(mip.xsum(delta[i][k][w] for k in range(
                        len(k_SP[(s, d)])) for w in range(W)) <= M * T_c[s - 1][d - 1] , "M1")
                    
                ILP.add_constr(
                    mip.xsum(M * T_c[s - 1][d - 1] for z, (s, d) in enumerate(k_SP.keys())) - mip.xsum(
                        delta[z][k][w] for z, (s, d) in enumerate(k_SP.keys()) for k, path in enumerate(k_SP[(s, d)])
                        for w in range(W)) <= blocking_rate * mip.xsum(M * T_c[s - 1][d - 1] for z, (s, d) in enumerate(k_SP.keys())))
                    
                
            else:
                for z, (s, d) in enumerate(k_SP.keys()):
                    ILP.add_constr(
                        mip.xsum(delta[z][k][w] for k, path in enumerate(k_SP[(s, d)]) for w in range(W)) <= M * T_c[s - 1][
                            d - 1] + 0.9999)
                for z, (s, d) in enumerate(k_SP.keys()):
                    ILP.add_constr(
                        mip.xsum(delta[z][k][w] for k, path in enumerate(k_SP[(s, d)]) for w in range(W)) >= M * T_c[s - 1][
                            d - 1])


            # Constraint 3
            ILP.add_constr(M >= 0)

            # Objective
            ILP.objective = mip.maximize(mip.xsum(delta[z][k][w] for z, (s,d) in enumerate(k_SP.keys()) for k, path in enumerate(k_SP[(s,d)]) for w in range(W)))
            ILP.sense = "MAX"

            # Optimise
            ILP.emphasis = emphasis
            ILP.max_solutions = max_solutions
            ILP.max_mip_gap = max_gap
            
            status = ILP.optimize(max_seconds=max_time)
            
            print("objective: {}".format(ILP.objective_values))
            rwa_assignment = self.convert_delta_to_rwa_assignment(delta, k_SP, W, dict_data=True)
            if blocking_rate != 0:
                traffic_allocated = np.zeros((len(self.graph), len(self.graph)))
                for wave in rwa_assignment:
                    for path in rwa_assignment[wave]:
                        source = path[0] - 1
                        dest = path[-1] - 1
                        traffic_allocated[source, dest] += 1
                        traffic_allocated[dest, source] += 1
                        for (s,d) in Tools.nodes_to_edges(path):
                            edge_wave_dict[(s, d)][wave] = 1
                            edge_wave_dict[(d, s)][wave] = 1
                connections_requested = t_c_np * M.x
                connections_blocked = connections_requested - traffic_allocated
                blocked_lower_bound = blocking_rate * t_c_np * M.x
            
            connections_assigned = sum(
                [1 for wavelength in rwa_assignment.keys() for path in rwa_assignment[wavelength]])
        
            rwa_assignment = self.convert_delta_to_rwa_assignment(delta, k_SP, W, dict_data=True)

            connections_assigned = sum([1 for wavelength in rwa_assignment.keys() for path in rwa_assignment[wavelength]])
            if blocking_rate != 0:
                data = {"rwa": rwa_assignment,
                        "objective": ILP.objective_values[0],
                        "status": status,
                        "gap": ILP.gap,
                        "connections assigned": connections_assigned,
                        "blocked lower bound":blocked_lower_bound.sum(),
                        "connections blocked":connections_blocked.sum(),
                        "connections requested":connections_requested.sum(),
                        "M":M.x}
            else:
                data = {"rwa": rwa_assignment,
                    "objective": ILP.objective_values[0],
                    "status": status,
                    "gap": ILP.gap,
                    "connections assigned": connections_assigned,
                    "M":M.x}
            return data
        except Exception as err:
            print(err)
            traceback.print_exc()

    def maximise_connection_demand_with_snr_limit(self, T_c=None, e=1, k=5,
                                                  solver_name="GRB", max_time=1000, _id=0, node_file_start=0.1,
                                                  threads=10,
                                                  emphasis=2, max_gap=1e-4, max_solutions=100, blocking_rate=0,
                                                  weighted='weight',
                                                  min_snr=None,
                                                  snr_thr=11.0,
                                                  node_file_dir="/scratch/datasets/gurobi/nodefiles"):
        """

        :param e:
        :param k:
        :param solver_name:
        :param max_time:
        :param _id:
        :param node_file_start:
        :param threads:
        :return:
        """
        
        import mip.model as mip
        import mip as MIP
        # Find k shortest paths for the graph given e
        k_SP_double = Tools.get_k_shortest_paths_MNH(self.graph, e=e, k=k, data_dict=True, weighted='weight')
        # reserved_ksp = Tools.get_k_shortest_paths_MNH(self.graph, e=e, k=k, data_dict=True, weighted='weight')
        # matrix_one = np.ones((len(self.graph.nodes), len(self.graph.nodes)))
        # np.fill_diagonal(matrix_one, 0)
        # old_T_c = (matrix_one / (len(self.graph.nodes) * (len(self.graph.nodes) - 1))).tolist()
        # for z_demands in k_SP_double:
        #     all_k_paths = k_SP_double[z_demands].copy()
        #     for index_sub_path, sub_paths in enumerate(all_k_paths):
        #         path_length = nx.path_weight(self.graph, sub_paths, weight='weight')
        #         if min_snr == None:
        #             min_snr = 30
        #         path_snr = min_snr - 10 * np.log10(path_length)
        #         if path_snr <= 11:
        #             # del k_SP_double[z_demands][index_sub_path]
        #             del k_SP_double[z_demands][k_SP_double[z_demands].index(sub_paths)]
        # if any(k_SP_double):
        #     for i in k_SP_double:
        #         if not k_SP_double[i]:
        #             T_c[i[0]-1][i[1]-1] = 0

        # k_SP_double = reserved_ksp

        k_SP = {}
        for i in range(1, len(self.graph) + 1):
            for j in range(1, len(self.graph) + 1):
                if i == j:
                    pass
                elif i < j:
                    pass
                else:
                    k_SP[(i, j)] = k_SP_double[(i, j)]
        for z in k_SP:
            for path in (k_SP[z]):
                for s, d in Tools.nodes_to_edges(path):
                    if (s, d) not in self.graph.edges and (d, s) not in self.graph.edges:
                        print("path not valid")
                    assert (s, d) in self.graph.edges or (d, s) in self.graph.edges
        # for (s,d), paths in k_SP:
        #     for path in paths:
        #         edges = Tools.nodes_to_edges(path)
        #         for s, d in edges:
        #             # print(s,d)
        #             # print(list(self.graph.edges))
        #             assert (s,d) in list(self.graph.edges) or (d,s) in list(self.graph.edges)
        # if T_c is not None:
        #     # print("T_c ACTIVE")
        #     T_c = [T_c[item[0][0]-1][item[0][1]-1] for item in k_SP]
        #     for item in T_c:
        #         assert item is not np.NaN
        #         assert item != 0

        # unique_paths = Tools.get_shortest_dijikstra_all(self.graph)
        # print("available paths: {}".format(k_SP[list(k_SP.keys())[0]]))

        W = self.channels  # number of wavelengths
        K = len(k_SP.keys())  # number of node pairs
        E = len(list(self.graph.edges()))  # number of edges
        edges = list(self.graph.edges)  # list of edges

        # ILP object model
        ILP = mip.Model('ILP', solver_name=solver_name)
        ILP.verbose = 0
        ILP.threads = threads
        ILP.solver.set_dbl_param("NodeFileStart", node_file_start)

        # ILP.solver._model.setParam("NodeFileDir", "/scratch/datasets/gurobi/nodefiles")
        # gurobi.setParam("NodeFileStart", node_file_start)
        def set_str_param(param: str, value: str):
            MIP.gurobi.ffi.cdef("""int GRBsetstrparam(GRBenv *env, const char *paramname, const char *value); """,
                                override=True)

            # print(MIP.gurobi.grblib)
            GRBsetstrparam = MIP.gurobi.grblib.GRBsetstrparam
            env = MIP.gurobi.GRBgetenv(ILP.solver._model)
            # error = GRBsetdblparam(env, param.encode("utf-8"), float(value))
            error = GRBsetstrparam(env, param.encode("utf-8"), value.encode("utf-8"))
            if error != 0:
                raise MIP.gurobi.ParameterNotAvailable(
                    "Error setting gurobi double param {}  to {}".format(param, value)
                )

            if node_file_dir != None:
                set_str_param("NodeFileDir", node_file_dir)
            # set_str_param("SolFiles", "/scratch/datasets/gurobi/solutions/{}".format(_id))

        # Variables
        delta = [[[ILP.add_var(var_type="B") for w in range(W)] for k in range(len(k_SP[z]))] for z in k_SP.keys()]

        delta_i = [[[1 if ((edges[_e][0], edges[_e][1]) in Tools.nodes_to_edges(k_SP[sd][k]) or (
                    edges[_e][1], edges[_e][0]) in Tools.nodes_to_edges(k_SP[sd][k]))
                    else 0 for _e in range(E)] for k in range(len(k_SP[sd]))] for sd in k_SP.keys()]



        M = ILP.add_var(var_type="I")




        # Constraint 1
        for _e in range(E):
            for w in range(W):
                ILP.add_constr(mip.xsum(delta[z][k][w] * delta_i[z][k][_e] for z, (s,d) in enumerate(
                    k_SP.keys()) for k, path in enumerate(k_SP[(s,d)])) <= 1)

        # Constraint 2 - Replace ceiling function with +0.9999
        t_c_np = np.asarray(T_c)
        if blocking_rate != 0:
            t_c_np = np.asarray(T_c)
            edge_wave_dict = {edge: [0 for w in range(W)] for edge in self.graph.edges}
            edge_wave_dict_reverese = {(d, s): [0 for w in range(W)] for (s, d) in self.graph.edges}
            edge_wave_dict = {**edge_wave_dict, **edge_wave_dict_reverese}
            # print("operating on blocking: {}".format(blocking_rate))
            for i, (s, d) in enumerate(k_SP.keys()):
                # ILP.add_constr(mip.xsum(delta[i][k][w] for k in range(
                #     len(k_SP[(s, d)])) for w in range(W)) >= M * T_c[s - 1][d - 1], "M1")
                ILP.add_constr(mip.xsum(delta[i][k][w] for k in range(
                    len(k_SP[(s, d)])) for w in range(W)) <= M * T_c[s - 1][d - 1] , "M1")
                
            ILP.add_constr(
                mip.xsum(M * T_c[s - 1][d - 1] for z, (s, d) in enumerate(k_SP.keys())) - mip.xsum(
                    delta[z][k][w] for z, (s, d) in enumerate(k_SP.keys()) for k, path in enumerate(k_SP[(s, d)])
                    for w in range(W)) <= blocking_rate * mip.xsum(M * T_c[s - 1][d - 1] for z, (s, d) in enumerate(k_SP.keys())))
                
            # print("set blocking constraint")
        else:
            edge_wave_dict = {edge: [0 for w in range(W)] for edge in self.graph.edges}
            edge_wave_dict_reverese = {(d, s): [0 for w in range(W)] for (s, d) in self.graph.edges}
            edge_wave_dict = {**edge_wave_dict, **edge_wave_dict_reverese}
            for z, (s, d) in enumerate(k_SP.keys()):
                ILP.add_constr(
                    mip.xsum(delta[z][k][w] for k, path in enumerate(k_SP[(s, d)]) for w in range(W)) <= M * T_c[s - 1][
                        d - 1] + 0.9999)
            for i in range(len(k_SP)):
                ILP.add_constr(
                    mip.xsum(delta[i][k][w] for k, path in enumerate(k_SP[(s, d)]) for w in range(W)) >= M * T_c[s - 1][
                        d - 1])


        # Constraint 3
        ILP.add_constr(M >= 0)

        # Objective
        ILP.objective = mip.maximize(mip.xsum(delta[z][k][w] for z, (s,d) in enumerate(k_SP.keys()) for k, path in enumerate(k_SP[(s,d)]) for w in range(W)))
        ILP.sense = "MAX"
        ILP.emphasis = emphasis
        ILP.max_solutions = max_solutions
        ILP.max_mip_gap = max_gap
        # print("optimising 1...single fibre")
        status = ILP.optimize(max_seconds=max_time)
        # print("finished optimisation 1...")

        print("objective: {}".format(ILP.objective_values))
        rwa_assignment = self.convert_delta_to_rwa_assignment(delta, k_SP, W, dict_data=True)
        traffic_allocated = np.zeros((14, 14))
        for wave in rwa_assignment:
            for path in rwa_assignment[wave]:
                source = path[0] - 1
                dest = path[-1] - 1
                traffic_allocated[source, dest] += 1
                traffic_allocated[dest, source] += 1
                for (s,d) in Tools.nodes_to_edges(path):
                    edge_wave_dict[(s, d)][wave] = 1
                    edge_wave_dict[(d, s)][wave] = 1
        connections_requested = t_c_np * M.x
        connections_blocked = connections_requested - traffic_allocated
        blocked_lower_bound = blocking_rate * t_c_np * M.x
        # d_var_matrix = np.zeros((14,14))
        # for z, (s,d) in enumerate(k_SP.keys()):
        #     d_var_matrix[s-1, d-1] = T_c[s-1][d-1]*d_var[z].x
        #     d_var_matrix[d - 1, s - 1] = T_c[d - 1][s - 1] * d_var[z].x
        connections_assigned = sum(
            [1 for wavelength in rwa_assignment.keys() for path in rwa_assignment[wavelength]])
        # M_print = M
        # d_print = d_ob.x
        #
        # print("d: {}".format(D.x))
        # print("M: {}".format(M))
        # print("traffic allocated: {}".format(traffic_allocated))
        # print("connections assigned: {}".format(traffic_allocated.sum()))
        # print("connections requested: {}".format(connections_requested))
        # print("connections requested: {}".format(connections_requested.sum()))
        # print("connections blocked: {}".format(connections_blocked))
        # print("connections blocked: {}".format(connections_blocked.sum()))
        # print("blocked lower bound: {}".format(blocked_lower_bound.sum()))
        # print("blocked lower bound: {}".format(E.x))
        rwa_assignment = self.convert_delta_to_rwa_assignment(delta, k_SP, W, dict_data=True)

        connections_assigned = sum([1 for wavelength in rwa_assignment.keys() for path in rwa_assignment[wavelength]])
        # connections_demanded = sum([ILP.objective_values[0] * T_c[i] for i in range(len(k_SP))])
        # print("connections_demanded: {}".format(connections_demanded))

        data = {"rwa": rwa_assignment,
                "objective": ILP.objective_values[0],
                "status": status,
                "gap": ILP.gap,
                "connections assigned": connections_assigned,
                "blocked lower bound":blocked_lower_bound.sum(),
                "connections blocked":connections_blocked.sum(),
                "connections requested":connections_requested.sum(),
                "M":M.x}
        return data
        


    def maximise_connection_demand_with_snr_limit_req_no(self, T_c=None, e=1, k=5,
                                                         solver_name="GRB", max_time=1000, _id=0, node_file_start=0.1,
                                                         threads=10,
                                                         emphasis=2, max_gap=1e-4, max_solutions=100, blocking_rate=0,
                                                         weighted='weight',
                                                         min_snr=None,
                                                         snr_thr=11.0,
                                                         node_file_dir="/scratch/datasets/gurobi/nodefiles",
                                                         con_dem=None):
        """

        :param e:
        :param k:
        :param solver_name:
        :param max_time:
        :param _id:
        :param node_file_start:
        :param threads:
        :return:
        """
        try:
            import mip.model as mip
            import mip as MIP
            # Find k shortest paths for the graph given e
            k_SP_double = Tools.get_k_shortest_paths_MNH(self.graph, e=e, k=k, data_dict=True, weighted='weight')
            # reserved_ksp = Tools.get_k_shortest_paths_MNH(self.graph, e=e, k=k, data_dict=True, weighted='weight')
            # matrix_one = np.ones((len(self.graph.nodes), len(self.graph.nodes)))
            # np.fill_diagonal(matrix_one, 0)
            # old_T_c = (matrix_one / (len(self.graph.nodes) * (len(self.graph.nodes) - 1))).tolist()
            # for z_demands in k_SP_double:
            #     all_k_paths = k_SP_double[z_demands].copy()
            #     for index_sub_path, sub_paths in enumerate(all_k_paths):
            #         path_length = nx.path_weight(self.graph, sub_paths, weight='weight')
            #         if min_snr == None:
            #             min_snr = 30
            #         path_snr = min_snr - 10 * np.log10(path_length)
            #         if path_snr <= 11:
            #             # del k_SP_double[z_demands][index_sub_path]
            #             del k_SP_double[z_demands][k_SP_double[z_demands].index(sub_paths)]
            # if any(k_SP_double):
            #     for i in k_SP_double:
            #         if not k_SP_double[i]:
            #             T_c[i[0]-1][i[1]-1] = 0

            # k_SP_double = reserved_ksp

            k_SP = {}
            for i in range(1, len(self.graph) + 1):
                for j in range(1, len(self.graph) + 1):
                    if i == j:
                        pass
                    elif i < j:
                        pass
                    else:
                        k_SP[(i, j)] = k_SP_double[(i, j)]
            for z in k_SP:
                for path in (k_SP[z]):
                    for s, d in Tools.nodes_to_edges(path):
                        if (s, d) not in self.graph.edges and (d, s) not in self.graph.edges:
                            print("path not valid")
                        assert (s, d) in self.graph.edges or (d, s) in self.graph.edges
            # for (s,d), paths in k_SP:
            #     for path in paths:
            #         edges = Tools.nodes_to_edges(path)
            #         for s, d in edges:
            #             # print(s,d)
            #             # print(list(self.graph.edges))
            #             assert (s,d) in list(self.graph.edges) or (d,s) in list(self.graph.edges)
            # if T_c is not None:
            #     # print("T_c ACTIVE")
            #     T_c = [T_c[item[0][0]-1][item[0][1]-1] for item in k_SP]
            #     for item in T_c:
            #         assert item is not np.NaN
            #         assert item != 0

            # unique_paths = Tools.get_shortest_dijikstra_all(self.graph)
            # print("available paths: {}".format(k_SP[list(k_SP.keys())[0]]))

            W = self.channels  # number of wavelengths
            K = len(k_SP.keys())  # number of node pairs
            E = len(list(self.graph.edges()))  # number of edges
            edges = list(self.graph.edges)  # list of edges

            # ILP object model
            ILP = mip.Model('ILP', solver_name=solver_name)
            ILP.verbose = 0
            ILP.threads = threads
            ILP.solver.set_dbl_param("NodeFileStart", node_file_start)

            # ILP.solver._model.setParam("NodeFileDir", "/scratch/datasets/gurobi/nodefiles")
            # gurobi.setParam("NodeFileStart", node_file_start)
            def set_str_param(param: str, value: str):
                MIP.gurobi.ffi.cdef("""int GRBsetstrparam(GRBenv *env, const char *paramname, const char *value); """,
                                    override=True)

                # print(MIP.gurobi.grblib)
                GRBsetstrparam = MIP.gurobi.grblib.GRBsetstrparam
                env = MIP.gurobi.GRBgetenv(ILP.solver._model)
                # error = GRBsetdblparam(env, param.encode("utf-8"), float(value))
                error = GRBsetstrparam(env, param.encode("utf-8"), value.encode("utf-8"))
                if error != 0:
                    raise MIP.gurobi.ParameterNotAvailable(
                        "Error setting gurobi double param {}  to {}".format(param, value)
                    )

            if node_file_dir != None:
                set_str_param("NodeFileDir", node_file_dir)
            # set_str_param("SolFiles", "/scratch/datasets/gurobi/solutions/{}".format(_id))

            # Variables
            delta = [[[ILP.add_var(var_type="B") for w in range(W)] for k in range(len(k_SP[z]))] for z in k_SP.keys()]

            delta_i = [[[1 if ((edges[_e][0], edges[_e][1]) in Tools.nodes_to_edges(k_SP[sd][k]) or (
                edges[_e][1], edges[_e][0]) in Tools.nodes_to_edges(k_SP[sd][k]))
                         else 0 for _e in range(E)] for k in range(len(k_SP[sd]))] for sd in k_SP.keys()]

            # delta_i = [[[1 if ((edges[_e][0], edges[_e][1]) in Tools.nodes_to_edges(k_SP[sd][k]) or (
            #     edges[_e][1], edges[_e][0]) in Tools.nodes_to_edges(k_SP[sd][k]))
            #              else 0 for _e in range(E)] if self.get_snr(k, min_snr) >= 11 else 0 for k in range(len(k_SP[sd]))] for sd in k_SP.keys()]

            for z, (s, d) in enumerate(k_SP.keys()):
                for k, path in enumerate(k_SP[(s, d)]):
                    for w in range(W):
                        snr_val_target = self.get_snr(path, min_snr[w])
                        ILP.add_constr(delta[z][k][w] * snr_val_target >= snr_thr * delta[z][k][w])



            M = ILP.add_var(var_type="I")

            # Constraint 1
            for _e in range(E):
                for w in range(W):
                    ILP.add_constr(mip.xsum(delta[z][k][w] * delta_i[z][k][_e] for z, (s, d) in enumerate(
                        k_SP.keys()) for k, path in enumerate(k_SP[(s, d)])) <= 1)

            # Constraint 2 - Replace ceiling function with +0.9999
            if blocking_rate != 0:
                t_c_np = np.asarray(T_c)
                edge_wave_dict = {edge: [0 for w in range(W)] for edge in self.graph.edges}
                edge_wave_dict_reverese = {(d, s): [0 for w in range(W)] for (s, d) in self.graph.edges}
                edge_wave_dict = {**edge_wave_dict, **edge_wave_dict_reverese}
                # print("operating on blocking: {}".format(blocking_rate))
                for i, (s, d) in enumerate(k_SP.keys()):
                    # ILP.add_constr(mip.xsum(delta[i][k][w] for k in range(
                    #     len(k_SP[(s, d)])) for w in range(W)) >= M * T_c[s - 1][d - 1], "M1")
                    ILP.add_constr(mip.xsum(delta[i][k][w] for k in range(
                        len(k_SP[(s, d)])) for w in range(W)) <= M * T_c[s - 1][d - 1], "M1")

                # ILP.add_constr(
                    # mip.xsum(M * T_c[s - 1][d - 1] for z, (s, d) in enumerate(k_SP.keys())) - mip.xsum(
                    #     delta[z][k][w] for z, (s, d) in enumerate(k_SP.keys()) for k, path in enumerate(k_SP[(s, d)])
                    #     for w in range(W)) <= blocking_rate * mip.xsum(
                    #     M * T_c[s - 1][d - 1] for z, (s, d) in enumerate(k_SP.keys())))
                # ILP.add_constr(
                #     mip.xsum(M * T_c[s - 1][d - 1] for z, (s, d) in enumerate(k_SP.keys())) - mip.xsum(
                #         delta[z][k][w] for z, (s, d) in enumerate(k_SP.keys()) for k, path in enumerate(k_SP[(s, d)])
                #         for w in range(W)) <= blocking_rate * mip.xsum(
                #         M * T_c[s - 1][d - 1] for z, (s, d) in enumerate(k_SP.keys())))
                ILP.add_constr(
                    mip.xsum(delta[z][k][w] for z, (s, d) in enumerate(k_SP.keys()) for k, path in enumerate(k_SP[(s, d)])
                             for w in range(W)) <= mip.xsum(con_dem * T_c[s - 1][d - 1] for z, (s, d) in enumerate(k_SP.keys())))

                # print("set blocking constraint")
            else:
                for z, (s, d) in enumerate(k_SP.keys()):
                    ILP.add_constr(
                        mip.xsum(delta[z][k][w] for k, path in enumerate(k_SP[(s, d)]) for w in range(W)) <= M *
                        T_c[s - 1][
                            d - 1] + 0.9999)
                for i in range(len(k_SP)):
                    ILP.add_constr(
                        mip.xsum(delta[i][k][w] for k, path in enumerate(k_SP[(s, d)]) for w in range(W)) >= M *
                        T_c[s - 1][
                            d - 1])

            # Constraint 3
            ILP.add_constr(M >= 0)

            # Objective
            ILP.objective = mip.maximize(mip.xsum(
                delta[z][k][w] for z, (s, d) in enumerate(k_SP.keys()) for k, path in enumerate(k_SP[(s, d)]) for w in
                range(W)))
            ILP.sense = "MAX"

            # Optimise
            ILP.emphasis = emphasis
            ILP.max_solutions = max_solutions
            ILP.max_mip_gap = max_gap
            # print("optimising 1...single fibre")
            status = ILP.optimize(max_seconds=max_time)
            # print("finished optimisation 1...")

            # if blocking_rate != 0:
            #     ILP = mip.Model('ILP', solver_name=solver_name)
            #     ILP.verbose = 0
            #     ILP.threads = threads
            #     ILP.solver.set_dbl_param("NodeFileStart", node_file_start)
            #     delta = [[[ILP.add_var(var_type="B") for w in range(W)] for k in range(len(k_SP[z]))] for z in k_SP.keys()]

            #     for _e in range(E):
            #         for w in range(W):
            #             ILP.add_constr(mip.xsum(delta[z][k][w] * delta_i[z][k][_e] for z, (s, d) in enumerate(
            #                 k_SP.keys()) for k, path in enumerate(k_SP[(s, d)])) <= 1)

            #     edge_wave_dict = {edge: [0 for w in range(W)] for edge in self.graph.edges}
            #     edge_wave_dict_reverese = {(d, s): [0 for w in range(W)] for (s, d) in self.graph.edges}
            #     edge_wave_dict = {**edge_wave_dict, **edge_wave_dict_reverese}
            #     # print(ILP.num_rows)

            #     # print(ILP.num_rows)
            #     M = M.x
            #     # M=5096
            #     print("M: {}".format(M))
            #     t_c_np = np.asarray(T_c)
            #     #
            #     print(t_c_np*M)
            #     # number_of_allocated_connections = sum(
            #     #     [delta[z][k][w].x for z, (s, d) in enumerate(k_SP.keys()) for k, path in enumerate(k_SP[(s, d)])
            #     #      for w in range(W)])
            #     # print("allocated connections: {}".format(number_of_allocated_connections))
            #     # M = ILP.add_var(var_type="I")
            #     D = ILP.add_var(var_type="I")
            #     C_z = [ILP.add_var(var_type="I") for z, (s, d) in enumerate(k_SP.keys())]
            #     E = ILP.add_var(var_type="I")

            #     for z, (s, d) in enumerate(k_SP.keys()):
            #         ILP.add_constr(C_z[z] >= (M + D) * T_c[s - 1][d - 1])
            #         ILP.add_constr(C_z[z] <= (M + D) * T_c[s - 1][d - 1] + 0.9999)
            #     ILP.add_constr(E <= blocking_rate * mip.xsum(C_z[z] for z, (s, d) in enumerate(k_SP.keys())))
            #     ILP.add_constr(E >= blocking_rate * mip.xsum(C_z[z] for z, (s, d) in enumerate(k_SP.keys())) - 0.9999)

            #     for z, (s, d) in enumerate(k_SP.keys()):
            #         ILP.add_constr(mip.xsum(delta[z][k][w] for k in range(
            #             len(k_SP[(s, d)])) for w in range(W)) >= M * T_c[s - 1][d - 1])
            #         ILP.add_constr(mip.xsum(delta[z][k][w] for k in range(
            #             len(k_SP[(s, d)])) for w in range(W)) <= C_z[z])
            #     ILP.add_constr(
            #         mip.xsum(C_z[z] for z, (s, d) in enumerate(k_SP.keys())) - mip.xsum(
            #             delta[z][k][w] for z, (s, d) in enumerate(k_SP.keys()) for k, path in enumerate(k_SP[(s, d)])
            #             for w in range(W))
            #         <= E)
            #     # ILP.add_constr(
            #     #     mip.xsum((M + D) * T_c[s - 1][d - 1] for z, (s, d) in enumerate(k_SP.keys())) - mip.xsum(
            #     #         delta[z][k][w] for z, (s, d) in enumerate(k_SP.keys()) for k, path in
            #     #         enumerate(k_SP[(s, d)]) for w in range(W))
            #     #     >= blocking_rate * mip.xsum(
            #     #         (M + D) * T_c[s - 1][d - 1] for z, (s, d) in enumerate(k_SP.keys()))*0.9
            #     # )

            #     ILP.objective = mip.maximize(mip.xsum(
            #         delta[z][k][w] for z, (s, d) in enumerate(k_SP.keys()) for k, path in enumerate(k_SP[(s, d)]) for w in
            #         range(W))) + D

            #     print("optimising 2...")
            #     ILP.emphasis = emphasis
            #     ILP.max_solutions = max_solutions
            #     ILP.max_mip_gap = max_gap
            #     status = ILP.optimize(max_seconds=max_time)
            #     print("optimisation 2 finished...")
            #     print("status: {}".format(status))
            # if ILP.num_solutions:
            #     print("objective values: {}".format(ILP.objective_values))
            print("objective: {}".format(ILP.objective_values))
            rwa_assignment = self.convert_delta_to_rwa_assignment(delta, k_SP, W, dict_data=True)
            traffic_allocated = np.zeros((14, 14))
            for wave in rwa_assignment:
                for path in rwa_assignment[wave]:
                    source = path[0] - 1
                    dest = path[-1] - 1
                    traffic_allocated[source, dest] += 1
                    traffic_allocated[dest, source] += 1
                    for (s, d) in Tools.nodes_to_edges(path):
                        edge_wave_dict[(s, d)][wave] = 1
                        edge_wave_dict[(d, s)][wave] = 1
            connections_requested = t_c_np * M.x
            connections_blocked = connections_requested - traffic_allocated
            blocked_lower_bound = blocking_rate * t_c_np * M.x
            # d_var_matrix = np.zeros((14,14))
            # for z, (s,d) in enumerate(k_SP.keys()):
            #     d_var_matrix[s-1, d-1] = T_c[s-1][d-1]*d_var[z].x
            #     d_var_matrix[d - 1, s - 1] = T_c[d - 1][s - 1] * d_var[z].x
            connections_assigned = sum(
                [1 for wavelength in rwa_assignment.keys() for path in rwa_assignment[wavelength]])
            # M_print = M
            # d_print = d_ob.x
            #
            # print("d: {}".format(D.x))
            # print("M: {}".format(M))
            # print("traffic allocated: {}".format(traffic_allocated))
            # print("connections assigned: {}".format(traffic_allocated.sum()))
            # print("connections requested: {}".format(connections_requested))
            # print("connections requested: {}".format(connections_requested.sum()))
            # print("connections blocked: {}".format(connections_blocked))
            # print("connections blocked: {}".format(connections_blocked.sum()))
            # print("blocked lower bound: {}".format(blocked_lower_bound.sum()))
            # print("blocked lower bound: {}".format(E.x))
            rwa_assignment = self.convert_delta_to_rwa_assignment(delta, k_SP, W, dict_data=True)

            connections_assigned = sum(
                [1 for wavelength in rwa_assignment.keys() for path in rwa_assignment[wavelength]])
            # connections_demanded = sum([ILP.objective_values[0] * T_c[i] for i in range(len(k_SP))])

            # print("connections assigned: {}".format(connections_assigned))
            # print("connections_demanded: {}".format(connections_demanded))

            data = {"rwa": rwa_assignment,
                    "objective": ILP.objective_values[0],
                    "status": status,
                    "gap": ILP.gap,
                    "connections assigned": connections_assigned,
                    "blocked lower bound": blocked_lower_bound.sum(),
                    "connections blocked": connections_blocked.sum(),
                    "connections requested": connections_requested.sum(),
                    "M": M.x}
            return data
        except Exception as err:
            print(err)
            traceback.print_exc()


    def get_snr(self, sub_paths_k, min_snr):
        path_length = nx.path_weight(self.graph, sub_paths_k, weight='weight')
        path_snr = min_snr - 10 * np.log10(path_length)
        return path_snr


    def maximise_uniform_connection_demand(self, e=1, k=5,
                                          solver_name="GRB", max_time=1000, _id=0, node_file_start=0.1, threads=10):
        """
        Method to maximise the uniform bandiwidth that is able to be routed.

        :param e:       Argument for find k-shortest paths + len(e) paths - int
        :solver_name:   Solver to use to solve the ILP problem  - string
        :return:        Objective value
        :rtype:         float
        """
        import mip.model as mip
        import mip as MIP
        # Find k shortest paths for the graph given e
        k_SP = Tools.get_k_shortest_paths_MNH(self.graph, e=e, k=k)

        unique_paths = Tools.get_shortest_dijikstra_all(self.graph)

        W = self.channels                       # number of wavelengths
        K = len(k_SP)                           # number of node pairs
        E = len(list(self.graph.edges()))       # number of edges
        edges = list(self.graph.edges)          # list of edges

        # ILP object model
        ILP = mip.Model('ILP', solver_name=solver_name)
        ILP.verbose = 0
        ILP.threads = threads
        ILP.solver.set_dbl_param("NodeFileStart", node_file_start)

        # ILP.solver._model.setParam("NodeFileDir", "/scratch/datasets/gurobi/nodefiles")
        # gurobi.setParam("NodeFileStart", node_file_start)
        def set_str_param(param: str, value: str):
            MIP.gurobi.ffi.cdef("""int GRBsetstrparam(GRBenv *env, const char *paramname, const char *value); """,
                                override=True)

            print(MIP.gurobi.grblib)
            GRBsetstrparam = MIP.gurobi.grblib.GRBsetstrparam
            env = MIP.gurobi.GRBgetenv(ILP.solver._model)
            # error = GRBsetdblparam(env, param.encode("utf-8"), float(value))
            error = GRBsetstrparam(env, param.encode("utf-8"), value.encode("utf-8"))
            if error != 0:
                raise MIP.gurobi.ParameterNotAvailable(
                    "Error setting gurobi double param {}  to {}".format(param, value)
                )

        set_str_param("NodeFileDir", "/scratch/datasets/gurobi/nodefiles")
        set_str_param("SolFiles", "/scratch/datasets/gurobi/solutions/{}".format(_id))

        # Variables
        delta_i = [[[1 if (edges[_e] in Tools.nodes_to_edges(k_SP[i][1][k]) or (edges[_e][1], edges[_e][0]) in
                           Tools.nodes_to_edges(k_SP[i][1][k])) else 0 for
                        _e in range(E)] for k in range(len(k_SP[i][1]))] for i in range(
                        len(k_SP))]

        delta = [[[ILP.add_var(var_type="B") for w in range(W)] for p in range(
            len(k_SP[k][1]))] for k in range(K)]

        M = ILP.add_var(var_type="I")

        #Constraint 1
        for _e in range(E):
            for w in range(W):
                ILP.add_constr(mip.xsum(delta[i][k][w]*delta_i[i][k][_e] for i in range(
                    len(k_SP)) for k in range(len(k_SP[i][1])))  <= 1)

        # Constraint 2

        for i in range(len(k_SP)):
            ILP.add_constr(mip.xsum(delta[i][k][w] for k in range(
                                            len(k_SP[i][1])) for w in range(W)) == M)

        # Constraint 3
        ILP.add_constr(M >= 0)

        #Objective
        ILP.objective = M
        ILP.sense = "MAX"

        #Optimise
        ILP.emphasis = 2
        ILP.optimize(max_seconds=max_time )
        if ILP.num_solutions:
            print("objective values: {}".format(ILP.objective_values))
        rwa_assignment = self.convert_delta_to_rwa_assignment(delta, k_SP, W)
        return rwa_assignment, ILP.objective_values[0]

    def minimise_total_path_length(self, T_c=None, e=1, k=5,
                                   solver_name="GRB", max_time=1000, _id=0, node_file_start=0.1, threads=10,
                                   emphasis=2, max_gap=1e-4, max_solutions=100,
                                   node_file_dir="/scratch/datasets/gurobi/nodefiles"):
        """

        :param e:
        :param k:
        :param solver_name:
        :param max_time:
        :param _id:
        :param node_file_start:
        :param threads:
        :return:
        """
        import mip.model as mip
        import mip as MIP
        # Find k shortest paths for the graph given e
        k_SP = Tools.get_k_shortest_paths_MNH(self.graph, e=e, k=k)
        if T_c is not None:
            print("T_c ACTIVE")
            T_c = [T_c[item[0][0] - 1][item[0][1] - 1] for item in k_SP]
            for item in T_c:
                assert item is not np.NaN
                assert item != 0

        unique_paths = Tools.get_shortest_dijikstra_all(self.graph)

        W = self.channels  # number of wavelengths
        K = len(k_SP)  # number of node pairs
        E = len(list(self.graph.edges()))  # number of edges
        edges = list(self.graph.edges)  # list of edges

        # ILP object model
        ILP = mip.Model('ILP', solver_name=solver_name)
        ILP.verbose = 0
        ILP.threads = threads
        ILP.solver.set_dbl_param("NodeFileStart", node_file_start)

        # ILP.solver._model.setParam("NodeFileDir", "/scratch/datasets/gurobi/nodefiles")
        # gurobi.setParam("NodeFileStart", node_file_start)
        def set_str_param(param: str, value: str):
            MIP.gurobi.ffi.cdef("""int GRBsetstrparam(GRBenv *env, const char *paramname, const char *value); """,
                                override=True)

            print(MIP.gurobi.grblib)
            GRBsetstrparam = MIP.gurobi.grblib.GRBsetstrparam
            env = MIP.gurobi.GRBgetenv(ILP.solver._model)
            # error = GRBsetdblparam(env, param.encode("utf-8"), float(value))
            error = GRBsetstrparam(env, param.encode("utf-8"), value.encode("utf-8"))
            if error != 0:
                raise MIP.gurobi.ParameterNotAvailable(
                    "Error setting gurobi double param {}  to {}".format(param, value)
                )

        set_str_param("NodeFileDir", node_file_dir)
        # set_str_param("SolFiles", "/scratch/datasets/gurobi/solutions/{}".format(_id))

        # Variables
        delta_i = [[[1 if (edges[_e] in Tools.nodes_to_edges(k_SP[i][1][k]) or (edges[_e][1], edges[_e][0]) in
                           Tools.nodes_to_edges(k_SP[i][1][k])) else 0 for
                     _e in range(E)] for k in range(len(k_SP[i][1]))] for i in range(
            len(k_SP))]

        delta = [[[ILP.add_var(var_type="B") for w in range(W)] for p in range(
            len(k_SP[k][1]))] for k in range(K)]

        M = ILP.add_var(var_type="I")

        # Constraint 1
        for _e in range(E):
            for w in range(W):
                ILP.add_constr(mip.xsum(delta[i][k][w] * delta_i[i][k][_e] for i in range(
                    len(k_SP)) for k in range(len(k_SP[i][1]))) <= 1)

        # Constraint 2 - route a connection for each entry of T^C_z

        for i in range(len(k_SP)):
            ILP.add_constr(mip.xsum(delta[i][k][w] for k in range(
                len(k_SP[i][1])) for w in range(W)) == T_c[i])

        # Constraint 3
        ILP.add_constr(M >= 0)

        # Objective
        ILP.objective = mip.xsum(delta[i][k][w]*len(k_SP[i][1][k]) for i in range(len(k_SP))
                                 for k in range(len(k_SP[i][1])) for w in range(W))
        ILP.sense = "MIN"

        # Optimise
        ILP.emphasis = emphasis
        ILP.max_solutions = max_solutions
        ILP.max_mip_gap = max_gap
        status = ILP.optimize(max_seconds=max_time)
        if ILP.num_solutions:
            print("objective values: {}".format(ILP.objective_values))
        rwa_assignment = self.convert_delta_to_rwa_assignment(delta, k_SP, W)
        print(ILP.objective_values)
        data = {"rwa": rwa_assignment,
                "objective": ILP.objective_values[0],
                "status": status,
                "gap": ILP.gap}

        return data

    def maximise_uniform_bandwidth_demand(self, e=1, k=5,
                                          solver_name="GRB", max_time=1000, T=0,
                                          shortest_paths_only=False, capacity_constraint=False,
                                          threads=4, node_file_start=0.1, collection="ilp-test", db="Topology_Data",
                                          _id=0, emphasis=0, node_file_dir="/scratch/datasets/gurobi/nodefiles",
                                          solution_file_dir="/scratch/datasets/gurobi/solutions/{}",
                                          c_type="C",
                                          verbose=0, weighted=None,
                                          mip_gap=1e-4, max_solutions=100, 
                                          channels=100, fibre_num=1):
        """
        Method to maximise the uniform bandiwidth that is able to be routed.

        :param e:       Argument for find k-shortest paths + len(e) paths - int
        :solver_name:   Solver to use to solve the ILP problem  - string
        :return:        Objective value
        :rtype:         float
        """
        import mip.model as mip
        import mip as MIP
        # print(_id)
        # Find k shortest paths for the graph given e
        k_SP = Tools.get_k_shortest_paths_MNH(self.graph, e=e, k=k, weighted=weighted)

        # Add estimate of worst case SNR for every path found (full occupation)
        pl = PhysicalLayer(self.graph,channels, self.channel_bandwidth)
        pl.add_wavelengths_full_occupation(channels_full=channels)
        pl.add_uniform_launch_power_to_links(channels)
        pl.add_non_linear_NSR_to_links(channels_full=channels,
                                       channel_bandwidth=self.channel_bandwidth)
        unique_paths = Tools.get_shortest_dijikstra_all(self.graph)
        if shortest_paths_only:
            SNR_list = pl.get_SNR_shortest_path_node_pair(channels, unique_paths)
        else:
            SNR_list = pl.get_SNR_k_SP(channels, k_SP)

        W = channels*fibre_num                       # number of wavelengths
        print("W: {}".format(W))
        K = len(k_SP)                           # number of node pairs
        E = len(list(self.graph.edges()))       # number of edges
        edges = list(self.graph.edges)          # list of edges

        # ILP object model
        ILP = mip.Model('ILP', solver_name=solver_name)
        ILP.solver.set_dbl_param("NodeFileStart", node_file_start)
        # ILP.solver._model.setParam("NodeFileDir", "/scratch/datasets/gurobi/nodefiles")
        # gurobi.setParam("NodeFileStart", node_file_start)
        def set_str_param(param: str, value: str):
            MIP.gurobi.ffi.cdef("""int GRBsetstrparam(GRBenv *env, const char *paramname, const char *value); """,
                                override=True)

            # print(MIP.gurobi.grblib)
            GRBsetstrparam = MIP.gurobi.grblib.GRBsetstrparam
            env = MIP.gurobi.GRBgetenv(ILP.solver._model)
            # error = GRBsetdblparam(env, param.encode("utf-8"), float(value))
            error = GRBsetstrparam(env, param.encode("utf-8"), value.encode("utf-8"))
            if error != 0:
                raise MIP.gurobi.ParameterNotAvailable(
                    "Error setting gurobi double param {}  to {}".format(param, value)
                )
        if node_file_dir is not None:
            set_str_param("NodeFileDir", node_file_dir)
        if solution_file_dir is not None:
            set_str_param("SolFiles", solution_file_dir.format(_id))


        ILP.verbose = verbose
        ILP.threads = threads
        # ILP.max_mip_gap=mip_gap

        # Variables
        delta_i = [[[1 if (edges[_e] in Tools.nodes_to_edges(k_SP[i][1][k]) or (edges[_e][1], edges[_e][0]) in
                           Tools.nodes_to_edges(k_SP[i][1][k])) else 0 for
                        _e in range(E)] for k in range(len(k_SP[i][1]))] for i in range(
                        len(k_SP))]

        delta = [[[ILP.add_var(var_type="B", name='rwa-w-{}-k-{}-z-{}'.format(w,p,k)) for w in range(W)] for p in range(
            len(k_SP[k][1]))] for k in range(K)]

        ######################

        # def callback( p_model: CData, where: int) -> int:
        #     if where == gurobi.Callback.MIPSOL:
        #         delta_x=[[[0 for w in range(W)] for p in range(len(k_SP[k][1]))] for k in range(K)]
        #         for k in range(K):
        #             for p in range(len(k_SP[k][1])):
        #                 for w in range(W):
        #                     delta_x[k][p][w] = ILP.solver.var_get_x(delta[k][p][w])
        #         rwa = self.convert_delta_to_rwa_assignment(delta_x, k_SP, W)
        #         rwa = ntTools.write_database_dict(rwa)
        #         Database.update_data_with_id(db, collection, _id, newvals={"$set":{"ILP intermediate rwa":rwa}})
        # MIP.gurobi.GRBsetcallbackfunc(ILP.solver._model, *callback, ffi.NULL)
        ################

        if T==0:
            assert (len(self.graph)*(len(self.graph)-1))/2 == len(k_SP)
            T = [1/(len(self.graph)*(len(self.graph)-1)) for k in range(len(k_SP))]
        if shortest_paths_only:
            C = [[float(self.channel_bandwidth * np.log2(1 + SNR_list[i][2])) for k in range(
                len(k_SP[i][1]))] for i in range(len(SNR_list))]
        else:
            C = [[float(self.channel_bandwidth*np.log2(1+SNR_list[i][1][k])) for k in range(
                                len(SNR_list[i][1]))] for i in range(len(SNR_list))]

        c = ILP.add_var(var_type=c_type)
        # assert type(delta) is not None
        # assert type(delta_i) is not None
        # assert type(k_SP) is not None
        # print("k_SP: {}".format(type(k_SP)))
        # print("delta: {}".format(type(delta)))
        # print("delta_i: {}".format(type(delta_i)))
        # print("C_i: {}".format(type(C)))
        # print("T_i: {}".format(type(T)))
        #Constraint 1
        for _e in range(E):
            for w in range(W):
                ILP.add_constr(mip.xsum(delta[i][k][w]*delta_i[i][k][_e] for i in range(
                    len(k_SP)) for k in range(len(k_SP[i][1])))  <= 1)

        # Constraint 2

        for i in range(len(k_SP)):
            ILP.add_constr(mip.xsum(delta[i][k][w] * C[i][k]  for k in range(
                                            len(k_SP[i][1])) for w in range(W)) >= c*T[i])
            # ILP.add_constr(mip.xsum(delta[i][k][w] * C[i][k] - c*T[i] for k in range(
            #                                 len(k_SP[i][1])) for w in range(W)) <= 2*c*T[i])
        if capacity_constraint:
            print("CAPACITY CONSTRAINT ACTIVE")
            for i in range(len(k_SP)):
                ILP.add_constr(mip.xsum(delta[i][k][w] * C[i][k] - c*T[i] for k in range(
                                                len(k_SP[i][1])) for w in range(W)) <= max(C[i]))
        # Constraint 3
        # ILP.add_constr(c >= 0)

        #Objective
        ILP.objective = c
        ILP.sense = "MAX"


        #Optimise
        ILP.emphasis = emphasis

        status = ILP.optimize(max_seconds=max_time, max_solutions=max_solutions)
        print("status: {}".format(status.value))
        # print("status: {}".format(status(0)))
        # print("status: {}".format(status(4)))
        # print("status: {}".format(str(status)))

        if ILP.num_solutions:
            print("objective values: {}".format(ILP.objective_values))

        print("no assertion")
        # for i in range(len(k_SP)):
        #     # print("achieved value: {}".format(
        #     a = sum([delta[i][k][w].x * C[i][k] - ILP.objective_values[0] * T[i] for k in range(len(k_SP[i][1]))for w in range(W)])
        #     #          for w in range(W)])))
        #     # if a <=0:
        #     #     print(a)
        #     assert a >= -0.1

        rwa_assignment = self.convert_delta_to_rwa_assignment(delta, k_SP, W)
        data = {"rwa":rwa_assignment,
                "objective":ILP.objective_values[0],
                "status":status,
                "gap":ILP.gap}
        return data


    def maximise_uniform_bandwidth_demand2(self, e=1, k=5,
                                           solver_name="GRB", max_time=1000, T=0,
                                           shortest_paths_only=False, capacity_constraint=False,
                                           threads=4, node_file_start=0.1, collection="ilp-test", db="Topology_Data",
                                           _id=0, emphasis=0, node_file_dir="C:/ucl_repo_GL/core-network-simulations/network-upgrade-case-study/simulations/scaling/grbnodes0",
                                           solution_file_dir="C:/ucl_repo_GL/core-network-simulations/network-upgrade-case-study/simulations/scaling/grbnodes0/{}",
                                           c_type="C",
                                           verbose=0,
                                           mip_gap=1e-4,
                                           snr_profile=None,
                                           min_thr=None):
        """
        Method to maximise the uniform bandiwidth that is able to be routed.

        :param e:       Argument for find k-shortest paths + len(e) paths - int
        :solver_name:   Solver to use to solve the ILP problem  - string
        :return:        Objective value
        :rtype:         float
        """
        import mip.model as mip
        import mip as MIP
        # print(_id)
        # Find k shortest paths for the graph given e
        k_SP = Tools.get_k_shortest_paths_MNH(self.graph, e=e, k=k, weighted='weight')

        # Add estimate of worst case SNR for every path found (full occupation)
        pl = PhysicalLayer(self.graph,self.channels, self.channel_bandwidth)
        pl.add_wavelengths_full_occupation(channels_full=self.channels)
        pl.add_uniform_launch_power_to_links(self.channels)
        pl.add_non_linear_NSR_to_links(channels_full=self.channels,
                                       channel_bandwidth=self.channel_bandwidth)
        unique_paths = Tools.get_shortest_dijikstra_all(self.graph)
        if shortest_paths_only:
            SNR_list = pl.get_SNR_shortest_path_node_pair(self.channels, unique_paths)
        else:
            # SNR_list = pl.get_SNR_k_SP(self.channels, k_SP)
            SNR_list = self.create_snr_list_max_cap(k_SP, snr_profile)

        W = self.channels                       # number of wavelengths
        K = len(k_SP)                           # number of node pairs
        E = len(list(self.graph.edges()))       # number of edges
        edges = list(self.graph.edges)          # list of edges

        # ILP object model
        ILP = mip.Model('ILP', solver_name=solver_name)
        ILP.solver.set_dbl_param("NodeFileStart", node_file_start)
        # ILP.solver._model.setParam("NodeFileDir", "/scratch/datasets/gurobi/nodefiles")
        # gurobi.setParam("NodeFileStart", node_file_start)
        def set_str_param(param: str, value: str):
            MIP.gurobi.ffi.cdef("""int GRBsetstrparam(GRBenv *env, const char *paramname, const char *value); """,
                                override=True)

            # print(MIP.gurobi.grblib)
            GRBsetstrparam = MIP.gurobi.grblib.GRBsetstrparam
            env = MIP.gurobi.GRBgetenv(ILP.solver._model)
            # error = GRBsetdblparam(env, param.encode("utf-8"), float(value))
            error = GRBsetstrparam(env, param.encode("utf-8"), value.encode("utf-8"))
            if error != 0:
                raise MIP.gurobi.ParameterNotAvailable(
                    "Error setting gurobi double param {}  to {}".format(param, value)
                )
        if node_file_dir is not None:
            set_str_param("NodeFileDir", node_file_dir)
        if solution_file_dir is not None:
            set_str_param("SolFiles", solution_file_dir.format(_id))


        ILP.verbose = verbose
        ILP.threads = threads
        ILP.max_mip_gap=mip_gap

        # Variables
        delta_i = [[[1 if (edges[_e] in Tools.nodes_to_edges(k_SP[i][1][k]) or (edges[_e][1], edges[_e][0]) in
                           Tools.nodes_to_edges(k_SP[i][1][k])) else 0 for
                        _e in range(E)] for k in range(len(k_SP[i][1]))] for i in range(
                        len(k_SP))]

        delta = [[[ILP.add_var(var_type="B", name='rwa-w-{}-k-{}-z-{}'.format(w,p,k)) for w in range(W)] for p in range(
            len(k_SP[k][1]))] for k in range(K)]

        ######################

        # def callback( p_model: CData, where: int) -> int:
        #     if where == gurobi.Callback.MIPSOL:
        #         delta_x=[[[0 for w in range(W)] for p in range(len(k_SP[k][1]))] for k in range(K)]
        #         for k in range(K):
        #             for p in range(len(k_SP[k][1])):
        #                 for w in range(W):
        #                     delta_x[k][p][w] = ILP.solver.var_get_x(delta[k][p][w])
        #         rwa = self.convert_delta_to_rwa_assignment(delta_x, k_SP, W)
        #         rwa = ntTools.write_database_dict(rwa)
        #         Database.update_data_with_id(db, collection, _id, newvals={"$set":{"ILP intermediate rwa":rwa}})
        # MIP.gurobi.GRBsetcallbackfunc(ILP.solver._model, *callback, ffi.NULL)
        ################

        if T==0:
            assert (len(self.graph)*(len(self.graph)-1))/2 == len(k_SP)
            T = [1/(len(self.graph)*(len(self.graph)-1)) for k in range(len(k_SP))]
        if shortest_paths_only:
            C = [[float(self.channel_bandwidth * np.log2(1 + SNR_list[i][2])) for k in range(
                len(k_SP[i][1]))] for i in range(len(SNR_list))]
        else:
            C = [[float(self.channel_bandwidth*np.log2(1+SNR_list[i][1][k])) for k in range(
                                len(SNR_list[i][1]))] for i in range(len(SNR_list))]

        for z, (s, d) in enumerate(k_SP):
            for k, path in enumerate((s, d)[1]):
                for w in range(W):
                    snr_val_target = self.get_snr(path, snr_profile[w])
                    ILP.add_constr(delta[z][k][w] * snr_val_target >= 11.0 * delta[z][k][w])

        c = ILP.add_var(var_type=c_type)
        # assert type(delta) is not None
        # assert type(delta_i) is not None
        # assert type(k_SP) is not None
        # print("k_SP: {}".format(type(k_SP)))
        # print("delta: {}".format(type(delta)))
        # print("delta_i: {}".format(type(delta_i)))
        # print("C_i: {}".format(type(C)))
        # print("T_i: {}".format(type(T)))
        #Constraint 1
        for _e in range(E):
            for w in range(W):
                ILP.add_constr(mip.xsum(delta[i][k][w]*delta_i[i][k][_e] for i in range(
                    len(k_SP)) for k in range(len(k_SP[i][1])))  <= 1)

        # Constraint 2

        for i in range(len(k_SP)):
            ILP.add_constr(mip.xsum(delta[i][k][w] * C[i][k] - c*T[i] for k in range(
                                            len(k_SP[i][1])) for w in range(W)) >= 0)
        if capacity_constraint:
            print("CAPACITY CONSTRAINT ACTIVE")
            for i in range(len(k_SP)):
                ILP.add_constr(mip.xsum(delta[i][k][w] * C[i][k] - c*T[i] for k in range(
                                                len(k_SP[i][1])) for w in range(W)) <= max(C[i]))
        # Constraint 3
        # ILP.add_constr(c >= 0)

        #Objective
        ILP.objective = c
        ILP.sense = "MAX"


        #Optimise
        ILP.emphasis = emphasis

        status = ILP.optimize(max_seconds=max_time)
        print("status: {}".format(status.value))
        # print("status: {}".format(status(0)))
        # print("status: {}".format(status(4)))
        # print("status: {}".format(str(status)))

        if ILP.num_solutions:
            print("objective values: {}".format(ILP.objective_values))
        for i in range(len(k_SP)):
            # print("achieved value: {}".format(
            a = sum([delta[i][k][w].x * C[i][k] - ILP.objective_values[0] * T[i] for k in range(len(k_SP[i][1]))for w in range(W)])
            #          for w in range(W)])))
            # if a <=0:
            #     print(a)
            assert a >= -0.1

        rwa_assignment = self.convert_delta_to_rwa_assignment(delta, k_SP, W)
        data = {"rwa":rwa_assignment,
                "objective":ILP.objective_values[0],
                "status":status,
                "gap":ILP.gap}
        return data

    def maximise_uniform_bandwidth_demand2_wavelength(self,T_c= None, e=1, k=5,
                                                      solver_name="GRB", max_time=1000, T=0,
                                                      shortest_paths_only=False, capacity_constraint=False,
                                                      threads=4, node_file_start=0.1, collection="ilp-test", db="Topology_Data",
                                                      _id=0, emphasis=0, node_file_dir="C:/ucl_repo_GL/core-network-simulations/network-upgrade-case-study/simulations/scaling/grbnodes0",
                                                      solution_file_dir="C:/ucl_repo_GL/core-network-simulations/network-upgrade-case-study/simulations/scaling/grbnodes0/{}",
                                                      c_type="C",
                                                      verbose=0,
                                                      mip_gap=0.5,
                                                      snr_profile=None,
                                                      min_thr=None,
                                                      blocking_rate=0.9):
        """
        Method to maximise the uniform bandiwidth that is able to be routed.

        :param e:       Argument for find k-shortest paths + len(e) paths - int
        :solver_name:   Solver to use to solve the ILP problem  - string
        :return:        Objective value
        :rtype:         float
        """
        import mip.model as mip
        import mip as MIP
        # print(_id)
        # Find k shortest paths for the graph given e
        k_SP = Tools.get_k_shortest_paths_MNH(self.graph, e=e, k=k, weighted='weight')

        # Add estimate of worst case SNR for every path found (full occupation)
        pl = PhysicalLayer(self.graph,self.channels, self.channel_bandwidth)
        pl.add_wavelengths_full_occupation(channels_full=self.channels)
        pl.add_uniform_launch_power_to_links(self.channels)
        pl.add_non_linear_NSR_to_links(channels_full=self.channels,
                                       channel_bandwidth=self.channel_bandwidth)
        unique_paths = Tools.get_shortest_dijikstra_all(self.graph)
        if shortest_paths_only:
            SNR_list = pl.get_SNR_shortest_path_node_pair(self.channels, unique_paths)
        else:
            # SNR_list = pl.get_SNR_k_SP(self.channels, k_SP)
            SNR_list = self.create_snr_list(k_SP, snr_profile)

        W = self.channels                       # number of wavelengths
        K = len(k_SP)                           # number of node pairs
        E = len(list(self.graph.edges()))       # number of edges
        edges = list(self.graph.edges)          # list of edges

        # ILP object model
        ILP = mip.Model('ILP', solver_name=solver_name)
        ILP.solver.set_dbl_param("NodeFileStart", node_file_start)
        # ILP.solver._model.setParam("NodeFileDir", "/scratch/datasets/gurobi/nodefiles")
        # gurobi.setParam("NodeFileStart", node_file_start)
        def set_str_param(param: str, value: str):
            MIP.gurobi.ffi.cdef("""int GRBsetstrparam(GRBenv *env, const char *paramname, const char *value); """,
                                override=True)

            # print(MIP.gurobi.grblib)
            GRBsetstrparam = MIP.gurobi.grblib.GRBsetstrparam
            env = MIP.gurobi.GRBgetenv(ILP.solver._model)
            # error = GRBsetdblparam(env, param.encode("utf-8"), float(value))
            error = GRBsetstrparam(env, param.encode("utf-8"), value.encode("utf-8"))
            if error != 0:
                raise MIP.gurobi.ParameterNotAvailable(
                    "Error setting gurobi double param {}  to {}".format(param, value)
                )
        if node_file_dir is not None:
            set_str_param("NodeFileDir", node_file_dir)
        if solution_file_dir is not None:
            set_str_param("SolFiles", solution_file_dir.format(_id))


        ILP.verbose = verbose
        ILP.threads = threads
        ILP.max_mip_gap=mip_gap

        # Variables
        delta_i = [[[1 if (edges[_e] in Tools.nodes_to_edges(k_SP[i][1][k]) or (edges[_e][1], edges[_e][0]) in
                           Tools.nodes_to_edges(k_SP[i][1][k])) else 0 for
                        _e in range(E)] for k in range(len(k_SP[i][1]))] for i in range(
                        len(k_SP))]

        delta = [[[ILP.add_var(var_type="B", name='rwa-w-{}-k-{}-z-{}'.format(w,p,k)) for w in range(W)] for p in range(
            len(k_SP[k][1]))] for k in range(K)]

        ######################

        # def callback( p_model: CData, where: int) -> int:
        #     if where == gurobi.Callback.MIPSOL:
        #         delta_x=[[[0 for w in range(W)] for p in range(len(k_SP[k][1]))] for k in range(K)]
        #         for k in range(K):
        #             for p in range(len(k_SP[k][1])):
        #                 for w in range(W):
        #                     delta_x[k][p][w] = ILP.solver.var_get_x(delta[k][p][w])
        #         rwa = self.convert_delta_to_rwa_assignment(delta_x, k_SP, W)
        #         rwa = ntTools.write_database_dict(rwa)
        #         Database.update_data_with_id(db, collection, _id, newvals={"$set":{"ILP intermediate rwa":rwa}})
        # MIP.gurobi.GRBsetcallbackfunc(ILP.solver._model, *callback, ffi.NULL)
        ################

        if T==0:
            assert (len(self.graph)*(len(self.graph)-1))/2 == len(k_SP)
            T = [1/(len(self.graph)*(len(self.graph)-1)) for k in range(len(k_SP))]
        if shortest_paths_only:
            C = [[float(self.channel_bandwidth * np.log2(1 + SNR_list[i][2])) for k in range(
                len(k_SP[i][1]))] for i in range(len(SNR_list))]
        else:
            # C = [[float(self.channel_bandwidth*np.log2(1+SNR_list[i][1][k])) for k in range(
            #                     len(SNR_list[i][1]))] for i in range(len(SNR_list))]
            C = []
            for i in range(len(SNR_list)):
                C_temp = []
                for k in range(len(SNR_list[i][1])):
                    C_temp_temp = []
                    for kk in SNR_list[i][1][k]:
                        C_temp_temp.append(2*self.channel_bandwidth*np.log2(1+kk))
                    C_temp.append(C_temp_temp)
                C.append(C_temp)

        for z, (s, d) in enumerate(k_SP):
            for k, path in enumerate((s, d)[1]):
                for w in range(W):
                    snr_val_target = self.get_snr(path, snr_profile[w])
                    ILP.add_constr(delta[z][k][w] * snr_val_target >= min_thr * delta[z][k][w])

        c = ILP.add_var(var_type=c_type)
        # assert type(delta) is not None
        # assert type(delta_i) is not None
        # assert type(k_SP) is not None
        # print("k_SP: {}".format(type(k_SP)))
        # print("delta: {}".format(type(delta)))
        # print("delta_i: {}".format(type(delta_i)))
        # print("C_i: {}".format(type(C)))
        # print("T_i: {}".format(type(T)))
        #Constraint 1
        for _e in range(E):
            for w in range(W):
                ILP.add_constr(mip.xsum(delta[i][k][w]*delta_i[i][k][_e] for i in range(
                    len(k_SP)) for k in range(len(k_SP[i][1])))  <= 1)

        # Constraint 2

        # for i, (s,d) in enumerate(k_SP):
        for i in range(len(k_SP)):
            # ILP.add_constr(mip.xsum(delta[i][k][w] * C[i][k][w] - c*T[i] for k in range(
            #                                 len(k_SP[i][1])) for w in range(W)) >= 0)
            ILP.add_constr(mip.xsum(delta[i][k][w] for k in range(len(k_SP[i][1])) for w in range(W)) <= T[i])
            # ILP.add_constr(mip.xsum(delta[i][k][w] for k in range(len(k_SP[i][1])) for w in range(W)) == T_c[(s,d)[0][0]-1][(s,d)[0][1]-1])
        if capacity_constraint:
            print("CAPACITY CONSTRAINT ACTIVE")
            for i in range(len(k_SP)):
                ILP.add_constr(mip.xsum(delta[i][k][w] * C[i][k][w] - c*T[i] for k in range(
                                                len(k_SP[i][1])) for w in range(W)) <= max(C[i]))
        # Constraint 3
        # ILP.add_constr(c >= 0)
        # Constraint 4
        # demands_blocked = ILP.add_var(name='demands_blocked', var_type="I", lb=0)
        # total_demands = mip.xsum(
        #     delta[i][k][w] for i in range(len(k_SP)) for k in range(len(k_SP[i][1])) for w in range(W))
        # # ILP.add_constr(demands_blocked <= blocking_rate * total_demands)
        # ILP.add_constr(total_demands >= 5000)


        # if blocking_rate != 0:
        #     # ILP.add_constr(mip.xsum(delta[i][k][w] * C[i][k][w] - c*T[i] for k in range(
        #     #                                 len(k_SP[i][1])) for w in range(W)) -
        #     #                mip.xsum(delta[z][k][w] for k, path in enumerate((s,d)[1])
        #     #                         for z, (s,d) in enumerate(k_SP) for w in range(W))
        #     #                <= blocking_rate * mip.xsum(delta[i][k][w] * C[i][k][w] - c*T[i] for k in range(
        #     #                                 len(k_SP[i][1])) for w in range(W)))
        #     ILP.add_constr(mip.xsum(c * T[z] for z in range(len(k_SP))) - mip.xsum(delta[z][k][w] * C[z][k][w] for k, path in enumerate((s, d)[1]) for z, (s, d) in enumerate(k_SP) for w in range(W))
        #                    <= blocking_rate * mip.xsum(c * T[z] for z in range(len(k_SP))))


        #Objective
        # ILP.objective = c
        ILP.objective = mip.xsum(delta[i][k][w] * C[i][k][w] for i in range(len(k_SP))
                                 for k in range(len(k_SP[i][1])) for w in range(W))
        ILP.sense = "MAX"


        #Optimise
        ILP.emphasis = emphasis

        status = ILP.optimize(max_seconds=max_time)
        print("status: {}".format(status.value))
        # print("status: {}".format(status(0)))
        # print("status: {}".format(status(4)))
        # print("status: {}".format(str(status)))

        if ILP.num_solutions:
            print("objective values: {}".format(ILP.objective_values))
        for i in range(len(k_SP)):
            # print("achieved value: {}".format(
            a = sum([delta[i][k][w].x * C[i][k][w] - ILP.objective_values[0] * T[i] for k in range(len(k_SP[i][1]))for w in range(W)])
            #          for w in range(W)])))
            # if a <=0:
            #     print(a)
            assert a >= -0.1

        rwa_assignment = self.convert_delta_to_rwa_assignment(delta, k_SP, W)
        data = {"rwa":rwa_assignment,
                "objective":ILP.objective_values[0],
                "status":status,
                "gap":ILP.gap}
        return data

    def maximise_uniform_bandwidth_demand2_wavelength_new(self, T_c = None, e=1, k=5,
                                                      solver_name="GRB", max_time=1000, T=0,
                                                      shortest_paths_only=False, capacity_constraint=False,
                                                      threads=4, node_file_start=0.1, collection="ilp-test",
                                                      db="Topology_Data",
                                                      _id=0, emphasis=0,
                                                      node_file_dir="C:/ucl_repo_GL/core-network-simulations/network-upgrade-case-study/simulations/scaling/grbnodes0",
                                                      solution_file_dir="C:/ucl_repo_GL/core-network-simulations/network-upgrade-case-study/simulations/scaling/grbnodes0/{}",
                                                      c_type="C",
                                                      verbose=0,
                                                      mip_gap=0.5,
                                                      snr_profile=None,
                                                      min_thr=None,
                                                      blocking_rate=0.5,
                                                          max_gap=1e-4, max_solutions=100):
        try:
            import mip.model as mip
            import mip as MIP
            # Find k shortest paths for the graph given e
            k_SP_double = Tools.get_k_shortest_paths_MNH(self.graph, e=e, k=k, data_dict=True, weighted='weight')

            k_SP = {}
            for i in range(1, len(self.graph) + 1):
                for j in range(1, len(self.graph) + 1):
                    if i == j:
                        pass
                    elif i < j:
                        pass
                    else:
                        k_SP[(i, j)] = k_SP_double[(i, j)]
            for z in k_SP:
                for path in (k_SP[z]):
                    for s, d in Tools.nodes_to_edges(path):
                        if (s, d) not in self.graph.edges and (d, s) not in self.graph.edges:
                            print("path not valid")
                        assert (s, d) in self.graph.edges or (d, s) in self.graph.edges


            W = self.channels  # number of wavelengths
            K = len(k_SP.keys())  # number of node pairs
            E = len(list(self.graph.edges()))  # number of edges
            edges = list(self.graph.edges)  # list of edges

            # ILP object model
            ILP = mip.Model('ILP', solver_name=solver_name)
            ILP.verbose = 0
            ILP.threads = threads
            ILP.solver.set_dbl_param("NodeFileStart", node_file_start)

            # ILP.solver._model.setParam("NodeFileDir", "/scratch/datasets/gurobi/nodefiles")
            # gurobi.setParam("NodeFileStart", node_file_start)
            def set_str_param(param: str, value: str):
                MIP.gurobi.ffi.cdef("""int GRBsetstrparam(GRBenv *env, const char *paramname, const char *value); """,
                                    override=True)

                # print(MIP.gurobi.grblib)
                GRBsetstrparam = MIP.gurobi.grblib.GRBsetstrparam
                env = MIP.gurobi.GRBgetenv(ILP.solver._model)
                # error = GRBsetdblparam(env, param.encode("utf-8"), float(value))
                error = GRBsetstrparam(env, param.encode("utf-8"), value.encode("utf-8"))
                if error != 0:
                    raise MIP.gurobi.ParameterNotAvailable(
                        "Error setting gurobi double param {}  to {}".format(param, value)
                    )

            if node_file_dir != None:
                set_str_param("NodeFileDir", node_file_dir)
            # set_str_param("SolFiles", "/scratch/datasets/gurobi/solutions/{}".format(_id))

            # Variables
            delta = [[[ILP.add_var(var_type="B") for w in range(W)] for k in range(len(k_SP[z]))] for z in k_SP.keys()]

            delta_i = [[[1 if ((edges[_e][0], edges[_e][1]) in Tools.nodes_to_edges(k_SP[sd][k]) or (
                edges[_e][1], edges[_e][0]) in Tools.nodes_to_edges(k_SP[sd][k]))
                         else 0 for _e in range(E)] for k in range(len(k_SP[sd]))] for sd in k_SP.keys()]

            SNR_list = self.create_snr_list2(k_SP, snr_profile)
            C = []
            for z in enumerate(SNR_list.keys()):
                C_temp = []
                for k, snr_vals in enumerate(SNR_list[z[1]]):
                    C_temp_temp = []
                    for w, val in enumerate(snr_vals):
                        C_temp_temp.append(2 * self.channel_bandwidth * np.log2(1 + val))
                    C_temp.append(C_temp_temp)
                C.append(C_temp)

            for z, (s, d) in enumerate(k_SP.keys()):
                for k, path in enumerate(k_SP[(s, d)]):
                    for w in range(W):
                        snr_val_target = self.get_snr(path, snr_profile[w])
                        ILP.add_constr(delta[z][k][w] * snr_val_target >= min_thr * delta[z][k][w])



            M = ILP.add_var(var_type="I")

            # Constraint 1
            for _e in range(E):
                for w in range(W):
                    ILP.add_constr(mip.xsum(delta[z][k][w] * delta_i[z][k][_e] for z, (s, d) in enumerate(
                        k_SP.keys()) for k, path in enumerate(k_SP[(s, d)])) <= 1)

            # Constraint 2 - Replace ceiling function with +0.9999
            if blocking_rate != 0:
                t_c_np = np.asarray(T_c)
                edge_wave_dict = {edge: [0 for w in range(W)] for edge in self.graph.edges}
                edge_wave_dict_reverese = {(d, s): [0 for w in range(W)] for (s, d) in self.graph.edges}
                edge_wave_dict = {**edge_wave_dict, **edge_wave_dict_reverese}
                # print("operating on blocking: {}".format(blocking_rate))
                for i, (s, d) in enumerate(k_SP.keys()):
                    # ILP.add_constr(mip.xsum(delta[i][k][w] for k in range(
                    #     len(k_SP[(s, d)])) for w in range(W)) >= M * T_c[s - 1][d - 1], "M1")
                    ILP.add_constr(mip.xsum(delta[i][k][w] for k in range(
                        len(k_SP[(s, d)])) for w in range(W)) <= M * T_c[s - 1][d - 1], "M1")


                ILP.add_constr(
                    mip.xsum(M * T_c[s - 1][d - 1] for z, (s, d) in enumerate(k_SP.keys())) - mip.xsum(
                        delta[z][k][w] for z, (s, d) in enumerate(k_SP.keys()) for k, path in enumerate(k_SP[(s, d)])
                        for w in range(W)) <= blocking_rate * mip.xsum(
                        M * T_c[s - 1][d - 1] for z, (s, d) in enumerate(k_SP.keys())))

                # print("set blocking constraint")
            else:
                for z, (s, d) in enumerate(k_SP.keys()):
                    ILP.add_constr(
                        mip.xsum(delta[z][k][w] for k, path in enumerate(k_SP[(s, d)]) for w in range(W)) <= M *
                        T_c[s - 1][
                            d - 1] + 0.9999)
                for i in range(len(k_SP)):
                    ILP.add_constr(
                        mip.xsum(delta[i][k][w] for k, path in enumerate(k_SP[(s, d)]) for w in range(W)) >= M *
                        T_c[s - 1][
                            d - 1])

            # Constraint 3
            ILP.add_constr(M >= 0)

            # Objective
            ILP.objective = mip.maximize(mip.xsum(
                delta[z][k][w] * C[z][k][w] for z, (s, d) in enumerate(k_SP.keys()) for k, path in enumerate(k_SP[(s, d)]) for w in
                range(W)))
            ILP.sense = "MAX"

            # Optimise
            ILP.emphasis = emphasis
            ILP.max_solutions = max_solutions
            ILP.max_mip_gap = max_gap
            # print("optimising 1...single fibre")
            status = ILP.optimize(max_seconds=max_time)
            # print("finished optimisation 1...")


            print("objective: {}".format(ILP.objective_values))
            rwa_assignment = self.convert_delta_to_rwa_assignment(delta, k_SP, W, dict_data=True)
            traffic_allocated = np.zeros((14, 14))
            for wave in rwa_assignment:
                for path in rwa_assignment[wave]:
                    source = path[0] - 1
                    dest = path[-1] - 1
                    traffic_allocated[source, dest] += 1
                    traffic_allocated[dest, source] += 1
                    for (s, d) in Tools.nodes_to_edges(path):
                        edge_wave_dict[(s, d)][wave] = 1
                        edge_wave_dict[(d, s)][wave] = 1
            connections_requested = t_c_np * M.x
            connections_blocked = connections_requested - traffic_allocated
            blocked_lower_bound = blocking_rate * t_c_np * M.x

            connections_assigned = sum(
                [1 for wavelength in rwa_assignment.keys() for path in rwa_assignment[wavelength]])

            rwa_assignment = self.convert_delta_to_rwa_assignment(delta, k_SP, W, dict_data=True)

            connections_assigned = sum(
                [1 for wavelength in rwa_assignment.keys() for path in rwa_assignment[wavelength]])
            # connections_demanded = sum([ILP.objective_values[0] * T_c[i] for i in range(len(k_SP))])

            # print("connections assigned: {}".format(connections_assigned))
            # print("connections_demanded: {}".format(connections_demanded))

            data = {"rwa": rwa_assignment,
                    "objective": ILP.objective_values[0],
                    "status": status,
                    "gap": ILP.gap,
                    "connections assigned": connections_assigned,
                    "blocked lower bound": blocked_lower_bound.sum(),
                    "connections blocked": connections_blocked.sum(),
                    "connections requested": connections_requested.sum(),
                    "M": M.x}
            return data
        except Exception as err:
            print(err)
            traceback.print_exc()

    def convert_delta_to_rwa_assignment_mcf(self, delta, k_SP, W, numeric_delta=False):
        if not numeric_delta:
            delta_int = [
                [[delta[i][k][w].x for w in range(W)] for k in
                 range(len(k_SP[(s,d)]))]
                for i, (s,d) in enumerate(k_SP.keys())]
        else: delta_int =delta
        rwa_assignment = {w: [] for w in range(W)}
        for i, (s,d) in enumerate(k_SP.keys()):
            for k in range(len(k_SP[(s,d)])):
                for w in range(W):
                    if delta_int[i][k][w] == 1:
                        # print(k_SP[(s,d)][k])
                        path = [(so,de, c) for so,de,c in k_SP[(s,d)][k]]
                        rwa_assignment[w].append(path)

        return rwa_assignment

    def convert_delta_to_rwa_assignment(self, delta, k_SP, W, numeric_delta=False, dict_data=False):
        if not dict_data:
            if not numeric_delta:
                delta_int = [
                    [[delta[i][k][w].x for w in range(W)] for k in
                     range(len(k_SP[i][1]))]
                    for i in range(len(k_SP))]
            else: delta_int =delta
            rwa_assignment = {w: [] for w in range(W)}
            for i in range(len(k_SP)):
                for k in range(len(k_SP[i][1])):
                    for w in range(W):
                        if delta_int[i][k][w] == 1:
                            rwa_assignment[w].append(k_SP[i][1][k])
        elif dict_data:
            if not numeric_delta:
                delta_int = [
                    [[delta[z][k][w].x for w in range(W)] for k, path in
                     enumerate(k_SP[(s,d)])] for z, (s,d) in enumerate(k_SP.keys())]
            else: delta_int =delta
            rwa_assignment = {w: [] for w in range(W)}
            for z, (s,d) in enumerate(k_SP.keys()):
                for k, path in enumerate(k_SP[(s,d)]):
                    for w in range(W):
                        if delta_int[z][k][w] == 1:
                            rwa_assignment[w].append(k_SP[(s,d)][k])

        return rwa_assignment


    def static_ILP(self, max_time=600, min_wave=False, max_D=False, solver_name="GRB", e=1, k=5,
                   threads=10, node_file_start=0.1, node_file_dir="/scratch/datasets/gurobi/nodefiles"):
        """
        This method implements a static ILP solution for the k-shortest equal cost paths in a optical transport network.
        Make sure to call k-shortest paths (MNH or SNR) to get the k-shortest paths before
        calling this method.
        :return: Nothing, assigns a global RWA to wavelengths and lightpaths variables.
        :rtype: None
        """
        #from mip.model import *

        #k_SP = Tools.
        k_SP = Tools.get_k_shortest_paths_MNH(self.graph, e=e, k=k)
        # k_shortest_paths_only = []
        # for path in self.equal_cost_paths:
        #     # print(path[1])
        #     k_shortest_paths_only += path[1]
        import mip.model as mip
        import mip as MIP
        W = self.channels
        # print("")
        K = len(k_SP)
        # Z = int((len(self.graph.nodes()) * (len(self.graph.nodes()) - 1)) / 2)  # (N*(N-1))/2
        # Z = len(k_SP)
        E = len(list(self.graph.edges()))
        edges = list(self.graph.edges)

        # Create Model
        if solver_name == "GRB" or solver_name == "CBC":
            ILP = mip.Model('ILP', solver_name=solver_name)
            ILP.verbose = 0
            ILP.threads = threads
            ILP.solver.set_dbl_param("NodeFileStart", node_file_start)

            # ILP.solver._model.setParam("NodeFileDir", "/scratch/datasets/gurobi/nodefiles")
            # gurobi.setParam("NodeFileStart", node_file_start)
            def set_str_param(param: str, value: str):
                MIP.gurobi.ffi.cdef("""int GRBsetstrparam(GRBenv *env, const char *paramname, const char *value); """,
                                    override=True)

                print(MIP.gurobi.grblib)
                GRBsetstrparam = MIP.gurobi.grblib.GRBsetstrparam
                env = MIP.gurobi.GRBgetenv(ILP.solver._model)
                # error = GRBsetdblparam(env, param.encode("utf-8"), float(value))
                error = GRBsetstrparam(env, param.encode("utf-8"), value.encode("utf-8"))
                if error != 0:
                    raise MIP.gurobi.ParameterNotAvailable(
                        "Error setting gurobi double param {}  to {}".format(param, value)
                    )

            set_str_param("NodeFileDir", node_file_dir)
            if min_wave:
                # Variables
                # print(k_SP)
                # delta = [[[ILP.add_var(var_type="BINARY") for w in range(W)] for k in range(len(z[1]))] for z in
                #          k_SP]
                delta = [[[ILP.add_var(var_type="B") for w in range(W)] for p in range(
                    len(k_SP[k][1]))] for k in range(K)]
                # print(np.shape(delta[1]))
                u_w = [ILP.add_var(var_type="B") for w in range(W)]
                I = [[[1 if (edges[e] in Tools.nodes_to_edges(k_SP[i][1][k]) or (edges[e][1], edges[e][0]) in
                                   Tools.nodes_to_edges(k_SP[i][1][k])) else 0 for
                             e in range(E)] for k in range(len(k_SP[i][1]))] for i in range(
                    len(k_SP))]
                delta_int = [
                    [[delta[z][k][w].obj for w in range(W)] for k in range(0, len(k_SP[z][1]))]
                    for z in
                    range(len(k_SP))]
                # print(delta_int)
                ILP.objective = mip.minimize(mip.xsum(u_w[w] for w in range(W)))

                # constraint 1:
                for z in range(K):
                    ILP += mip.xsum(
                        delta[z][k][w] for w in range(0, W) for k in range(0, len(k_SP[z][1]))) == 1

                # constraint 2:
                for z in range(K):
                    for k in range(0, len(k_SP[z][1])):
                        for w in range(W):
                            ILP += u_w[w] >= delta[z][k][w]
                            ILP += u_w[w] <= 1
                # constraint 3:
                for z in range(K):
                    for k in range(0, len(k_SP[z][1])):
                        for w in range(W):
                            ILP += delta[z][k][w] >= 0

                # constraint 4:
                for j in range(E):
                    for w in range(W):
                        ILP += mip.xsum(delta[z][k][w] * I[z][k][j] for z in range(K) for k in
                                    range(0, len(k_SP[z][1]))) <= 1
                for w in range(W):
                    ILP += (u_w[w] >= 0)

                status = ILP.optimize(max_seconds=max_time)
                if ILP.num_solutions >= 1:
                    delta_int = [
                        [[delta[z][k][w].x for w in range(W)] for k in range(0, len(k_SP[z][1]))]
                        for z in range(len(k_SP))]
                    # print("equal cost paths: {}".format(k_SP))
                    # print("I: {}".format(I))
                    # print("delta: {}".format(delta_int))
                    u_w_int = [u_w[w].x for w in range(W)]
                    # print("u_w: {}".format(u_w_int))
                    # print("N_lambda: {}".format(ILP.objective_values))
                    ILP_sum_1 = [sum(
                        [sum([delta[z][k][w].obj for w in range(0, W)]) for k in
                         range(0, len(k_SP[z][1]))])
                        for z in range(0, len(k_SP))]
                    # print(ILP_sum_1)
                    self.wavelengths = {w: [] for w in range(W)}
                    for z in range(len(k_SP)):
                        for k in range(len(k_SP[z][1])):
                            for w in range(W):
                                if delta_int[z][k][w] == 1:
                                    self.wavelengths[w].append(k_SP[z][1][k])
                    # print("wavelengths: {}".format(self.wavelengths))
                    self.wavelength_max = 0
                    for key in self.wavelengths.keys():
                        if self.wavelengths[key]:
                            self.wavelength_max += 1
                    self.N_lambda = ILP.objective_values[0]
                    print("objective value: {}".format(ILP.objective_values[0]))
                    data = {"rwa": self.wavelengths,
                            "objective": ILP.objective_values[0],
                            "status": status,
                            "gap": ILP.gap}
                    return data
                else:
                    return None, None
            elif max_D:
                D = math.floor(156 / self.m_cut) + 50
                # D=100
                delta = [
                    [[[ILP.add_var(var_type="B") for w in range(W)] for k in range(len(self.equal_cost_paths[z][1]))]
                     for
                     z in range(
                        len(self.equal_cost_paths))] for d in range(D)]
                D_i = [ILP.add_var(var_type="B") for d in range(D)]
                I = self.get_I()
                ILP.objective = mip.maximize(mip.xsum(D_i[d] for d in range(D)))
                for d in range(D):
                    for z in range(len(self.equal_cost_paths)):
                        ILP += mip.xsum(
                            delta[d][z][k][w] for w in range(W) for k in range(len(self.equal_cost_paths[z][1]))) <= 1
                for d in range(D):
                    ILP += D_i[d] >= 0
                # constraint 1
                for d in range(D):
                    ILP += mip.xsum(
                        delta[d][z][k][w] for w in range(W) for z in
                        range(len(self.equal_cost_paths)) for k in range(len(self.equal_cost_paths[z][1]))) == len(
                        self.equal_cost_paths) * D_i[d]
                # constraint 2

                for d in range(D):
                    for z in range(len(self.equal_cost_paths)):
                        ILP += mip.xsum(
                            delta[d][z][k][w] for w in range(W) for k in range(len(self.equal_cost_paths[z][1]))) == \
                               D_i[d]
                # constraint 3
                for d in range(D):
                    for z in range(len(self.equal_cost_paths)):
                        for k in range(len(self.equal_cost_paths[z][1])):
                            for w in range(W):
                                ILP += delta[d][z][k][w] >= 0
                # constraint 4
                for w in range(W):
                    for j in range(E):
                        ILP += mip.xsum(delta[d][z][k][w] * I[z][k][j] for z in
                                    range(len(self.equal_cost_paths)) for k in range(len(self.equal_cost_paths[z][1]))
                                    for d
                                    in range(D)) <= 1

                for d in range(D):
                    ILP += D_i[d] <= 1
                    ILP += D_i[d] >= 0
                # ILP.emphasis = 1
                ILP.optimize()
                print("N_lambda: {}".format(ILP.objective_values))
                D_i_vales = [D_i[d].x for d in range(D)]
                print(D_i_vales)
                delta_values = [
                    [[[delta[d][z][k][w].x for w in range(W)] for k in range(len(self.equal_cost_paths[z][1]))] for z in
                     range(len(self.equal_cost_paths))] for d in range(D)]
                self.wavelengths = {w: [] for w in range(W)}
                print(self.wavelengths)
                for d in range(D):
                    for z in range(len(self.equal_cost_paths)):
                        for k in range(len(self.equal_cost_paths[z][1])):
                            for w in range(W):
                                if delta_values[d][z][k][w] == 1:
                                    self.wavelengths[w].append(self.equal_cost_paths[z][1][k])
                self.wavelength_max = list(self.wavelengths.keys())[-1]
                self.N_lambda = ILP.objective_values[0]

                print("wavelengths: {}".format(self.wavelengths))
        elif solver_name == "CPLEX":
            import docplex.mp.model as dp
            ILP = dp.Model()
            D = math.floor(156 / self.m_cut) + 10
            delta = [
                [[[ILP.binary_var() for w in range(W)] for k in range(len(self.equal_cost_paths[z][1]))] for
                 z in range(
                    len(self.equal_cost_paths))] for d in range(D)]
            D_i = [ILP.binary_var() for d in range(D)]
            I = self.get_I()
            ILP.minimize(ILP.sum(D_i[d] for d in range(D)))
            for d in range(D):
                for z in range(len(self.equal_cost_paths)):
                    ILP.add_constraint(ILP.sum(
                        delta[d][z][k][w] for w in range(W) for k in range(len(self.equal_cost_paths[z][1]))) <= 1)

            for d in range(D):
                ILP.add_constraint(D_i[d] >= 0)

            # constraint 1
            for d in range(D):
                ILP.add_constraint(ILP.sum(delta[d][z][k][w] for w in range(W) for z in
                                           range(len(self.equal_cost_paths)) for k in
                                           range(len(self.equal_cost_paths[z][1]))) == len(
                    self.equal_cost_paths) * D_i[d])
            # constraint 2

            for d in range(D):
                for z in range(len(self.equal_cost_paths)):
                    ILP.add_constraint(
                        ILP.sum(delta[d][z][k][w] for w in range(W) for k in range(len(self.equal_cost_paths[z][1]))) == \
                        D_i[d])
            # constraint 3
            for d in range(D):
                for z in range(len(self.equal_cost_paths)):
                    for k in range(len(self.equal_cost_paths[z][1])):
                        for w in range(W):
                            ILP.add_constraint(delta[d][z][k][w] >= 0)
            # constraint 4
            for w in range(W):
                for j in range(E):
                    ILP.add_constraint(ILP.sum(delta[d][z][k][w] * I[z][k][j] for z in
                                               range(len(self.equal_cost_paths)) for k in
                                               range(len(self.equal_cost_paths[z][1])) for d
                                               in range(D)) <= 1)

            for d in range(D):
                ILP.add_constraint(D_i[d] <= 1)
                ILP.add_constraint(D_i[d] >= 0)
            solution = ILP.solve()
            solution.print_information()
