

@ray.remote
class GraphProperties():
    @staticmethod
    def update_capacity_from_rwa_assignment(graph_data, collection_name):
        ind = 0
        for graph, _id in tqdm(zip(graph_data["topology data"].to_list(), graph_data["_id"].to_list())):
            try:
                graph = nt.Tools.read_database_topology(graph)
                new_rwa = {}
                for key in graph_data["ILP capacity RWA assignment"].to_list()[ind]:
                    new_rwa[ast.literal_eval(key)] = graph_data["ILP capacity RWA assignment"].to_list()[ind][key]

                network = nt.Network.OpticalNetwork(graph, channel_bandwidth=16e9)
                network.physical_layer.add_uniform_launch_power_to_links(network.channels)
                network.physical_layer.add_wavelengths_to_links(new_rwa)
                network.physical_layer.add_non_linear_NSR_to_links()
                max_capacity = network.physical_layer.get_lightpath_capacities_PLI(new_rwa)
                # print(max_capacity)
                node_pair_capacities = {str(key): value for key, value in max_capacity[2].items()}
                nt.Database.update_data_with_id("Topology_Data", collection_name, _id,
                                                {"$set": {"ILP Capacity": max_capacity[0],
                                                          "ILP node pair capacities":node_pair_capacities}})
                ind += 1
            except:
                print("failed - pass")
                pass

    @staticmethod
    def update_Dmax_value(graph, collection, wavelength_num):
        """
        Method to update the Dmax value (the number of uniform traffic set which the network can accommodate) of a graph.
        :param graph:       (graph, _id) tuple from a graph list to then update in a collection. - tuple
        :param collection:  Collection to update values in - string
        :param wavelength_num: Number of wavlength on each link
        :return: None
        """
        Dmax_value = np.floor(wavelength_num*nt.Tools.get_h_brute_force(graph[0]))
        nt.Database.update_data_with_id("Topology_Data", collection, graph[1],{"$set": {"Dmax value": Dmax_value}})

    @staticmethod
    def update_limiting_cut_value(graph, collection):
        """
        Method to update the limiting cut value (ceil(1/h)) of a graph.
        :param graph:       (graph, _id) tuple from a graph list to then update in a collection. - tuple
        :param collection:  Collection to update values in - string
        :return: None
        """
        limiting_cut_value = nt.Tools.get_limiting_cut(graph[0])[3]
        nt.Database.update_data_with_id("Topology_Data", collection, graph[1],{"$set": {"Limiting cut value": limiting_cut_value}})

    @staticmethod
    def update_shortest_path_cost(graph, collection):
        """
        Method to update the average and variance of shortest paths costs of a graph.
        :param graph:       (graph, _id) tuple from a graph list to then update in a collection. - tuple
        :param collection:  Collection to update values in - string
        :return: None
        """
        shortest_path = nt.Routing.get_shortest_dijikstra_all(graph[0])
        sp_cost = []
        for path in shortest_path:
            path_cost = 0
            for i in range(len(path[2])-1):
                path_cost += graph[0][path[2][i]][path[2][i+1]]["weight"]
            sp_cost.append(path_cost)
        average_sp_cost = np.mean(sp_cost)
        variance_sp_cost = np.var(sp_cost)
        nt.Database.update_data_with_id("Topology_Data", collection, graph[1],{"$set": {"average_sp_cost": average_sp_cost}})
        nt.Database.update_data_with_id("Topology_Data", collection, graph[1],{"$set": {"variance_sp_cost": variance_sp_cost}})

    @staticmethod
    def update_k_shortest_path_cost(graph, collection, k):
        """
        Method to update the average and variance of k shortest paths costs of a graph.
        :param graph:       (graph, _id) tuple from a graph list to then update in a collection. - tuple
        :param collection:  Collection to update values in - string
        :param k: number of k
        :return: None
        """
        ksp = nt.Routing.Tools.get_k_shortest_paths_MNH(graph[0], k=10 ,weighted=True)
        ksp_cost = []
        for paths in ksp:
            for path in paths[1]:
                path_cost = 0
                for i in range(len(path)-1):
                    path_cost += graph[0][path[i]][path[i+1]]["weight"]
                ksp_cost.append(path_cost)
        average_ksp_cost = np.mean(ksp_cost)
        variance_ksp_cost = np.var(ksp_cost)
        nt.Database.update_data_with_id("Topology_Data", collection, graph[1],{"$set": {"average_ksp_cost": average_ksp_cost}})
        nt.Database.update_data_with_id("Topology_Data", collection, graph[1],{"$set": {"variance_ksp_cost": variance_ksp_cost}})

    @staticmethod
    def weighted_spectral_density(graph, N, bins, _range=(0.0, 2.0)):
        L = nx.normalized_laplacian_matrix(graph)
        e = np.real(np.linalg.eigvals(L.A))
        e = e[np.where(e>1e-8)]
        frequency, edges = np.histogram(e, range=_range, bins=bins, density=False)
        #print(frequency.sum())
        #print(edges)

        frequency = [frequency[i]/frequency.sum() for i in range(len(frequency))]
       #print(frequency)
        wsd_list = []
        for ind, elem in enumerate(frequency):
            #print(edges[ind+1])
            wsd = np.asarray([(1-edges[ind+1])**N*elem])
            #print(wsd)
            wsd_list.append(wsd[0])
        return wsd_list

    @staticmethod
    def update_weighted_spectrum_distribution(graph, collection,N,bins):
        """
        Method to update the weighted graph spectrum (eignvalues of the normalized Laplacian) of a graph.
        :param graph:       (graph, _id) tuple from a graph list to then update in a collection. - tuple
        :param collection:  Collection to update values in - string
        :return: None
        """
        WSD = nt.Data.GraphProperties.weighted_spectral_density(graph[0],N,bins)
        key = [str(x) for x in range(1,bins+1)]
        WSD_dict = dict(zip(key,WSD))
        nt.Database.update_data_with_id("Topology_Data", collection, graph[1],{"$set": {"Weighted Spectrum Distribution": WSD_dict}})

    @staticmethod
    def update_graph_spectrum(graph, collection):
        """
        Method to update the graph spectrum (eignvalues of the normalized Laplacian) of a graph.
        :param graph:       (graph, _id) tuple from a graph list to then update in a collection. - tuple
        :param collection:  Collection to update values in - string
        :return: None
        """
        L = np.asmatrix((nx.normalized_laplacian_matrix(graph[0]).toarray()))
        eig =np.linalg.eig(L)[0]
        eig_sorted = sorted(np.real(eig), key=float)
        key = [str(x) for x in range(1,len(eig)+1)]
        eignvalue = dict(zip(key,eig_sorted))
        nt.Database.update_data_with_id("Topology_Data", collection, graph[1],{"$set": {"Graph Spectrum": eignvalue}})

    @staticmethod
    def update_throughput_non_uniform(graph, collection,demand):
        """
        Method to update the throughput under arbitrary demand matrix of a graph.
        :param graph:       (graph, _id) tuple from a graph list to then update in a collection. - tuple
        :param collection:  Collection to update values in - string
        :return: None
        """
        T_non_uniform = get_max_throughput_non_uniform(graph[0], demand, channel_spacing = 32e9, B_ch = 156)
        nt.Database.update_data_with_id("Topology_Data", collection, graph[1],{"$set": {"throughput_non_uniform": T_non_uniform}})

    @staticmethod
    def update_edge_betweenness(graph, collection):
        """
        Method to update the maximum edge betweenness centrality of a graph.
        :param graph:       (graph, _id) tuple from a graph list to then update in a collection. - tuple
        :param collection:  Collection to update values in - string
        :return: None
        """
        edge_betweenness = nx.edge_betweenness_centrality(graph[0])
        m = max(edge_betweenness.values())
        #nt.Database.update_data_with_id("Topology_Data", collection, graph[1],{"$set": {"edge_betweenness": edge_betweenness}})
        nt.Database.update_data_with_id("Topology_Data", collection, graph[1],{"$set": {"max edge betweenness": m}})
        #print(max(edge_betweenness.values()))

    @staticmethod
    def update_clustering_coefficient(graph, collection):
        """
        Method to update the clustering coefficient of a graph.
        :param graph:       (graph, _id) tuple from a graph list to then update in a collection. - tuple
        :param collection:  Collection to update values in - string
        :return: None
        """
        clustering_coefficient = nx.transitivity(graph[0])
        nt.Database.update_data_with_id("Topology_Data", collection, graph[1],{"$set": {"clustering coefficient": clustering_coefficient}})
    @staticmethod
    def update_data_graph_list(graph_list, collection):
        print("updating data...")
        from sklearn.preprocessing import MinMaxScaler
        minmax_scaler = MinMaxScaler()
        for graph, _id in tqdm(graph_list):
            # degree_dict = dict(graph.degree())
            # clustering_dict = nx.clustering(graph)
            # traffic_dict = {node:{"traffic":1/len(graph)} for node in graph.nodes}
            # edge_betweeness = nx.edge_betweenness_centrality(graph)
            # edge_betweeness_dict = {edge:{"edge betweeness":edge_betweeness[edge]} for edge in graph.edges}
            #
            # nx.set_node_attributes(graph, degree_dict, 'degree')
            # nx.set_node_attributes(graph, clustering_dict, 'clustering coefficient')
            # nx.set_node_attributes(graph, traffic_dict)
            # nx.set_edge_attributes(graph, edge_betweeness_dict)
            # topology_data = nt.Tools.graph_to_database_topology(graph)
            # node_data = nt.Tools.node_data_to_database(dict(graph.nodes.data()))
            comm = nt.Tools.get_communicability_distance(graph)
            node_comm = []
            for row in comm:
                node_comm.append(sum(row))
            avg_node_comm = np.array(node_comm) / (len(graph.nodes) - 1)

            communicability_dict = dict(zip(graph.nodes(), avg_node_comm))

            node_comm_array = np.array(avg_node_comm).reshape(-1, 1)
            normalized_node_comm = minmax_scaler.fit_transform(node_comm_array)
            normalized_communicability_dict = dict(zip(graph.nodes(), normalized_node_comm))
            nx.set_node_attributes(graph, communicability_dict, 'communicability distance')
            nx.set_node_attributes(graph, normalized_communicability_dict, 'normalized communicability distance')
            nx.set_edge_attributes(graph, nx.edge_current_flow_betweenness_centrality(graph), "current betweeness")
            nx.set_node_attributes(graph, nx.current_flow_betweenness_centrality(graph), "current betweeness")
            nx.set_edge_attributes(graph, nx.edge_betweenness_centrality(graph), "edge betweenness")
            nx.set_node_attributes(graph, nx.clustering(graph), "clustering coefficient")
            N = len(graph)
            for node in graph.nodes:
                graph.nodes[node]["traffic"] = 1 / N
                graph.nodes[node]["degree"] = graph.degree[node]
            graph_data = nt.Tools.graph_to_database_topology(graph)
            node_data = nt.Tools.node_data_to_database(dict(graph.nodes.data()))
            #     print(_id)
            nt.Database.update_data_with_id("Topology_Data", "ILP-Regression", _id,
                                            {"$set": {"topology data": graph_data, "node data": node_data}})
            # print(topology_data)
            # print(node_data)
            # for key in topology_data.keys():
            #     assert type(key) == str
            #     print(type(key))
            #     for _key in topology_data[key].keys():
            #         assert type(_key) == str
            #         print(type(_key))
            # for key in node_data.keys():
            #     assert type(key) == str
            # nt.Database.update_data_with_id("Topology_Data", collection, _id, {"$set": {"node data":node_data,
            #                                                                             "topology data":topology_data}})

    @staticmethod
    def update_graph_list(graph_list, _func, collection, *args, **kwargs):
        """
        Method to apply function to a graph_list updating all the members in the graph list
        :param graph_list:      Graph list to apply functions to - list(graph, _id)
        :param _func:           Function to apply to graph list members
        :param db_name:         Name of database to update - string
        :param collection:      Name of collection - string
        :return: None
        """
        for graph in graph_list:
            _func(graph, collection, *args, **kwargs)

    @staticmethod
    def update_uniform_capacity(dataframe):
        pass

    @staticmethod
    def update_worst_SNR_node_pair(dataframe, collection):
        for index, graph_data in tqdm(dataframe.iterrows()):
            _id = graph_data["id"]
            graph = nt.Tools.read_database_topology(graph_data["topology data"])
            network = nt.Network.OpticalNetwork(graph)
            SNR_list = network.estimate_worst_case_SNR()
            SNR_list = sorted(SNR_list, key=lambda x: x[2])
            nt.Database.update_data_with_id("Topology_Data", collection, _id,
                                            {"$set": {"worst case SNR":SNR_list[0][2]}})

    @staticmethod
    def update_m(graph, collection):
        """
        Method to update the lower congestion bound of a graph.
        :param graph:       (graph, _id) tuple from a graph list to then update in a collection. - tuple
        :param collection:  Collection to update values in - string
        :return: None
        """
        m = 2 * nt.Tools.get_lower_congestion_bound(graph[0])
        nt.Database.update_data_with_id("Topology_Data", collection, graph[1],
                                        {"$set": {"m": m}})

    @staticmethod
    def update_spanning_tree(graph, collection):
        """
        Method to update the number of spanning trees in a graph.
        :param graph:       (graph, _id) tuple from a graph list to then update in a collection. - tuple
        :param collection:  Collection to update values in - string
        :return: None
        """
        S = float(nt.Tools.calculate_number_of_spanning_trees(graph[0]))
        nt.Database.update_data_with_id("Topology_Data", collection, graph[1],
                                        {"$set": {"S": S}})

    @staticmethod
    def update_algebraic_connectivity(graph, collection):
        """
        Method to calculate and update the algebraic connectivity in a graph.
        :param graph:       (graph, _id) tuple from a graph list to then update in a collection. - tuple
        :param collection:  Collection to update values in - string
        :return: None
        """
        algebraic_connectivity = nx.linalg.algebraic_connectivity(graph[0])
        nt.Database.update_data_with_id("Topology_Data", collection, graph[1],
                                        {"$set": {
                                            "algebraic connectivity": algebraic_connectivity}})

    @staticmethod
    def update_node_variance(graph, collection):
        """
        Method to update the node variance in a graph instance.
        :param graph:       (graph, _id) tuple from a graph list to then update in a collection. - tuple
        :param collection:  Collection to update values in - string
        :return: None
        """
        degree_sequence = sorted([d for n, d in graph[0].degree()], reverse=True)
        degree_variance = np.var(np.asarray(degree_sequence))
        nt.Database.update_data_with_id("Topology_Data", collection, graph[1],
                                        {"$set": {"degree variance": degree_variance}})

    @staticmethod
    def update_mean_internodal_distance(graph, collection):
        """
        Method to update the mean internodal distance in a graph.
        :param graph:       (graph, _id) tuple from a graph list to then update in a collection. - tuple
        :param collection:  Collection to update values in - string
        :return: None
        """
        edges = graph[0].edges()
        sum_distance = 0
        for edge in edges:
            sum_distance += graph[0][edge[0]][edge[1]]["weight"] * 80
        avg_dist = sum_distance / len(list(graph[0].edges()))
        nt.Database.update_data_with_id("Topology_Data", collection, graph[1],
                                        {"$set": {"mean internodal distance": avg_dist}})

    @staticmethod
    def update_T(graph, collection):
        """
        Method to update max throughput of a graph - worst case limiting cut case - not always exact...
        :param graph:       (graph, _id) tuple from a graph list to then update in a collection. - tuple
        :param collection:  Collection to update values in - string
        :return: None
        """
        T = nt.Tools.get_max_throughput_worst_case_exact(graph[0])
        nt.Database.update_data_with_id("Topology_Data", collection, graph[1],
                                        {"$set": {"capacity": T}})

    @staticmethod
    def update_communicability_index(graph, collection):
        """
        Method to update the communicability index of a graph.
        :param graph:       (graph, _id) tuple from a graph list to then update in a collection. - tuple
        :param collection:  Collection to update values in - string
        :return: None
        """
        comm = nt.Tools.get_communicability_index(graph[0])
        nt.Database.update_data_with_id("Topology_Data", collection, graph[1],
                                        {"$set": {"communicability distance": comm}})
    @staticmethod
    def normalise_capacity(db="Topology_Data", collection="ILP-Regression"):
        graph_df = nt.Database.read_data_into_pandas(db,
                                                     collection,
                                                     find_dic={})
        _id = graph_df["_id"].to_list()
        capacity = graph_df["ILP Capacity"].to_numpy()
        max_capacity = capacity.max()
        min_capacity = capacity.min()
        capacity = (capacity-capacity.min())/(capacity.max()-capacity.min())

        for i in range(len(_id)):
            nt.Database.update_data_with_id(db, collection, _id[i],
                                            {"$set": {
                                                "normalised ILP Capacity": capacity[i],
                                                "max ILP Capacity":max_capacity,
                                                "min ILP Capacity":min_capacity}})

    @staticmethod
    def update_comm_traff_ind(graph, collection):
        """
        Method to update communicability traffic index.
        :param graph:       (graph, _id) tuple from a graph list to then update in a collection. - tuple
        :param collection:  Collection to update values in - string
        :return: None
        """
        num_nodes = len(graph[0])
        TM = np.ones((num_nodes, num_nodes)) * (1 / (num_nodes * (num_nodes - 1)))
        np.fill_diagonal(TM, 0)
        comm_traff_ind = nt.Tools.get_communicability_traffic_index(graph[0], TM)
        nt.Database.update_data_with_id("Topology_Data", collection, graph[1],
                                        {"$set": {
                                            "communicability traffic index": comm_traff_ind}})

    @staticmethod
    def create_demand_data(db_name, collection, graph_list, requests=1000, min_demand=10, max_demand=100):
        """
        Method to create poisson demand data.
        :param db_name:     Name of database to save data to - string
        :param collection:  Name of collection to save data to - string
        :param graph_list:  List of graphs to create demand data for - list(graph, _id)
        :param requests:    Amount of requests - int
        :param min_demand:  Minimum amount for request - float (Gbps)
        :param max_demand:  Maximum amount for request - float (Gbps)
        :return:            None
        """

        for _graph in graph_list:
            network = nt.Network.OpticalNetwork(_graph[0])
            DM = network.demand.generate_random_demand_distribution()
            demand_data = network.demand.create_poisson_process_demand(requests, min_demand, max_demand, 0.1,
                                                                       1, DM)
            data_dic = {"demand id": demand_data["id"].tolist(),
                        "sn": demand_data["sn"].tolist(),
                        "dn": demand_data["dn"].tolist(),
                        "bandwidth": demand_data["bandwidth"].tolist(),
                        "time": demand_data["time"].tolist(),
                        "establish": demand_data["establish"].tolist(),
                        "index": demand_data["index"].tolist(), "graph id": _graph[1],
                        "graph type": "ER"}
            nt.Database.insert_data(db_name, collection, data_dic)@ray.remote

@ray.remote
