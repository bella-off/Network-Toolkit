def create_graphs():
    # TODO: archive - this generally is done in a script - no point having this here
    grid_graph = Database.read_topology_dataset_list("Topology_Data", "ECOC", find_dic={"name":
                                                                                                "NSFNET"},
                                                        node_data=True)[0][0]

    top = Topology.Topology()
    ray.init(address='auto', redis_password='5241590000000000')
    alpha_range = list(np.arange(0, 5.5, 0.5))
    amount = 200
    data_len = len(alpha_range) * amount
    workers = 100
    workers_alpha = int(workers / len(alpha_range))
    data = []

    for _alpha in alpha_range:
        for i in range(workers_alpha):
            data.append((_alpha, int(data_len / workers)))

    rest = data_len - len(data) * int(data_len / workers)
    print(int(rest / len(alpha_range)))
    for _alpha in alpha_range:
        data.append((_alpha, int(rest / len(alpha_range))))
    print(data)
    print(len(data))

    results = ray.get([create_SBAG_top.remote(_amount, grid_graph, _alpha) for _alpha, _amount in data])


# TODO: archive - this generally is done in a script - no point having this here
def ILP_throughput_scaled(alpha, scale):
    graph_list = Database.read_topology_dataset_list("Topology_Data", "ECOC", find_dic={"ILP Capacity": {
        "$exists": True}, "alpha": alpha},
                                                        node_data=True)
    # {"ILP Capacity":{"$exists":False}

    new_graph_list = []
    for graph, _id in graph_list:
        for s, d in graph.edges:
            graph[s][d]["weight"] = np.ceil(scale * graph[s][d]["weight"])

        new_graph_list.append((graph, _id))
    workers = 50
    ray.init(address='auto', redis_password='5241590000000000')
    networkSimulator = ray.remote(NetworkSimulator)
    simulators = [networkSimulator.remote() for i in range(workers)]
    indeces = Tools.create_start_stop_list(len(new_graph_list), workers)
    # print(indeces)

    # results = ray.get([s.ILP_chromatic_number_graph_list.remote(collection_name="ECOC", db_name="Topology_Data",
    #                                start=indeces[i],stop=indeces[i+1], graph_list=graph_list) for i,s in enumerate(
    #     simulators)])
    # results = ray.get([s.ILP_max_uniform_bandwidth_graph_list.remote(collection_name="ECOC", db_name="Topology_Data",
    #                                                             start=indeces[i], stop=indeces[i + 1],
    #                                                             graph_list=graph_list) for i, s in enumerate(
    #     simulators)])
    results = ray.get([s.ILP_max_uniform_bandwidth_graph_list.remote(
        db_name="Topology_Data",
        collection_name="ECOC",
        graph_list=new_graph_list,
        max_time=3000,
        T=0,
        start=indeces[ind], stop=indeces[ind + 1], e=0, scale=scale) for ind, s in enumerate(simulators)])

# TODO: archive - this generally is done in a script - no point having this here
def scale_throughput():
    workers = 350
    ray.init(address='auto', redis_password='5241590000000000')
    graph_data = Database.read_data_into_pandas("Topology_Data", "ECOC",
                                                    find_dic={"ILP Capacity": {"$exists": True}})
    simulators = [ScaledThroughput.remote() for i in range(workers)]
    data_len = len(graph_data)
    indeces = Tools.create_start_stop_list(data_len, workers)
    results = ray.get([s.calculate_scaled_throughput_data.remote(graph_data.iloc[indeces[ind]:indeces[ind + 1]],
                                                                    graph_type="SBAG", save_dic={}) for ind,
                                                                                                        s in
                        enumerate(simulators)])

# TODO: archive - this generally is done in a script - no point having this here
def parralel_random_select_graph_generation(graph_list, E=140, alpha=[1], collection=None, db="Topology_Data",
                                            write=False,
                                            _type=None, purpose=None, notes=None, graph_num=200, gamma_t=[0.0],
                                            hostname="", T_C_list=None, fibre_limit=None, combined_DWC=False,
                                            port=0, graph_function=None, graph_function_args=None, _alpha=5,
                                            **kwargs):
    grid_graph = graph_list[0][0]
    if T_C_list is None:
        T_C_list = []
        for gamma in gamma_t:
            network = Network.OpticalNetwork(grid_graph, channel_bandwidth=16e9)
            T_C = network.demand.create_skewed_demand(network.graph, gamma)
            T_C_list.append((T_C, gamma))

    # E = 120
    # alpha = [1]
    topology_num = 1
    pb = Tools.ProgressBar(graph_num * len(T_C_list), description="creating random graphs")
    actor = pb.actor
    tasks = []
    for T_C, gamma in T_C_list:
        for i in tqdm(range(graph_num), desc="creating tasks for gamma:{}".format(gamma)):
            tasks.append(
                random_select_graph_generation.remote(grid_graph, E, T_C, gamma=gamma, alpha=alpha, _alpha=_alpha,
                                                        graph_function=graph_function,
                                                        graph_function_args=graph_function_args,
                                                        actor=actor, fibre_limit=fibre_limit,
                                                        combined_DWC=combined_DWC))
    results = ray.get(tasks)
    if write:
        for graph, DWC, T_C, gamma, node_order in tqdm(results, desc="writing graphs to database"):
            # print("node order: {}".format(node_order))
            # print(type(Tools.total_fibre_length(graph)))
            # print(type(DWC))
            # print(type(gamma))
            node_order = [int(item) for item in node_order]
            if type(T_C) == np.ndarray:
                T_C = T_C.tolist()
            Database.insert_graph(graph, db, collection, node_data=True, use_pickle=True,
                                        # ,
                                        type=_type, purpose=purpose, T_c=T_C, DWC=DWC, notes=notes,
                                        timestamp=datetime.datetime.utcnow(), gamma=gamma, graph_num=graph_num,
                                        graph_function=str(graph_function), fibre_limit=fibre_limit,
                                        combined_DWC=combined_DWC,
                                        total_fibre_length=Tools.total_fibre_length(graph),
                                        graph_function_args=str(graph_function_args), node_order=node_order,
                                        **kwargs)

def parralel_EA_run(N, E, T_C, alpha, topology_num, workers=1):
    # get indeces [0,1,2] for example for data 0-2

    indeces = Tools.create_start_stop_list(topology_num, workers)
    print(indeces)
    ray.init()
    # Run all the ray instances
    results = ray.get([EA_run.remote(N, E, T_C, alpha, indeces[i + 1] - indeces[i]) for i in range(workers)])


def parralel_graph_generation_DWC(N, E, grid_graph, T_c, workers=1, hostname="128.40.43.93", port=6379, alpha=[1],
                                    _alpha=5,
                                    graph_num=200, graph_function=None, graph_function_args=None, fibre_limit=None,
                                    combined_DWC=False):
    # ray.init()
    # iterations = np.int(np.floor(N / workers))
    # DWC_best = 1e13
    # graph_best = None
    graphs = []
    # results = []
    # for i in tqdm(range(N)):
    # print(len(results))
    ray.shutdown()
    # ray.init()
    ray.init(address="{}:{}".format(hostname, port), _redis_password='5241590000000000', ignore_reinit_error=True)
    # ray.init()
    # Invocations of Ray remote functions happen in parallel.
    # All computation is performed in the background, driven by Ray's internal event loop.
    # for _ in tqdm(range(100000)):
    #     # This doesn't block.
    #     slow_function.remote()
    # tasks = [slow_function.remote() for i in tqdm(range(1000000))]
    # ray.get(tasks)
    pb = Tools.ProgressBar(N, description="creating graphs")
    actor = pb.actor

    tasks = [dwc_select_graph_generation.remote(grid_graph, E, T_c, alpha, _alpha, graph_function=graph_function,
                                                graph_function_args=graph_function_args, actor=actor,
                                                combined_DWC=combined_DWC,
                                                fibre_limit=fibre_limit) for i in
                tqdm(range(N), desc="assigning tasks")]
    print("starting tasks")
    pb.print_until_done()

    # print(len(tasks))
    # grid_graph, E, T_c, alpha, _alpha, graph_function=graph_function,
    # graph_function_args=graph_function_args, ind=i

    # graph, inverese_DWC = min(results, key=lambda item: item[1])

    results = ray.get(tasks)
    # print(len(results))
    # print(results[0])
    # exit()
    for graph, inverese_DWC, node_order in results:
        if len(graphs) < graph_num:
            graphs.append((graph, inverese_DWC, node_order))
        else:
            graph_worst, inverse_DWC_worst, node_order_worst = min(graphs, key=lambda item: item[1])
            # index = graphs
            index = graphs.index((graph_worst, inverse_DWC_worst, node_order_worst))
            if inverese_DWC > inverse_DWC_worst:
                graphs[index] = (graph, inverese_DWC, node_order)
        # if inverese_DWC < DWC_best:
        #     DWC_best = inverese_DWC
        #     graph_best = graph
    return graphs

# TODO: archive - not used for ages
@conditional_decorator(ray.remote, (not windows))
class ScaledThroughput:
    def calculate_T_UL_scaled(self, graph_data, scale=1):
        """

        :param graph_data:
        :param scale:
        :return:
        """
        graph = Tools.read_database_topology(graph_data["topology data"])
        for s, d in graph.edges:
            graph[s][d]["weight"] = graph[s][d]["weight"] * scale
        new_rwa = {}
        # print(graph_data["ILP RWA assignment"])
        for key in graph_data["ILP capacity RWA assignment"]:
            new_rwa[ast.literal_eval(key)] = graph_data["ILP capacity RWA assignment"][key]

        network = Network.OpticalNetwork(graph, channel_bandwidth=16e9)
        network.physical_layer.add_uniform_launch_power_to_links(network.channels)
        network.physical_layer.add_wavelengths_to_links(new_rwa)
        network.physical_layer.add_non_linear_NSR_to_links()
        max_capacity = network.physical_layer.get_lightpath_capacities_PLI(new_rwa)
        return max_capacity

    def calculate_scaled_throughput_data(self, dataframe, start=0.01, end=1, step=0.02, graph_type="SBAG",
                                         save_dic={}):
        """

        :param dataframe:
        :param start:
        :param end:
        :param step:
        :return:
        """

        for i in tqdm(np.arange(start, end, step)):
            for index, graph_data in dataframe.iterrows():
                throughput = self.calculate_T_UL_scaled(graph_data, scale=i)[0]
                alpha = graph_data["alpha"]
                # print(throughput)
                dict1 = {"graph type": graph_type, "scale": i, "throughput data": throughput, "data type": "scaled",
                         "alpha": alpha}

                write_dic = {**dict1, **save_dic}
                Database.insert_data("Topology_Data", "ECOC", write_dic)
    
    # TODO: rename - make this more descriptive
def ILP_chromatic_number(graph, max_time=1000):
    network = Network.OpticalNetwork(graph, channel_bandwidth=16e9)
    rwa_assignment, min_wave = network.rwa.static_ILP(min_wave=True, max_time=max_time)
    return rwa_assignment, min_wave

@conditional_decorator(ray.remote(num_cpus=1, memory=5000 * 1024 * 1024), (not windows))
def ILP_connections2(graph_list=None, max_time=1000, collection=None, db="Topology_Data",
                    threads=10, throughput=False, pb_actor=None, e=20, k=20, fibre_num=1, bandwidth=32e9,
                    insert=False, blocking_rate=0, snr_thr_=None, min_snr_val=None,con_dem_=2*1000, **kwargs):
    # print('here is the begining -----')
    try:
        # print('Here-------->')
        if socket.gethostname() == "DESKTOP-6RN0CDF":
            print("Laptop Run")
            os.environ['GRB_LICENSE_FILE'] = "C:/Users/uceers1/gurobi.lic"
            node_file_dir = "C:/ucl_repo_GL/core-network-simulations/network-upgrade-case-study/simulations/scaling/grbnodes0/"
        elif socket.gethostname() == "mammoth.ee.ucl.ac.uk":
            # print("Laptop Run")
            os.environ['GRB_LICENSE_FILE'] = '/home/uceers1/gurobi.lic'
            node_file_dir = "/home/uceers1/"
            # node_file_dir = None
        else:
            # os.environ['GRB_LICENSE_FILE'] = "/home/uceeatz/gurobi-licences/{}/gurobi.lic".format(
            #     socket.gethostname().split('.')[0])
            os.environ['GRB_LICENSE_FILE'] = "/home/uceeatz/gurobi.lic"
            node_file_dir = "/scratch/datasets/gurobi/nodefiles"
        # graph = nx.relabel.convert_node_labels_to_integers(graph_list, first_label=1)
        for graph, _id, T_c in graph_list:
            # for graph in graph_list[0]:
            # print(len(graph))
            # print(graph.number_of_edges())
            print(graph.edges)
            graph = nx.relabel.convert_node_labels_to_integers(graph, first_label=1)

            assert type(graph) == nx.classes.graph.Graph
            assert nx.is_connected(graph) == True
            network = Network.OpticalNetwork(graph, channel_bandwidth=bandwidth, fibre_num=fibre_num)
            print("number of channels: {}".format(network.routing_channels))
            # print("fibres being used: {}".format(fibre_num))
            # try:
            time_start = time.perf_counter()
            # print(T_c)
            # print(len(graph))
            # print(graph.number_of_edges())
            # print(graph.edges)
            # data = network.rwa.maximise_connection_demand(T_c, max_time=max_time,
            #                                               e=e,
            #                                               k=k, _id=_id,
            #                                               threads=threads,
            #                                               node_file_dir=node_file_dir,
            #                                               node_file_start=0.001,
            #                                               emphasis=0,
            #                                               max_solutions=100, blocking_rate=blocking_rate)
            # data = network.rwa.maximise_connection_demand_with_snr_limit(T_c, max_time=max_time,
            #                                                              e=e,
            #                                                              k=k, _id=_id,
            #                                                              threads=threads,
            #                                                              node_file_dir=node_file_dir,
            #                                                              node_file_start=0.001,
            #                                                              emphasis=0,
            #                                                              max_solutions=100,
            #                                                              min_snr=min_snr_val,blocking_rate=blocking_rate,
            #                                                              snr_thr=snr_thr_)
            data = network.rwa.maximise_connection_demand_with_snr_limit_req_no(T_c, max_time=max_time,
                                                                                e=e,
                                                                                k=k, _id=_id,
                                                                                threads=threads,
                                                                                node_file_dir=node_file_dir,
                                                                                node_file_start=0.001,
                                                                                emphasis=0,
                                                                                max_solutions=100,
                                                                                min_snr=min_snr_val,blocking_rate=blocking_rate,
                                                                                snr_thr=snr_thr_,
                                                                                con_dem=con_dem_)
            # data = network.rwa.maximise_uniform_bandwidth_demand2_wavelength_new(T_c= T_c, k=5, e=20,
            #                                                                      node_file_dir=node_file_dir,
            #                                                                      snr_profile=min_snr_val,
            #                                                                      min_thr=snr_thr_,max_gap=1e-4,
            #                                                                      max_solutions=100,
            #                                                                      blocking_rate=blocking_rate)

        #         # print("finished routing")
        #         time_taken = time.perf_counter() - time_start
        #         # rwa_assignment = Tools.write_database_dict(data["rwa"])
        #
        #         # print("succesful wavelength conversion")
        #         if fibre_num > 1 and throughput:
        #
        #             # rwa_assignment = Tools.single_to_multi_fibre_rwa(rwa_assignment, network.routing_channels,
        #             #                                                     network.channels)
        #             # print(rwa_assignment)
        #             # print("starting rwa conversion")
        #             try:
        #                 # print(rwa_assignment)
        #                 rwa_assignment = Tools.single_to_multi_fibre_rwa(data["rwa"], network.routing_channels,
        #                                                                     network.channels)
        #             except Exception as err:
        #                 print("error occurred during wavelength conversion: {}".format(err))
        #                 exit()
        #             max_capacity = 0
        #             rwa_write = []
        #             # print("calculating throughput")
        #             for i in range(fibre_num):
        #                 print(i)
        #                 network.physical_layer.add_wavelengths_to_links(rwa_assignment[i])
        #                 network.physical_layer.add_non_linear_NSR_to_links()
        #                 max_capacity += network.physical_layer.get_lightpath_capacities_PLI(rwa_assignment[i])[0]
        #                 rwa_write.append(Tools.write_database_dict(rwa_assignment[i]))
        #             # print("throughput: {} Tbps".format(max_capacity))
        #         elif fibre_num == 1 and throughput:
        #             # print("calculating throughput for single fibre")
        #             # print(data["rwa"])
        #             rwa_write = Tools.write_database_dict(data["rwa"])
        #             network.physical_layer.add_uniform_launch_power_to_links(network.channels)
        #             network.physical_layer.add_wavelengths_to_links(data["rwa"])
        #             network.physical_layer.add_non_linear_NSR_to_links()
        #             max_capacity = network.physical_layer.get_lightpath_capacities_PLI(data["rwa"])[0]
        #             # node_pair_capacities = {str(key): value for key, value in max_capacity[2].items()}
        #         else:
        #             # print("no throughput calculation")
        #
        #             rwa_write = Tools.write_database_dict(data["rwa"])
        #         # print("checking rwa solution")
        #         # print(graph.edges)
        #         # Routing.Tools.check_rwa_validity(graph, data["rwa"])
        #
        #         ##TODO comented by Rasoul
        #         # if insert and not throughput:
        #         #     # print("inserting graphs")
        #         #     try:
        #         #         Database.insert_graph(graph, db, collection, use_pickle=True,
        #         #                                  **{"ILP-connections RWA": rwa_write,
        #         #                                     "ILP-connections": data["objective"],
        #         #                                     "ILP-connections gap": data["gap"],
        #         #                                     "ILP-connections data written": 1,
        #         #                                     "data written ga": 1,
        #         #                                     "ILP-connections time": time_taken,
        #         #                                     "ILP-connections status": data[
        #         #                                         "status"].value,
        #         #                                     "ILP-connections timestamp": datetime.datetime.utcnow(),
        #         #                                     "ILP-connections e": e,
        #         #                                     "ILP-connections k": k,
        #         #                                     "ILP-connections emphasis": 0,
        #         #                                     "ILP-connections max time": max_time,
        #         #                                     "ILP-connections channel bandwidth": network.channel_bandwidth,
        #         #                                     "ILP-connections channels": network.channels,
        #         #                                     "ILP-connections routing channels": network.routing_channels,
        #         #                                     "ILP-connections fibre number": fibre_num,
        #         #                                     "ILP-connections blocking rate": blocking_rate,
        #         #                                     "ILP-connections assigned": data["connections assigned"],
        #         #                                     "ILP-connections M": data["M"],
        #         #                                     "ILP-connections  blocked lower bound": data["blocked lower bound"],
        #         #                                     "ILP-connections connections blocked": data["connections blocked"],
        #         #                                     "ILP-connections connections requested":data["connections requested"],
        #         #                                     "rwa": rwa_assignment,
        #         #                                     **kwargs})
        #         #     except Exception as err:
        #         #         print("error occurred whilst inserting graphs into {}-{}".format(collection, err))
        #         #         exit()
        #         # elif not insert and not throughput:
        #         #     # print("updating graphs")
        #         #     Database.update_data_with_id(db, collection, _id=0,
        #         #                                     newvals={"$set": {"ILP-connections RWA": rwa_write,
        #         #                                                       "ILP-connections": data["objective"],
        #         #                                                       "ILP-connections gap": data["gap"],
        #         #                                                       "ILP-connections data written": 1,
        #         #                                                       "data written ga": 1,
        #         #                                                       "ILP-connections time": time_taken,
        #         #                                                       "ILP-connections status": data[
        #         #                                                           "status"].value,
        #         #                                                       "ILP-connections timestamp": datetime.datetime.utcnow(),
        #         #                                                       "ILP-connections e": e,
        #         #                                                       "ILP-connections k": k,
        #         #                                                       "ILP-connections emphasis": 0,
        #         #                                                       "ILP-connections max time": max_time,
        #         #                                                       "ILP-connections channel bandwidth": network.channel_bandwidth,
        #         #                                                       "ILP-connections channels": network.channels,
        #         #                                                       "ILP-connections routing channels": network.routing_channels,
        #         #                                                       "ILP-connections fibre number": fibre_num,
        #         #                                                       "ILP-connections blocking rate": blocking_rate,
        #         #                                                       "ILP-connections assigned": data[
        #         #                                                           "connections assigned"],
        #         #                                                       "ILP-connections M": data["M"],
        #         #                                                       "ILP-connections  blocked lower bound": data["blocked lower bound"],
        #         #                                                       "ILP-connections connections blocked": data["connections blocked"],
        #         #                                                       "ILP-connections connections requested":data["connections requested"],
        #         #                                                       **kwargs
        #         #                                                       }})
        #         #
        #         # if throughput:
        #         #     #
        #         #     #     network.physical_layer.add_uniform_launch_power_to_links(network.channels)
        #         #     #     network.physical_layer.add_wavelengths_to_links(data["rwa"])
        #         #     #     network.physical_layer.add_non_linear_NSR_to_links()
        #         #     #     max_capacity = network.physical_layer.get_lightpath_capacities_PLI(data["rwa"])
        #         #     #     node_pair_capacities = {str(key): value for key, value in max_capacity[2].items()}
        #         #     if insert:
        #         #         # print("inserting graphs with throughput")
        #         #         # print(np.ceil(np.array(T_c)*data["objective"]))
        #         #         # print("total number of connections routed: {}".format(np.ceil(np.array(T_c)*data["objective"]).sum()))
        #         #         Database.insert_graph(graph, db, collection, use_pickle=True,
        #         #                                  **{"ILP-connections RWA": rwa_write,
        #         #                                     "ILP-connections": data["objective"],
        #         #                                     "ILP-connections gap": data["gap"],
        #         #                                     "ILP-connections throughput written": 1,
        #         #                                     "ILP-connections status": data["status"].value,
        #         #                                     # "ILP-connections node pair capacities": node_pair_capacities,
        #         #                                     "ILP-connections Capacity": max_capacity,
        #         #                                     "ILP-connections total connections": np.ceil(
        #         #                                         np.array(T_c) * data["objective"]).sum(),
        #         #                                     "ILP-connections timestamp": datetime.datetime.utcnow(),
        #         #                                     "ILP-connections e": e,
        #         #                                     "ILP-connections k": k,
        #         #                                     "ILP-connections emphasis": 0,
        #         #                                     "ILP-connections max time": max_time,
        #         #                                     "ILP-connections channel bandwidth": network.channel_bandwidth,
        #         #                                     "ILP-connections channels": network.channels,
        #         #                                     "ILP-connections routing channels": network.routing_channels,
        #         #                                     "ILP-connections launch power type": "uniform",
        #         #                                     "ILP-connections launch power": 0,
        #         #                                     "ILP-connections launch power units": "dBm",
        #         #                                     "ILP-connections fibre number": fibre_num,
        #         #                                     "T_c": T_c,
        #         #                                     "graph_id": _id,
        #         #                                     "ILP-connections blocking rate": blocking_rate,
        #         #                                     "ILP-connections assigned": data["connections assigned"],
        #         #                                     "ILP-connections M": data["M"],
        #         #                                     "ILP-connections  blocked lower bound": data["blocked lower bound"],
        #         #                                     "ILP-connections connections blocked": data["connections blocked"],
        #         #                                     "ILP-connections connections requested":data["connections requested"],
        #         #                                     **kwargs
        #         #                                     })
        #         #     else:
        #         #         # print("updating graphs with throughput")
        #         #
        #         #         Database.update_data_with_id(db, collection, _id,
        #         #                                         newvals={"$set": {"ILP-connections RWA": rwa_write,
        #         #                                                           "ILP-connections": data["objective"],
        #         #                                                           "ILP-connections gap": data["gap"],
        #         #                                                           "ILP-connections throughput written": 1,
        #         #                                                           "ILP-connections status": data["status"].value,
        #         #                                                           # "ILP-connections node pair capacities": node_pair_capacities,
        #         #                                                           "ILP-connections Capacity": max_capacity,
        #         #                                                           "ILP-connections timestamp": datetime.datetime.utcnow(),
        #         #                                                           "ILP-connections e": e,
        #         #                                                           "ILP-connections k": k,
        #         #                                                           "ILP-connections emphasis": 0,
        #         #                                                           "ILP-connections max time": max_time,
        #         #                                                           "ILP-connections channel bandwidth": network.channel_bandwidth,
        #         #                                                           "ILP-connections channels": network.channels,
        #         #                                                           "ILP-connections routing channels": network.routing_channels,
        #         #                                                           "ILP-connections launch power type": "uniform",
        #         #                                                           "ILP-connections launch power": 0,
        #         #                                                           "ILP-connections launch power units": "dBm",
        #         #                                                           "ILP-connections fibre number": fibre_num,
        #         #                                                           "ILP-connections blocking rate": blocking_rate,
        #         #                                                           "ILP-connections assigned": data[
        #         #                                                               "connections assigned"],
        #         #                                                           "ILP-connections M": data["M"],
        #         #                                                           "ILP-connections  blocked lower bound": data["blocked lower bound"],
        #         #                                                           "ILP-connections connections blocked": data["connections blocked"],
        #         #                                                           "ILP-connections connections requested":data["connections requested"],
        #         #                                                           **kwargs
        #         #                                                           }})
        #         #         Database.update_data_with_id(db, collection, _id,
        #         #                                         newvals={
        #         #                                             "$set": {
        #         #                                                 "ILP-connections timestamp": datetime.datetime.utcnow()}})
        #         #     # print(datetime.datetime.utcnow())
        #         ##TODO -----------------------------------------------------END---------------------
        #         # except Exception as error:
        #         #     print("error happened in simulation base: {}".format(error))
        #         #     Database.update_data_with_id(db, collection, _id,
        #         #                                     newvals={"$set": {"error occurred": 1,
        #         #                                                       "error": str(error),
        #         #                                                       "error host": str(socket.gethostname())}})
        #         #     continue
        #         if pb_actor:
        #             pb_actor.update.remote(1)
        return data
    except Exception as err:
        traceback.print_exc()
        exception_type, exception_object, exception_traceback = sys.exc_info()
        #     filename = exception_traceback.tb_frame.f_code.co_filename
        #     line_number = exception_traceback.tb_lineno

        print("Exception type: ", exception_type)
        # print("File name: ", filename)
        # print("Line number: ", line_number)
        return None


@conditional_decorator(ray.remote(num_cpus=1, memory=3000 * 1024 * 1024), (not windows))
def ILP_min_path(graph_list=None, max_time=1000, collection=None, db="Topology_Data",
                 threads=10, throughput=False):
    if socket.gethostname() == "MacBook-Pro":
        print("Laptop Run")
        os.environ['GRB_LICENSE_FILE'] = "/Users/robin/y/gurobi.lic"
        node_file_dir = "/Users/robin/OneDrive/OneDrive - University College London/Code/PycharmProjects/networktoolbox/scripts/nodefiles"
    else:
        os.environ['GRB_LICENSE_FILE'] = "/home/uceeatz/gurobi-licences/{}/gurobi.lic".format(
            socket.gethostname().split('.')[0])
        node_file_dir = "/scratch/datasets/gurobi/nodefiles"
    for graph, _id, T_c in graph_list:
        graph = nx.relabel.convert_node_labels_to_integers(graph, first_label=1)
        assert type(graph) == nx.classes.graph.Graph
        network = Network.OpticalNetwork(graph, channel_bandwidth=16e9)

        try:
            time_start = time.perf_counter()
            data = network.rwa.minimise_total_path_length(T_c=T_c, max_time=max_time,
                                                          e=20,
                                                          k=20, _id=_id,
                                                          threads=threads,
                                                          node_file_dir=node_file_dir,
                                                          node_file_start=0.001,
                                                          emphasis=0,
                                                          max_solutions=100)
            time_taken = time.perf_counter() - time_start
            rwa_assignment = Tools.write_database_dict(data["rwa"])

            Database.update_data_with_id(db, collection, _id,
                                            newvals={"$set": {"ILP-connections RWA": rwa_assignment,
                                                              "ILP-connections": data["objective"],
                                                              "ILP-connections gap": data["gap"],
                                                              "ILP-connections data written": 1,
                                                              "ILP-connections time": time_taken,
                                                              "ILP-connections status": data[
                                                                  "status"].value}})

            if throughput:
                network.physical_layer.add_uniform_launch_power_to_links(network.channels)
                network.physical_layer.add_wavelengths_to_links(data["rwa"])
                network.physical_layer.add_non_linear_NSR_to_links()
                max_capacity = network.physical_layer.get_lightpath_capacities_PLI(data["rwa"])
                node_pair_capacities = {str(key): value for key, value in max_capacity[2].items()}

                Database.update_data_with_id(db, collection, _id,
                                                newvals={"$set": {"ILP-connections RWA": rwa_assignment,
                                                                  "ILP-connections": data["objective"],
                                                                  "ILP-connections gap": data["gap"],
                                                                  "ILP-connections throughput written": 1,
                                                                  "ILP-connections status": data["status"].value,
                                                                  "ILP-connections node pair capacities": node_pair_capacities,
                                                                  "ILP-connections Capacity": max_capacity[0]}})
        except Exception as error:
            print(error)
            Database.update_data_with_id(db, collection, _id,
                                            newvals={"$set": {"error occurred": 1,
                                                              "error": str(error),
                                                              "error host": str(socket.gethostname())}})
            continue





@conditional_decorator(ray.remote, (not windows))
def create_SBAG_top(amount, grid_graph, alpha, db_name="Topology_Data",
                    collection_name="ECOC"):
    top = Topology.Topology()
    for i in tqdm(range(amount)):
        graph = top.create_real_based_grid_graph(grid_graph, len(list(grid_graph.edges())),
                                                 database_name=db_name,
                                                 collection_name=collection_name,
                                                 sequential_adding=True,
                                                 undershoot=True,
                                                 remove_C1_C2_edges=True,
                                                 SBAG=True,
                                                 alpha=alpha
                                                 )
        Database.insert_graph(graph, db_name=db_name, collection_name=collection_name,
                                 node_data=True, alpha=alpha, type="SBAG")
        


@conditional_decorator(ray.remote, (not windows))
def EA_run(N, E, T_C, alpha, topology_num):
    Solutions = []
    for i in range(topology_num):
        ptd = Topology.PTD(N, E, T_C, alpha)
        solution = ptd.run_ga()
        Solutions.append(solution)
        graph = solution['graph']
        Database.insert_graph(graph, "Topology_Data", "ta", node_data=True, use_pickle=True, type="ga")

    return Solutions


@conditional_decorator(ray.remote(memory=3000 * 1024 * 1024), (not windows))
def dwc_select_graph_generation(real_graph, E, T_C, alpha, _alpha, graph_function=None, graph_function_args=None,
                                actor=None,
                                combined_DWC=False, fibre_limit=None):
    # real_graph, E, T_C, alpha, _alpha, graph_function=None, graph_function_args=None,
    # ind=None
    # # print("starting graph generation")
    # #
    # #
    #
    topology_generator = Topology.Topology()
    if graph_function is None:
        if fibre_limit is None:
            new_graph, node_order = topology_generator.create_real_based_grid_graph(real_graph,
                                                                                    E,
                                                                                    database_name="Topology_Data",
                                                                                    sequential_adding=True,
                                                                                    random_start_node=True,
                                                                                    overshoot=True,
                                                                                    remove_C1_C2_edges=True,
                                                                                    SBAG=True,
                                                                                    alpha=_alpha,
                                                                                    max_degree=100,
                                                                                    plot_sequential_graphs=False,
                                                                                    print_probs=False,
                                                                                    ignore_constraints=True,
                                                                                    return_sequence=True
                                                                                    )
        elif fibre_limit is not None:
            total_fibre = 1e13
            _break = 0
            original_E = E
            # print("testing")
            while total_fibre >= fibre_limit:
                if E <= len(real_graph):
                    # print("E: {}".format(E))
                    # print("total fibre distance: {}".format(total_fibre))
                    E = original_E
                    # print("set E to {}".format(E))
                # print("trying graph")
                new_graph, node_order = topology_generator.create_real_based_grid_graph(real_graph,
                                                                                        E,
                                                                                        database_name="Topology_Data",
                                                                                        sequential_adding=True,
                                                                                        random_start_node=True,
                                                                                        overshoot=True,
                                                                                        remove_C1_C2_edges=True,
                                                                                        SBAG=True,
                                                                                        alpha=_alpha,
                                                                                        max_degree=100,
                                                                                        plot_sequential_graphs=False,
                                                                                        print_probs=False,
                                                                                        ignore_constraints=True,
                                                                                        return_sequence=True)
                # print("tried graph")
                # print(E)
                # print("")
                total_fibre = Tools.total_fibre_length(new_graph)
                # print("total fibre: {}".format(total_fibre))
                # print("fibre limit: {}".format(fibre_limit))
                if total_fibre < fibre_limit and _break == 0:
                    total_fibre = 1e13
                    E += 1
                    # print("E: {}".format(E))
                    # print(total_fibre)
                elif _break == 0 and total_fibre > fibre_limit:
                    E -= 1
                    _break = 1
                elif _break == 1 and total_fibre > fibre_limit:
                    E -= 1
                else:

                    # print("final E: {}".format(E))
                    # print("final total fibre: {}".format(total_fibre))
                    # print("fibre limit: {}".format(fibre_limit))
                    break



    else:
        # print("creating graphs with {}".format(str(graph_function)))
        new_graph = graph_function(**graph_function_args)
    connectivity = lambda graph: (2 * graph.number_of_edges()) / (len(graph) * ((len(graph)) - 1))
    inverse_DWC = 1e13
    # print("starting inverse checks")
    if fibre_limit is None and nx.is_connected(new_graph) == E and topology_generator.check_bridges(
            new_graph) and topology_generator.check_min_degree(new_graph):
        # inverse_DWC = Tools.get_demand_weighted_cost([[new_graph, 1]], [T_C], alpha)[0]
        if not combined_DWC:
            inverse_DWC = 1 / Tools.get_demand_weighted_cost_distance([[new_graph, 1]], [T_C], alpha)[0]
        elif combined_DWC:
            alpha_DWC = E / len(real_graph) / (len(real_graph) - 1) * 2
            DWC_structure = Tools.get_demand_weighted_cost([[new_graph, 0]], [T_C], alpha, penalty_num=1000)[0]
            DWC_distance = Tools.get_demand_weighted_cost_distance([[new_graph, 1]], [T_C], alpha)[0]
            DWC = alpha_DWC * DWC_distance + (1 - alpha_DWC) * DWC_structure
            inverse_DWC = 1 / DWC
    elif fibre_limit is not None and topology_generator.check_bridges(new_graph):
        if not combined_DWC:
            inverse_DWC = 1 / Tools.get_demand_weighted_cost_distance([[new_graph, 1]], [T_C], alpha)[0]
        elif combined_DWC:
            alpha_DWC = E / len(real_graph) / (len(real_graph) - 1) * 2
            DWC_structure = Tools.get_demand_weighted_cost([[new_graph, 0]], [T_C], alpha, penalty_num=1000)[0]
            DWC_distance = Tools.get_demand_weighted_cost_distance([[new_graph, 1]], [T_C], alpha)[0]
            DWC = connectivity(new_graph) * DWC_distance + (1 - connectivity(new_graph)) * DWC_structure
            DWC = Tools.get_demand_weighted_cost_combined_single(new_graph, T_C, alpha)
            inverse_DWC = 1 / DWC
            # print("DWC: {}".format(DWC))
    else:
        print("Failed")
        exit()

    # print("finished with {}".format(str(graph_function)))
    # new_graph = None
    # inverse_DWC = None

    actor.update.remote(1)
    # print("updated")

    return new_graph, inverse_DWC, node_order


@conditional_decorator(ray.remote, (not windows))
def random_select_graph_generation(grid_graph, E, T_C, alpha=[1], _alpha=5, graph_function=None,
                                   graph_function_args=None, gamma=None, actor=None, fibre_limit=None,
                                   combined_DWC=False):
    topology_generator = Topology.Topology()
    if graph_function is None:
        if fibre_limit is None:
            new_graph, node_order = topology_generator.create_real_based_grid_graph(grid_graph,
                                                                                    E,
                                                                                    database_name="Topology_Data",
                                                                                    sequential_adding=True,
                                                                                    random_start_node=True,
                                                                                    overshoot=True,
                                                                                    remove_C1_C2_edges=True,
                                                                                    SBAG=True,
                                                                                    alpha=_alpha,
                                                                                    max_degree=100,
                                                                                    plot_sequential_graphs=False,
                                                                                    print_probs=False,
                                                                                    ignore_constraints=True,
                                                                                    return_sequence=True
                                                                                    )
        elif fibre_limit is not None:
            total_fibre = 1e13
            _break = 0
            E_original = E

            while total_fibre >= fibre_limit:
                if E <= len(grid_graph):
                    E = E_original
                new_graph, node_order = topology_generator.create_real_based_grid_graph(grid_graph,
                                                                                        E,
                                                                                        database_name="Topology_Data",
                                                                                        sequential_adding=True,
                                                                                        random_start_node=True,
                                                                                        overshoot=True,
                                                                                        remove_C1_C2_edges=True,
                                                                                        SBAG=True,
                                                                                        alpha=_alpha,
                                                                                        max_degree=100,
                                                                                        plot_sequential_graphs=False,
                                                                                        print_probs=False,
                                                                                        ignore_constraints=True,
                                                                                        return_sequence=True
                                                                                        )
                total_fibre = Tools.total_fibre_length(new_graph)
                if total_fibre < fibre_limit and _break == 0:
                    total_fibre = 1e13
                    E += 1
                elif _break == 0 and total_fibre > fibre_limit:
                    E -= 1
                    _break = 1
                elif _break == 1 and total_fibre > fibre_limit:
                    E -= 1
                else:
                    break

    else:
        new_graph = graph_function(**graph_function_args)

    i = 0
    while nx.is_connected(new_graph) == False or topology_generator.check_bridges(
            new_graph) == False or topology_generator.check_min_degree(new_graph) == False:
        # print("graph is connected: {}".format(nx.is_connected(new_graph)))
        # print("graph is bi-connected: {}".format(topology_generator.check_bridges(
        #     new_graph)))
        # print("graph has min degree: {}".format(topology_generator.check_min_degree(new_graph)))
        # print(len(new_graph))
        # print(new_graph.number_of_edges())

        if graph_function is None:
            if fibre_limit is None:
                new_graph, node_order = topology_generator.create_real_based_grid_graph(grid_graph,
                                                                                        E,
                                                                                        database_name="Topology_Data",
                                                                                        sequential_adding=True,
                                                                                        random_start_node=True,
                                                                                        overshoot=True,
                                                                                        remove_C1_C2_edges=True,
                                                                                        SBAG=True,
                                                                                        alpha=_alpha,
                                                                                        max_degree=100,
                                                                                        plot_sequential_graphs=False,
                                                                                        print_probs=False,
                                                                                        ignore_constraints=True,
                                                                                        return_sequence=True
                                                                                        )
            elif fibre_limit is not None:
                total_fibre = 1e13
                while total_fibre >= fibre_limit:
                    new_graph, node_order = topology_generator.create_real_based_grid_graph(grid_graph,
                                                                                            E,
                                                                                            database_name="Topology_Data",
                                                                                            sequential_adding=True,
                                                                                            random_start_node=True,
                                                                                            overshoot=True,
                                                                                            remove_C1_C2_edges=True,
                                                                                            SBAG=True,
                                                                                            alpha=_alpha,
                                                                                            max_degree=100,
                                                                                            plot_sequential_graphs=False,
                                                                                            print_probs=False,
                                                                                            ignore_constraints=True,
                                                                                            return_sequence=True
                                                                                            )
                    total_fibre = Tools.total_fibre_length(new_graph)

        else:
            new_graph = graph_function(**graph_function_args)

    if actor is not None:
        actor.update.remote(1)
    # print("done")
    # DWC = Tools.get_demand_weighted_cost_distance([[new_graph, 1]], [T_C], alpha)[0]
    if not combined_DWC:
        DWC = Tools.get_demand_weighted_cost_distance([[new_graph, 1]], [T_C], alpha)[0]
    elif combined_DWC:
        alpha_DWC = E / len(grid_graph) / (len(grid_graph) - 1) * 2
        DWC_structure = Tools.get_demand_weighted_cost([[new_graph, 0]], [T_C], alpha, penalty_num=1000)[0]
        DWC_distance = Tools.get_demand_weighted_cost_distance([[new_graph, 1]], [T_C], alpha)[0]
        # print("alpha: {} DWC_distance: {} DWC_structure: {}".format(alpha, DWC_distance, DWC_structure))
        DWC = alpha_DWC * DWC_distance + (1 - alpha_DWC) * DWC_structure

    return new_graph, DWC, T_C, gamma, node_order


def DWC_select_graph_generation(graph_list, E=140, alpha=[1], collection=None, db="Topology_Data", write=False,
                                _type=None, purpose=None, notes=None, graph_num=500000, gamma_t=[0.0], hostname="",
                                T_C_list=None, final_graph_num=200,
                                port=0, graph_function=None, graph_function_args=None, _alpha=5, combined_DWC=False,
                                fibre_limit=None, **kwargs):
    grid_graph = graph_list[0][0]

    if T_C_list is None:

        T_C_list = []
        for gamma in gamma_t:
            network = Network.OpticalNetwork(grid_graph, channel_bandwidth=16e9)
            T_C = network.demand.create_locally_skewed_demand(network.graph, gamma)
            T_C_list.append((T_C, gamma))

    # E = 120
    # alpha = [1]
    print("generating tasks")
    for T_C, gamma in T_C_list:
        # for item in T_C:
        #     for row in item:
        #         print(row)
        #         assert type(row) != np.int64
        # print(item)
        # print(type(T_C))
        dwc_select_graphs = parralel_graph_generation_DWC(graph_num, E, grid_graph, T_C, workers=1000,
                                                          hostname=hostname,
                                                          port=port,
                                                          alpha=alpha, _alpha=_alpha, graph_num=final_graph_num,
                                                          graph_function=graph_function,
                                                          graph_function_args=graph_function_args,
                                                          fibre_limit=fibre_limit, combined_DWC=combined_DWC)

        if write:
            for graph, inverse_DWC, node_order in tqdm(dwc_select_graphs, desc="writing graphs"):
                items = [graph, db, collection,
                         _type, purpose, T_C, inverse_DWC, notes,
                         datetime.datetime.utcnow(), gamma, graph_num,
                         str(graph_function), fibre_limit,
                         combined_DWC, Tools.total_fibre_length(graph),
                         str(graph_function_args), node_order] + [value for key, value in kwargs.items()]
                for item in items:
                    if type(item) == np.int64:
                        print(item)
                        exit()

                if type(T_C) == np.ndarray:
                    T_C = T_C.tolist()

                Database.insert_graph(graph, db, collection, node_data=True, use_pickle=True, assert_data=True,
                                         type=_type, purpose=purpose, T_c=T_C, DWC=1 / inverse_DWC, notes=notes,
                                         timestamp=datetime.datetime.utcnow(), gamma=float(gamma), graph_num=graph_num,
                                         graph_function=str(graph_function), fibre_limit=fibre_limit,
                                         combined_DWC=combined_DWC,
                                         total_fibre_length=Tools.total_fibre_length(graph),
                                         graph_function_args=str(graph_function_args), node_order=node_order,
                                         node_sequence="sequential",
                                         **kwargs)
                
@conditional_decorator(ray.remote(num_cpus=1), (not windows))
def ILP_uniform_connections(graph_list=None, T_c=None, max_time=1000, collection=None, db="Topology_Data", threads=10):
    os.environ['GRB_LICENSE_FILE'] = "/home/uceeatz/gurobi-licences/{}/gurobi.lic".format(
        socket.gethostname().split('.')[0])
    for item in graph_list:
        if T_c is not None:
            graph, _id, T_c = item
        else:
            graph, _id = item
        graph = nx.relabel.convert_node_labels_to_integers(graph, first_label=1)
        assert type(graph) == nx.classes.graph.Graph
        network = Network.OpticalNetwork(graph, channel_bandwidth=16e9)
        if T_c is not None:
            rwa_assignment, objective_value = network.rwa.maximise_connection_demand(T_c=T_c, max_time=max_time, e=10,
                                                                                     k=10, _id=_id,
                                                                                     threads=threads)
        else:
            rwa_assignment, objective_value = network.rwa.maximise_uniform_connection_demand(max_time=max_time, e=10,
                                                                                             k=10, _id=_id,
                                                                                             threads=threads)
        rwa_assignment = Tools.write_database_dict(rwa_assignment)
        if T_c is not None:
            Database.update_data_with_id(db, collection, _id, newvals={"$set": {"ILP-connections "
                                                                                   "RWA": rwa_assignment,
                                                                                   "ILP-connections": objective_value}})
        else:
            Database.update_data_with_id(db, collection, _id, newvals={"$set": {"ILP-uniform-connections "
                                                                                   "RWA": rwa_assignment,
                                                                                   "ILP-uniform-connections": objective_value}})


def maximum_throughput_routing(route_function=None, collection=None, query=None, hostname=None, port=None,
                               heuristic=False, ILP=False, ILP_multi_fibre=False, max_time=3 * 3600, max_count=100000,
                               fibres=1,
                               desc=None, skip=0, ILP_threads=1, local=False, insert=False, graph_list=None,
                               bandwidth=32e9, throughput=True, blocking_rate=0, k=20, e=None, ccc=False, InS=False,
                               multigraph=False, **kwargs):
    # try:
    # graph_list = [1]
    ind = 0
    # try:

    # while len(graph_list) != 0:
    # ray.shutdown()

    # graph_list = Database.read_topology_dataset_list("Topology_Data", "MPNN-uniform-55-100-test","T_c",
    #                                                     find_dic={
    #                                                         # "purpose": "ga-analysis",
    #                                                         # "ILP-connections":{"$exists":False},
    #                                                         # "data":"new alpha"
    #                                                     "nodes":{"$gte":55, "$lte":100},
    #                                                         "fibre number":{"$ne":16}
    #                                                     },
    #                                                     parralel=False, max_count=args.mc)

    # parralel_ILP_connections(graph_list[:], collection="ta", max_time= 3*3600, workers=len(graph_list), threads=1, )
    # parralel_ILP_connections(graph_list, collection="ta", max_time=int(3*3600), workers=len(graph_list), threads=4, port=6380, hostname="128.40.43.93")
    # parralel_ILP_throughput(graph_list, collection="Review-Work", max_time=12*3600, workers=len(graph_list), threads=40, e=20, k=20)
    # parralel_heuristic_throughput(graph_list, collection="MPNN-uniform-55-100-test", workers=len(graph_list), route_function="FF-kSP",
    #                               e=20,k=20, m_step=200, channel_bandwidth=32e9, max_count=10, m_start=2000, port=6502,
    #                               hostname="128.40.43.93", fibre_num=16)
    # print("sleeping for: {}h".format(args.sleep))
    # time.sleep(args.sleep*3600)
    print("starting {} simulation".format(desc))
    if graph_list is None:
        graph_list = Database.read_topology_dataset_list("Topology_Data", collection, "T_c",
                                                            find_dic=query,
                                                            parralel=False, max_count=max_count,
                                                            skip=skip, multigraph=multigraph)
        for graph, _id, T_c in graph_list:
            print(graph.edges)

    if len(graph_list) == 0:
        return 0
    if heuristic:

        parralel_heuristic_throughput(graph_list, collection=collection, workers=len(graph_list),
                                      route_function=route_function,
                                      e=20, k=20, m_step=200, channel_bandwidth=32e9, max_count=10,
                                      m_start=2000,
                                      port=port,
                                      hostname=hostname, fibre_num=fibres)
    elif ILP:

        print("bandwidth: {}".format(bandwidth))
        parralel_ILP_connections(graph_list, collection=collection, max_time=max_time, workers=len(graph_list),
                                 threads=ILP_threads, port=port, hostname=hostname, fibre_num=fibres, local=local,
                                 insert=insert, bandwidth=bandwidth, throughput=throughput, blocking_rate=blocking_rate,
                                 k=k, e=e, **kwargs)
    elif ILP_multi_fibre:
        parralel_ILP_multi_fibre(graph_list, collection=collection, max_time=max_time, workers=len(graph_list),
                                 threads=ILP_threads, port=port, hostname=hostname, local=local,
                                 insert=insert, bandwidth=bandwidth, throughput=throughput, fibres=fibres, k=k, e=e,
                                 ccc=ccc, InS=InS, blocking_rate=blocking_rate)