import sys
import traceback
from tqdm import tqdm
import numpy as np
import ast
import socket
import networkx as nx
import time
import datetime
from . import Tools, Topology, Network, NetworkSimulator, Database
from .Routing.Tools import conditional_decorator
import os
from .Routing import ILP
import platform
import ray



def parralel_ILP_uniform_connections(graph_list, max_time=1000, collection="topology-paper", db="Topology_Data",
                                        workers=50, threads=10):
    print(len(graph_list))
    ray.init(address='auto', _redis_password='5241590000000000')
    indeces = Tools.create_start_stop_list(len(graph_list), workers)
    print(indeces)
    results = ray.get([ILP_uniform_connections.remote(
        db=db,
        collection=collection,
        graph_list=graph_list[indeces[ind]:indeces[ind + 1]],
        max_time=max_time, threads=threads) for ind in range(workers)])


def parralel_ILP_connections(graph_list, max_time=1000, collection="topology-paper", db="Topology_Data",
                                workers=50, threads=10, port=6379, hostname="128.40.43.93", fibre_num=1, local=False,
                                insert=False, bandwidth=32e9, throughput=True, blocking_rate=0, k=20, e=None, laptop_run=False, 
                                node_file_start=0.01, weighted=None, span_length_km=80,
                                **kwargs):
    """
    Run ILP connections in parallel using Ray. This ILP runs the ILP optimisation for each graph, which
    maximises the number of connections that can be achieved depending on a specific traffic distribution.

    :param graph_list: List of graphs to process.
    :type graph_list: list
    :param max_time: Maximum time for ILP optimization, defaults to 1000.
    :type max_time: int, optional
    :param collection: Collection name in the database, defaults to "topology-paper".
    :type collection: str, optional
    :param db: Database name, defaults to "Topology_Data".
    :type db: str, optional
    :param workers: Number of parallel workers, defaults to 50.
    :type workers: int, optional
    :param threads: Number of threads for each worker, defaults to 10.
    :type threads: int, optional
    :param port: Port number for Ray, defaults to 6379.
    :type port: int, optional
    :param hostname: Hostname for Ray, defaults to "128.40.43.93".
    :type hostname: str, optional
    :param fibre_num: Number of fibers, defaults to 1.
    :type fibre_num: int, optional
    :param local: Whether to run Ray locally, defaults to False.
    :type local: bool, optional
    :param insert: Whether to insert results into the database, defaults to False.
    :type insert: bool, optional
    :param bandwidth: Bandwidth for each channel, defaults to 32e9.
    :type bandwidth: float, optional
    :param throughput: Whether to calculate throughput, defaults to True.
    :type throughput: bool, optional
    :param blocking_rate: Blocking rate for ILP optimization, defaults to 0.
    :type blocking_rate: float, optional
    :param k: Number of k-shortest paths to calculate, defaults to 20.
    :type k: int, optional
    :param e: Edge list for k-shortest paths calculation, defaults to None.
    :type e: list, optional
    :param laptop_run: Whether to run on a laptop, defaults to False.
    :type laptop_run: bool, optional
    :param node_file_start: Node file start parameter for Gurobi, defaults to 0.01.
    :type node_file_start: float, optional
    :param weighted: Whether to use weighted optimization, defaults to None.
    :type weighted: bool, optional
    :param kwargs: Additional keyword arguments to pass to the ILP_connections function.
    :type kwargs: dict
    """
    # Check if running locally or on a cluster
    if local:
        # Shutdown any existing Ray instances and initialize a new one locally
        ray.shutdown()
        ray.init()
    else:
        # Initialize Ray with the specified hostname and port for the cluster
        ray.init(address='{}:{}'.format(hostname, port), _redis_password='5241590000000000', dashboard_port=8265, 
                ignore_reinit_error=True)

    # Create start and stop indices for dividing the graph list among workers
    indeces = Tools.create_start_stop_list(len(graph_list), workers)

    # Initialize a progress bar for tracking the progress of the workers
    pb = Tools.ProgressBar(workers)
    actor = pb.actor

    # Distribute the ILP_connections tasks to the workers
    results = [ILP_connections.remote(bandwidth=bandwidth,
                                    db=db,
                                    collection=collection,
                                    graph_list=graph_list[indeces[ind]:indeces[ind + 1]],
                                    max_time=max_time, threads=threads, pb_actor=actor, fibre_num=fibre_num,
                                    insert=insert, throughput=throughput, blocking_rate=blocking_rate, k=k, e=e,
                                    laptop_run=laptop_run, node_file_start=node_file_start, weighted=weighted,
                                    span_length_km=span_length_km,
                                    **kwargs) for ind in range(workers)]

    # Print the progress until all tasks are done
    pb.print_until_done()

    # Retrieve the results from the workers
    results = ray.get(results)

@ray.remote(num_cpus=1, memory=10 * 1024 * 1024)
def ILP_connections(graph_list=None, max_time=1000, collection=None, db="Topology_Data",
                    threads=10, throughput=False, pb_actor=None, e=20, k=20, fibre_num=1, bandwidth=32e9,
                    insert=False, blocking_rate=0, laptop_run=False, node_file_start=0.01, weighted=None,
                    node_file_dir="/rdata/ong/gurobi/nodefiles", grb_licence_file="/rdata/ong/gurobi/gurobi.lic",
                    band_selection="C", band_config=None, span_length_km=80, **kwargs):
    """
    Run ILP connections optimization for a list of graphs.

    :param graph_list: List of graphs to process.
    :type graph_list: list
    :param max_time: Maximum time for ILP optimization, defaults to 1000.
    :type max_time: int, optional
    :param collection: Collection name in the database, defaults to None.
    :type collection: str, optional
    :param db: Database name, defaults to "Topology_Data".
    :type db: str, optional
    :param threads: Number of threads for each worker, defaults to 10.
    :type threads: int, optional
    :param throughput: Whether to calculate throughput, defaults to False.
    :type throughput: bool, optional
    :param pb_actor: Progress bar actor for tracking progress, defaults to None.
    :type pb_actor: Tools.ProgressBar.actor, optional
    :param e: Edge list for k-shortest paths calculation, defaults to 20.
    :type e: list, optional
    :param k: Number of k-shortest paths to calculate, defaults to 20.
    :type k: int, optional
    :param fibre_num: Number of fibers, defaults to 1.
    :type fibre_num: int, optional
    :param bandwidth: Bandwidth for each channel, defaults to 32e9.
    :type bandwidth: float, optional
    :param insert: Whether to insert results into the database, defaults to False.
    :type insert: bool, optional
    :param blocking_rate: Blocking rate for ILP optimization, defaults to 0.
    :type blocking_rate: float, optional
    :param laptop_run: Whether to run on a laptop, defaults to False.
    :type laptop_run: bool, optional
    :param node_file_start: Node file start parameter for Gurobi, defaults to 0.01.
    :type node_file_start: float, optional
    :param weighted: Whether to use weighted optimization, defaults to None.
    :type weighted: bool, optional
    :param node_file_dir: Directory for Gurobi node files, defaults to "/scratch/datasets/gurobi/nodefiles".
    :type node_file_dir: str, optional
    :param kwargs: Additional keyword arguments to pass to the ILP_connections function.
    :type kwargs: dict
    :return: None
    """
    try:
        if laptop_run:
            # Set environment variables for Gurobi license and node file directory for laptop run
            os.environ['GRB_LICENSE_FILE'] = "/Users/robin/Documents/network-code/gurobi-licence/gurobi.lic"
            node_file_dir = "/Users/robin/Documents/network-code/nodefiles"
        else:
            # Set environment variables for Gurobi license and node file directory for server run
            os.environ['GRB_LICENSE_FILE'] = grb_licence_file
            node_file_dir = node_file_dir

        # Iterate over each graph in the graph list
        for graph, _id, T_c in graph_list:
            # Relabel graph node labels to start from 1
            graph = nx.relabel.convert_node_labels_to_integers(graph, first_label=1)

            # Ensure the graph is of the correct type and is connected
            assert type(graph) == nx.classes.graph.Graph
            assert nx.is_connected(graph) == True
            
            # Get band configuration
            if band_config is None:
                # Default C band configuration
                B_o = 5e12  # 5 THz for C band
                wavelength_start_nm = 1530
                wavelength_width_nm = 40.049
                RefLambda_nm = 1550
                Cr = 0
            else:
                B_o = band_config['B_o_THz'] * 1e12  # Convert THz to Hz
                wavelength_start_nm = band_config['wavelength_start_nm']
                wavelength_width_nm = band_config['wavelength_width_nm']
                RefLambda_nm = band_config['RefLambda_nm']
                Cr = band_config['Cr']
            
            # Initialize the optical network with the given graph and parameters
            network = Network.OpticalNetwork(graph, B_o=B_o, channel_bandwidth=bandwidth, fibre_num=1, span_length_km=span_length_km)
            network.routing_channels = fibre_num*network.routing_channels
            print("routing channels: {}".format(network.routing_channels))
            print("band selection: {}".format(band_selection))
            
            # Configure physical layer for selected band
            network.physical_layer.assign_physical_wavelengths(
                channels=network.channels,
                wavelength_start_nm=wavelength_start_nm,
                wavelength_width_nm=wavelength_width_nm
            )
            # Set RefLambda and Cr for NLI calculation
            network.physical_layer.RefLambda = RefLambda_nm * 1e-9  # Convert nm to m
            network.physical_layer.Cr = Cr
            # Start the timer for optimization
            time_start = time.perf_counter()

            # Run the ILP optimization to maximize connection demand
            data = network.rwa.maximise_connection_demand(T_c=T_c, max_time=max_time,
                                                        e=e,
                                                        k=k, _id=_id,
                                                        threads=threads,
                                                        node_file_dir=node_file_dir,
                                                        node_file_start=node_file_start,
                                                        emphasis=0, weighted=weighted,
                                                        max_solutions=100, blocking_rate=blocking_rate,
                                                        fibre_num=fibre_num, channels=network.channels)
            print(data)
            # Calculate the time taken for optimization
            time_taken = time.perf_counter() - time_start

            if fibre_num > 1 and throughput:
                try:
                    # Convert RWA to multi-fibre if more than one fibre is used
                    rwa_assignment = Tools.convert_rwa_to_multi_fibre(data["rwa"], fibre_num, network.routing_channels)
                except Exception as err:
                    traceback.print_exc()

                max_capacity = 0
                rwa_write = []
                # print("calculating throughput")
                for i in range(fibre_num):
                    print(i)
                    network.physical_layer.add_uniform_launch_power_to_links(int(network.channels))
                    network.physical_layer.add_wavelengths_to_links(rwa_assignment[i])
                    network.physical_layer.add_non_linear_NSR_to_links(channel_bandwidth=bandwidth, 
                                                                       channels_full=int(network.channels))
                    max_capacity += network.physical_layer.get_lightpath_capacities_PLI(rwa_assignment[i])[0]
                    # rwa_write.append(Tools.write_database_dict(rwa_assignment[i]))
                rwa_write = Tools.write_database_dict(data["rwa"])
            elif fibre_num == 1 and throughput:
                rwa_write = Tools.write_database_dict(data["rwa"])
                network.physical_layer.add_uniform_launch_power_to_links(network.channels)
                network.physical_layer.add_wavelengths_to_links(data["rwa"])
                network.physical_layer.add_non_linear_NSR_to_links(channel_bandwidth=bandwidth,
                                                                channels_full=network.channels)
                max_capacity = network.physical_layer.get_lightpath_capacities_PLI(data["rwa"])[0]
            else:
                rwa_write = Tools.write_database_dict(data["rwa"])

            if insert and not throughput:
                try:
                    # Insert the graph and optimization results into the database
                    Database.insert_graph(graph, db, collection, use_pickle=True,
                                        **{"ILP-connections RWA": rwa_write,
                                            "ILP-connections": data["objective"],
                                            "ILP-connections gap": data["gap"],
                                            "ILP-connections data written": 1,
                                            "data written ga": 1,
                                            "ILP-connections time": time_taken,
                                            "ILP-connections status": data["status"].value,
                                            "ILP-connections timestamp": datetime.datetime.utcnow(),
                                            "ILP-connections e": e,
                                            "ILP-connections k": k,
                                            "ILP-connections emphasis": 0,
                                            "ILP-connections max time": max_time,
                                            "ILP-connections channel bandwidth": float(network.channel_bandwidth * fibre_num),
                                            "ILP-connections channels": int(network.channels / fibre_num),
                                            "ILP-connections routing channels": int(network.routing_channels),
                                            "ILP-connections fibre number": fibre_num,
                                            "ILP-connections blocking rate": blocking_rate,
                                            "ILP-connections assigned": data["connections assigned"],
                                            "ILP-connections M": data["M"],
                                            "rwa": rwa_assignment,
                                            **kwargs})
                except Exception as err:
                    exit()
            elif not insert and not throughput:
                # Update the graph and optimization results in the database
                Database.update_data_with_id(db, collection, _id,
                                            newvals={"$set": {"ILP-connections RWA": rwa_write,
                                                            "ILP-connections": data["objective"],
                                                            "ILP-connections gap": data["gap"],
                                                            "ILP-connections data written": 1,
                                                            "data written ga": 1,
                                                            "ILP-connections time": time_taken,
                                                            "ILP-connections status": data["status"].value,
                                                            "ILP-connections timestamp": datetime.datetime.utcnow(),
                                                            "ILP-connections e": e,
                                                            "ILP-connections k": k,
                                                            "ILP-connections emphasis": 0,
                                                            "ILP-connections max time": max_time,
                                                            "ILP-connections channel bandwidth": float(network.channel_bandwidth),
                                                            "ILP-connections channels": int(network.channels),
                                                            "ILP-connections routing channels": int(network.routing_channels),
                                                            "ILP-connections fibre number": fibre_num,
                                                            "ILP-connections blocking rate": blocking_rate,
                                                            "ILP-connections assigned": data["connections assigned"],
                                                            "ILP-connections M": data["M"],
                                                            **kwargs
                                                            }})

            if throughput:
                if insert:
                    # Insert the graph and throughput results into the database
                    Database.insert_graph(graph, db, collection, use_pickle=True,
                                        **{"ILP-connections RWA": rwa_write,
                                            "ILP-connections": data["objective"],
                                            "ILP-connections gap": data["gap"],
                                            "ILP-connections throughput written": 1,
                                            "ILP-connections status": data["status"].value,
                                            "ILP-connections Capacity": max_capacity,
                                            "ILP-connections total connections": np.ceil(
                                                np.array(T_c) * data["objective"]).sum(),
                                            "ILP-connections timestamp": datetime.datetime.utcnow(),
                                            "ILP-connections e": e,
                                            "ILP-connections k": k,
                                            "ILP-connections emphasis": 0,
                                            "ILP-connections max time": max_time,
                                            "ILP-connections channel bandwidth": float(network.channel_bandwidth),
                                            "ILP-connections channels": int(network.channels),
                                            "ILP-connections routing channels": int(network.routing_channels),
                                            "ILP-connections launch power type": "uniform",
                                            "ILP-connections launch power": 0,
                                            "ILP-connections launch power units": "dBm",
                                            "ILP-connections fibre number": fibre_num,
                                            "T_c": T_c,
                                            "graph_id": _id,
                                            "ILP-connections blocking rate": blocking_rate,
                                            "ILP-connections assigned": data["connections assigned"],
                                            "ILP-connections M": data["M"],
                                            **kwargs
                                            })
                else:
                    # Update the graph and throughput results in the database
                    Database.update_data_with_id(db, collection, _id,
                                                newvals={"$set": {"ILP-connections RWA": rwa_write,
                                                                "ILP-connections": sum([1 for key in rwa_write for path in rwa_write[key]]),
                                                                "ILP-connections gap": data["gap"],
                                                                "ILP-connections throughput written": 1,
                                                                "ILP-connections status": data["status"].value,
                                                                "ILP-connections Capacity": max_capacity,
                                                                "ILP-connections timestamp": datetime.datetime.utcnow(),
                                                                "ILP-connections e": e,
                                                                "ILP-connections k": k,
                                                                "ILP-connections emphasis": 0,
                                                                "ILP-connections max time": max_time,
                                                                "ILP-connections channel bandwidth": int(network.channel_bandwidth),
                                                                "ILP-connections channels": int(network.channels),
                                                                "ILP-connections routing channels": int(network.routing_channels),
                                                                "ILP-connections launch power type": "uniform",
                                                                "ILP-connections launch power": 0,
                                                                "ILP-connections launch power units": "dBm",
                                                                "ILP-connections fibre number": int(fibre_num),
                                                                "ILP-connections blocking rate": float(blocking_rate),
                                                                "ILP-connections assigned": int(data["connections assigned"]),
                                                                "ILP-connections M": int(data["M"]),
                                                                **kwargs
                                                                }})
                    Database.update_data_with_id(db, collection, _id,
                                                newvals={
                                                    "$set": {
                                                        "ILP-connections timestamp": datetime.datetime.utcnow()}})

            if pb_actor:
                # Update the progress bar
                pb_actor.update.remote(1)
    except Exception as error:
        Database.update_data_with_id(db, collection, _id,
                                newvals={"$set": {"error occurred": 1,
                                                    "error": str(error),
                                                    "error host": str(socket.gethostname())}})
        traceback.print_exc()
        return None

def parralel_ILP_multi_fibre(graph_list, max_time=1000, collection="topology-paper", db="Topology_Data",
                                workers=50, threads=10, port=6379, hostname="128.40.43.93", fibre_num=1, local=False,
                                insert=False, bandwidth=32e9, throughput=True, fibres=6, k=20, e=None, ccc=False,
                                InS=False,
                                blocking_rate=0):
    """
    Run ILP multi-fibre optimization in parallel using Ray.

    :param graph_list: List of graphs to process.
    :type graph_list: list
    :param max_time: Maximum time for ILP optimization, defaults to 1000.
    :type max_time: int, optional
    :param collection: Collection name in the database, defaults to "topology-paper".
    :type collection: str, optional
    :param db: Database name, defaults to "Topology_Data".
    :type db: str, optional
    :param workers: Number of parallel workers, defaults to 50.
    :type workers: int, optional
    :param threads: Number of threads for each worker, defaults to 10.
    :type threads: int, optional
    :param port: Port number for Ray, defaults to 6379.
    :type port: int, optional
    :param hostname: Hostname for Ray, defaults to "128.40.43.93".
    :type hostname: str, optional
    :param fibre_num: Number of fibers, defaults to 1.
    :type fibre_num: int, optional
    :param local: Whether to run Ray locally, defaults to False.
    :type local: bool, optional
    :param insert: Whether to insert results into the database, defaults to False.
    :type insert: bool, optional
    :param bandwidth: Bandwidth for each channel, defaults to 32e9.
    :type bandwidth: float, optional
    :param throughput: Whether to calculate throughput, defaults to True.
    :type throughput: bool, optional
    :param fibres: Number of fibres, defaults to 6.
    :type fibres: int, optional
    :param k: Number of k-shortest paths to calculate, defaults to 20.
    :type k: int, optional
    :param e: Edge list for k-shortest paths calculation, defaults to None.
    :type e: list, optional
    :param ccc: Whether to use ccc optimization, defaults to False.
    :type ccc: bool, optional
    :param InS: Whether to use independent switching optimization, defaults to False.
    :type InS: bool, optional
    :param blocking_rate: Blocking rate for ILP optimization, defaults to 0.
    :type blocking_rate: float, optional
    """
    # Check if running locally or on a cluster
    if local:
        # Shutdown any existing Ray instances and initialize a new one locally
        ray.shutdown()
        ray.init()
    else:
        # Initialize Ray with the specified hostname and port for the cluster
        ray.init(address='{}:{}'.format(hostname, port), _redis_password='5241590000000000', dashboard_port=8265)

    # Create start and stop indices for dividing the graph list among workers
    indeces = Tools.create_start_stop_list(len(graph_list), workers)

    # Initialize a progress bar for tracking the progress of the workers
    pb = Tools.ProgressBar(workers)
    actor = pb.actor

    # Distribute the ILP_multi_fibre tasks to the workers
    results = [ILP_multi_fibre.remote(bandwidth=bandwidth,
                                    db=db,
                                    collection=collection,
                                    graph_list=graph_list[indeces[ind]:indeces[ind + 1]],
                                    max_time=max_time, threads=threads, pb_actor=actor, fibre_num=fibre_num,
                                    insert=insert, throughput=throughput, fibres=fibres, k=k, e=e,
                                    ccc=ccc, InS=InS, blocking_rate=blocking_rate) for ind in range(workers)]

    # Print the progress until all tasks are done
    pb.print_until_done()

    # Retrieve the results from the workers
    results = ray.get(results)

@ray.remote(num_cpus=1, memory=5000 * 1024 * 1024)
def ILP_multi_fibre(graph_list=None, max_time=1000, collection=None, db="Topology_Data",
                    threads=10, throughput=False, pb_actor=None, e=20, k=20, fibre_num=1, bandwidth=32e9,
                    insert=False, blocking_rate=0, fibres=6, ccc=False, InS=False, 
                    node_file_dir="/rdata/ong/gurobi/nodefiles", grb_licence_file="/rdata/ong/gurobi/gurobi.lic",
                    **kwargs):
    """
    Run ILP multi-fibre optimization for a list of graphs.

    :param graph_list: List of graphs to process.
    :type graph_list: list
    :param max_time: Maximum time for ILP optimization, defaults to 1000.
    :type max_time: int, optional
    :param collection: Collection name in the database, defaults to None.
    :type collection: str, optional
    :param db: Database name, defaults to "Topology_Data".
    :type db: str, optional
    :param threads: Number of threads for each worker, defaults to 10.
    :type threads: int, optional
    :param throughput: Whether to calculate throughput, defaults to False.
    :type throughput: bool, optional
    :param pb_actor: Progress bar actor for tracking progress, defaults to None.
    :type pb_actor: Tools.ProgressBar.actor, optional
    :param e: Edge list for k-shortest paths calculation, defaults to 20.
    :type e: list, optional
    :param k: Number of k-shortest paths to calculate, defaults to 20.
    :type k: int, optional
    :param fibre_num: Number of fibers, defaults to 1.
    :type fibre_num: int, optional
    :param bandwidth: Bandwidth for each channel, defaults to 32e9.
    :type bandwidth: float, optional
    :param insert: Whether to insert results into the database, defaults to False.
    :type insert: bool, optional
    :param blocking_rate: Blocking rate for ILP optimization, defaults to 0.
    :type blocking_rate: float, optional
    :param fibres: Number of fibres, defaults to 6.
    :type fibres: int, optional
    :param ccc: Whether to use ccc optimization, defaults to False.
    :type ccc: bool, optional
    :param InS: Whether to use Indepedent switching optimization, defaults to False.
    :type InS: bool, optional
    :param kwargs: Additional keyword arguments to pass to the ILP_multi_fibre function.
    :type kwargs: dict
    :return: None
    """
    try:
        # Set environment variables for Gurobi license and node file directory based on the hostname
        if socket.gethostname() == "MacBook-Pro":
            os.environ['GRB_LICENSE_FILE'] = "/Users/robin/y/gurobi.lic"
            node_file_dir = "/Users/robin/OneDrive/OneDrive - University College London/Code/PycharmProjects/networktoolbox/scripts/nodefiles"
        else:
            os.environ['GRB_LICENSE_FILE'] = grb_licence_file
            node_file_dir = node_file_dir

        # Iterate over each graph in the graph list
        for graph, _id, T_c in graph_list:
            # Relabel graph node labels to start from 1 and convert to undirected
            graph = nx.relabel.convert_node_labels_to_integers(graph, first_label=1)
            graph = graph.to_undirected()

            # Ensure the graph is of the correct type and is connected
            assert type(graph) == nx.classes.graph.Graph or type(graph) == nx.classes.multigraph.MultiGraph
            assert nx.is_connected(graph) == True

            # Initialize the optical network with the given graph and parameters
            network = Network.OpticalNetwork(graph, channel_bandwidth=bandwidth, fibre_num=fibre_num)

            # Start the timer for optimization
            time_start = time.perf_counter()

            # Run the ILP optimization to maximize connection demand for multi-fibre
            data = network.rwa.maximise_connection_demand_multi_fibre(T_c=T_c, max_time=max_time,
                                                                    e=e,
                                                                    k=k, _id=_id,
                                                                    threads=threads,
                                                                    node_file_dir=node_file_dir,
                                                                    node_file_start=0.001,
                                                                    emphasis=0,
                                                                    max_solutions=100,
                                                                    fibres=fibres, ccc=ccc, InS=InS,
                                                                    blocking_rate=blocking_rate)

            # Calculate the time taken for optimization
            time_taken = time.perf_counter() - time_start

            # Convert the RWA data to a format suitable for database insertion
            rwa_write = Tools.write_database_dict(data["rwa"])

            # Update the database with the optimization results
            if not insert:
                Database.update_data_with_id(db, collection, _id,
                                            newvals={"$set": {"ILP-connections-multi RWA": rwa_write,
                                                            "ILP-connections-multi": data["objective"],
                                                            "ILP-connections-multi gap": data["gap"],
                                                            "ILP-connections-multi data written": 1,
                                                            "ILP-connections-multi time": time_taken,
                                                            "ILP-connections-multi status": data["status"].value,
                                                            "ILP-connections-multi timestamp": datetime.datetime.utcnow(),
                                                            "ILP-connections-multi e": e,
                                                            "ILP-connections-multi k": k,
                                                            "ILP-connections-multi emphasis": 0,
                                                            "ILP-connections-multi max solutions": 100,
                                                            "ILP-connections-multi node file start": 0.001,
                                                            "ILP-connections-multi node file dir": node_file_dir,
                                                            "ILP-connections-multi threads": threads,
                                                            "ILP-connections-multi max time": max_time,
                                                            "ILP-connections-multi channel bandwidth": network.channel_bandwidth,
                                                            "ILP-connections-multi channels": network.channels,
                                                            "ILP-connections-multi routing channels": network.routing_channels,
                                                            "ILP-connections-multi fibre number": fibres,
                                                            "ILP-connections-multi blocking rate": blocking_rate,
                                                            "ILP-connections-multi assigned": data["connections assigned"],
                                                            "ILP-connections-multi M": data["M"],
                                                            "ILP-connections-multi D": data["D"],
                                                            **kwargs
                                                            }
                                                    })
            else:
                Database.insert_graph(graph, db, collection, use_pickle=True,
                                    **{"ILP-connections-multi RWA": rwa_write,
                                        "ILP-connections-multi": data["objective"],
                                        "ILP-connections-multi gap": data["gap"],
                                        "ILP-connections-multi data written": 1,
                                        "ILP-connections-multi time": time_taken,
                                        "ILP-connections-multi status": data["status"].value,
                                        "ILP-connections-multi timestamp": datetime.datetime.utcnow(),
                                        "ILP-connections-multi e": e,
                                        "ILP-connections-multi k": k,
                                        "ILP-connections-multi emphasis": 0,
                                        "ILP-connections-multi max solutions": 100,
                                        "ILP-connections-multi node file start": 0.001,
                                        "ILP-connections-multi node file dir": node_file_dir,
                                        "ILP-connections-multi threads": threads,
                                        "ILP-connections-multi max time": max_time,
                                        "ILP-connections-multi channel bandwidth": network.channel_bandwidth,
                                        "ILP-connections-multi channels": network.channels,
                                        "ILP-connections-multi routing channels": network.routing_channels,
                                        "ILP-connections-multi fibre number": fibres,
                                        "ILP-connections-multi assigned": data["connections assigned"],
                                        "ILP-connections-multi blocking rate": blocking_rate,
                                        "ILP-connections-multi M": data["M"],
                                        "ILP-connections-multi D": data["D"],
                                        **kwargs
                                        })

            # Update the progress bar
            if pb_actor:
                pb_actor.update.remote(1)

    except Exception as error:
        Database.update_data_with_id(db, collection, _id,
                                newvals={"$set": {"error occurred": 1,
                                                    "error": str(error),
                                                    "error host": str(socket.gethostname())}})
        traceback.print_exc()
        return None



def parralel_ILP_min_path(graph_list, max_time=1000, collection="topology-paper", db="Topology_Data",
                            workers=50, threads=10):
    """
    Run ILP optimization for minimum path in parallel using Ray.

    :param graph_list: List of graphs to process.
    :type graph_list: list
    :param max_time: Maximum time for ILP optimization, defaults to 1000.
    :type max_time: int, optional
    :param collection: Collection name in the database, defaults to "topology-paper".
    :type collection: str, optional
    :param db: Database name, defaults to "Topology_Data".
    :type db: str, optional
    :param workers: Number of parallel workers, defaults to 50.
    :type workers: int, optional
    :param threads: Number of threads for each worker, defaults to 10.
    :type threads: int, optional
    """

    # Initialize Ray with the specified hostname and port for the cluster
    ray.init(address='auto', _redis_password='5241590000000000', dashboard_port=8265)

    # Create start and stop indices for dividing the graph list among workers
    indeces = Tools.create_start_stop_list(len(graph_list), workers)

    # Distribute the ILP_min_path tasks to the workers and retrieve the results
    results = ray.get([ILP_min_path.remote(
        db=db,
        collection=collection,
        graph_list=graph_list[indeces[ind]:indeces[ind + 1]],
        max_time=max_time, threads=threads, throughput=True) for ind in range(workers)])
    

@ray.remote(num_cpus=1, memory=3000 * 1024 * 1024)
def ILP_min_path(graph_list=None, max_time=1000, collection=None, db="Topology_Data",
                 threads=10, throughput=False, bandwidth=50e9,
                 node_file_dir="/rdata/ong/gurobi/nodefiles", grb_licence_file="/rdata/ong/gurobi/gurobi.lic"):
    """
    Run ILP optimization to minimize the total path length for a list of graphs.

    :param graph_list: List of graphs to process.
    :type graph_list: list
    :param max_time: Maximum time for ILP optimization, defaults to 1000.
    :type max_time: int, optional
    :param collection: Collection name in the database, defaults to None.
    :type collection: str, optional
    :param db: Database name, defaults to "Topology_Data".
    :type db: str, optional
    :param threads: Number of threads for each worker, defaults to 10.
    :type threads: int, optional
    :param throughput: Whether to calculate throughput, defaults to False.
    :type throughput: bool, optional
    :return: None
    """
    # Set environment variables for Gurobi license and node file directory based on the hostname
    if socket.gethostname() == "MacBook-Pro":
        os.environ['GRB_LICENSE_FILE'] = "/Users/robin/y/gurobi.lic"
        node_file_dir = "/Users/robin/OneDrive/OneDrive - University College London/Code/PycharmProjects/networktoolbox/scripts/nodefiles"
    else:
        os.environ['GRB_LICENSE_FILE'] = grb_licence_file
        node_file_dir = node_file_dir

    # Iterate over each graph in the graph list
    for graph, _id, T_c in graph_list:
        # Relabel graph node labels to start from 1
        graph = nx.relabel.convert_node_labels_to_integers(graph, first_label=1)

        # Ensure the graph is of the correct type
        assert type(graph) == nx.classes.graph.Graph

        # Initialize the optical network with the given graph and parameters
        network = Network.OpticalNetwork(graph, channel_bandwidth=bandwidth)

        try:
            # Start the timer for optimization
            time_start = time.perf_counter()

            # Run the ILP optimization to minimize the total path length
            data = network.rwa.minimise_total_path_length(T_c=T_c, max_time=max_time,
                                                          e=20,
                                                          k=20, _id=_id,
                                                          threads=threads,
                                                          node_file_dir=node_file_dir,
                                                          node_file_start=0.001,
                                                          emphasis=0,
                                                          max_solutions=100)

            # Calculate the time taken for optimization
            time_taken = time.perf_counter() - time_start

            # Convert the RWA data to a format suitable for database insertion
            rwa_assignment = Tools.write_database_dict(data["rwa"])

            # Update the database with the optimization results
            Database.update_data_with_id(db, collection, _id,
                                         newvals={"$set": {"ILP-min-path RWA": rwa_assignment,
                                                           "ILP-min-path": data["objective"],
                                                           "ILP-min-path gap": data["gap"],
                                                           "ILP-min-path data written": 1,
                                                           "ILP-min-path time": time_taken,
                                                           "ILP-min-path status": data["status"].value}})

            if throughput:
                # Add uniform launch power to links and wavelengths to links
                network.physical_layer.add_uniform_launch_power_to_links(network.channels)
                network.physical_layer.add_wavelengths_to_links(data["rwa"])
                network.physical_layer.add_non_linear_NSR_to_links()

                # Calculate the maximum capacity and node pair capacities
                max_capacity = network.physical_layer.get_lightpath_capacities_PLI(data["rwa"])
                node_pair_capacities = {str(key): value for key, value in max_capacity[2].items()}

                # Update the database with the throughput results
                Database.update_data_with_id(db, collection, _id,
                                             newvals={"$set": {"ILP-min-path RWA": rwa_assignment,
                                                               "ILP-min-path": data["objective"],
                                                               "ILP-min-path gap": data["gap"],
                                                               "ILP-min-path throughput written": 1,
                                                               "ILP-min-path status": data["status"].value,
                                                               "ILP-min-path node pair capacities": node_pair_capacities,
                                                               "ILP-min-path Capacity": max_capacity[0]}})
        except Exception as error:
            # Handle any errors that occur during optimization
            print(error)
            Database.update_data_with_id(db, collection, _id,
                                         newvals={"$set": {"error occurred": 1,
                                                           "error": str(error),
                                                           "error host": str(socket.gethostname())}})
            traceback.print_exc()
            continue


def parralel_ILP_wav_req(graph_list, max_time=1000, collection="topology-paper", db="Topology_Data", workers=10,
                    threads=10, k=10, e=10, local=False, port=6379):
    """
    Run ILP wavelength requirement optimization in parallel using Ray.

    :param graph_list: List of graphs to process.
    :type graph_list: list
    :param max_time: Maximum time for ILP optimization, defaults to 1000.
    :type max_time: int, optional
    :param collection: Collection name in the database, defaults to "topology-paper".
    :type collection: str, optional
    :param db: Database name, defaults to "Topology_Data".
    :type db: str, optional
    :param workers: Number of parallel workers, defaults to 10.
    :type workers: int, optional
    :param threads: Number of threads for each worker, defaults to 10.
    :type threads: int, optional
    :param k: Number of k-shortest paths to calculate, defaults to 10.
    :type k: int, optional
    :param e: Edge list for k-shortest paths calculation, defaults to 10.
    :type e: list, optional
    :param local: Whether to run Ray locally, defaults to False.
    :type local: bool, optional
    :param port: Port number for Ray, defaults to 6379.
    :type port: int, optional
    """

    # Initialize Ray based on whether running locally or on a cluster
    if local:
        ray.init()
    else:
        ray.init(address='128.40.41.48:{}'.format(port), _redis_password='5241590000000000', dashboard_port=8265)

    # Create start and stop indices for dividing the graph list among workers
    indeces = Tools.create_start_stop_list(len(graph_list), workers)

    # Distribute the ILP_wave_req tasks to the workers and retrieve the results
    results = ray.get([ILP_wave_req.remote(
        db=db,
        collection=collection,
        graph_list=graph_list[indeces[ind]:indeces[ind + 1]],
        max_time=max_time, threads=threads, k=k, e=e) for ind in range(workers)])

@ray.remote(num_cpus=1, memory=3000 * 1024 * 1024)
def ILP_wave_req(graph_list=None, max_time=1000, collection=None, db="Topology_Data",
                 threads=10, e=10, k=10, bandwidth=50e9,
                 node_file_dir="/rdata/ong/gurobi/nodefiles", grb_licence_file="/rdata/ong/gurobi/gurobi.lic",):
    """
    Run ILP wavelength requirement optimization for a list of graphs.

    :param graph_list: List of graphs to process.
    :type graph_list: list
    :param max_time: Maximum time for ILP optimization, defaults to 1000.
    :type max_time: int, optional
    :param collection: Collection name in the database, defaults to None.
    :type collection: str, optional
    :param db: Database name, defaults to "Topology_Data".
    :type db: str, optional
    :param threads: Number of threads for each worker, defaults to 10.
    :type threads: int, optional
    :param e: Edge list for k-shortest paths calculation, defaults to 10.
    :type e: list, optional
    :param k: Number of k-shortest paths to calculate, defaults to 10.
    :type k: int, optional
    :return: None
    """
    # Set environment variables for Gurobi license and node file directory
    os.environ['GRB_LICENSE_FILE'] = grb_licence_file
    node_file_dir = node_file_dir
    # Iterate over each graph in the graph list
    for graph, _id in graph_list:
        try:
            # Relabel graph node labels to start from 1
            graph = nx.relabel.convert_node_labels_to_integers(graph, first_label=1)

            # Ensure the graph is of the correct type
            assert type(graph) == nx.classes.graph.Graph

            # Initialize the optical network with the given graph and parameters
            network = Network.OpticalNetwork(graph, channel_bandwidth=bandwidth)

            # Start the timer for optimization
            time_start = time.perf_counter()
            print("starting wavelength requirement ILP")

            # Run the ILP optimization to minimize the wavelength requirement
            data = network.rwa.static_ILP(min_wave=True, max_time=max_time, e=e, k=k, threads=threads,
                                          node_file_start=0.01, node_file_dir=node_file_dir)

            # Calculate the time taken for optimization
            time_taken = time.perf_counter() - time_start

            # Convert the RWA data to a format suitable for database insertion
            rwa_assignment = Tools.write_database_dict(data["rwa"])

            # Update the database with the optimization results
            Database.update_data_with_id(db, collection, _id, newvals={"$set": {"ILP-wav-req RWA": rwa_assignment,
                                                                                 "wavelength requirement": data[
                                                                                     "objective"],
                                                                                 "ILP-wav-req status": data[
                                                                                     "status"].value,
                                                                                 "ILP-wav-req gap": data["gap"],
                                                                                 "ILP-wav-req time": time_taken,
                                                                                 "ILP-wav-req data written": 1,
                                                                                 "ILP-wav-req timestamp": datetime.datetime.utcnow()}})
        except Exception as error:
            # Handle any errors that occur during optimization
            print(error)
            Database.update_data_with_id(db, collection, _id,
                                         newvals={"$set": {"error occurred": 1,
                                                           "error": str(error),
                                                           "error host": str(socket.gethostname())}})
            traceback.print_exc()

def parralel_LP_connections_edge_bound(graph_list, max_time=1000, collection="topology-paper", db="Topology_Data",
                                workers=50, threads=10, port=6379, hostname="128.40.43.93", fibre_num=1, local=False,
                                insert=False, bandwidth=32e9, throughput=True, blocking_rate=0, k=20, e=None,
                                laptop_run=False, channels=None,
                                **kwargs):
    """
    Run parallel optimization to calculate the maximum achievable throughput, in terms of maximum number
    of connections allocatable. This runs a linear program to find the proportion of paths p_sdk,
    that can be allocated to each edge, such that the total number of connections is maximized. This formulation
    uses the edge-bound as detailed in Chapter 4 of Robin Matzner Thesis.

    :param graph_list: List of graphs to process.
    :type graph_list: list
    :param max_time: Maximum time for ILP optimization, defaults to 1000.
    :type max_time: int, optional
    :param collection: Collection name in the database, defaults to "topology-paper".
    :type collection: str, optional
    :param db: Database name, defaults to "Topology_Data".
    :type db: str, optional
    :param workers: Number of parallel workers, defaults to 50.
    :type workers: int, optional
    :param threads: Number of threads for each worker, defaults to 10.
    :type threads: int, optional
    :param port: Port number for Ray, defaults to 6379.
    :type port: int, optional
    :param hostname: Hostname for Ray, defaults to "128.40.43.93".
    :type hostname: str, optional
    :param fibre_num: Number of fibers, defaults to 1.
    :type fibre_num: int, optional
    :param local: Whether to run Ray locally, defaults to False.
    :type local: bool, optional
    :param insert: Whether to insert results into the database, defaults to False.
    :type insert: bool, optional
    :param bandwidth: Bandwidth for each channel, defaults to 32e9.
    :type bandwidth: float, optional
    :param throughput: Whether to calculate throughput, defaults to True.
    :type throughput: bool, optional
    :param blocking_rate: Blocking rate for ILP optimization, defaults to 0.
    :type blocking_rate: float, optional
    :param k: Number of k-shortest paths to calculate, defaults to 20.
    :type k: int, optional
    :param e: Edge list for k-shortest paths calculation, defaults to None.
    :type e: list, optional
    :param laptop_run: Whether to run on a laptop, defaults to False.
    :type laptop_run: bool, optional
    :param channels: Number of channels, defaults to None.
    :type channels: int, optional
    :param kwargs: Additional keyword arguments to pass to the calculate_max_psdk_edge_bound function.
    :type kwargs: dict
    """

    # Shutdown any existing Ray instances and initialize a new one locally
    ray.shutdown()
    ray.init()

    # Create start and stop indices for dividing the graph list among workers
    indeces = Tools.create_start_stop_list(len(graph_list), workers)

    # Initialize a progress bar for tracking the progress of the workers
    pb = Tools.ProgressBar(workers)
    actor = pb.actor

    # Distribute the calculate_max_psdk_edge_bound tasks to the workers
    results = [LP_connections_edge_bound.remote(bandwidth=bandwidth,
                                                    db=db,
                                                    collection=collection,
                                                    graph_list=graph_list[indeces[ind]:indeces[ind + 1]],
                                                    max_time=max_time, threads=threads, pb_actor=actor, fibre_num=fibre_num,
                                                    insert=insert, throughput=throughput, blocking_rate=blocking_rate, k=k, e=e,
                                                    laptop_run=laptop_run, channels=channels,
                                                    **kwargs) for ind in range(workers)]

    # Print the progress until all tasks are done
    pb.print_until_done()

    # Retrieve the results from the workers
    results = ray.get(results)




@ray.remote(num_cpus=1, memory=10 * 1024 * 1024)
def LP_connections_edge_bound(graph_list=None, max_time=1000, collection=None, db="Topology_Data",
                    threads=10, throughput=False, pb_actor=None, e=20, k=20, bandwidth=32e9,
                    insert=False, laptop_run=False, channels=None, 
                    node_file_dir="/rdata/ong/gurobi/nodefiles", grb_licence_file="/rdata/ong/gurobi/gurobi.lic",
                    **kwargs):
    """
    Run optimization to calculate the maximum achievable throughput, in terms of maximum number
    of connections allocatable. This runs a linear program to find the proportion of paths p_sdk,
    that can be allocated to each edge, such that the total number of connections is maximized. This formulation
    uses the edge-bound as detailed in Chapter 4 of Robin Matzner Thesis.

    :param graph_list: List of graphs to process.
    :type graph_list: list
    :param max_time: Maximum time for LP optimization, defaults to 1000.
    :type max_time: int, optional
    :param collection: Collection name in the database, defaults to None.
    :type collection: str, optional
    :param db: Database name, defaults to "Topology_Data".
    :type db: str, optional
    :param threads: Number of threads for each worker, defaults to 10.
    :type threads: int, optional
    :param throughput: Whether to calculate throughput, defaults to False.
    :type throughput: bool, optional
    :param pb_actor: Progress bar actor for tracking progress, defaults to None.
    :type pb_actor: Tools.ProgressBar.actor, optional
    :param e: Edge list for k-shortest paths calculation, defaults to 20.
    :type e: list, optional
    :param k: Number of k-shortest paths to calculate, defaults to 20.
    :type k: int, optional
    :param bandwidth: Bandwidth for each channel, defaults to 32e9.
    :type bandwidth: float, optional
    :param insert: Whether to insert results into the database, defaults to False.
    :type insert: bool, optional
    :param laptop_run: Whether to run on a laptop, defaults to False.
    :type laptop_run: bool, optional
    :param channels: Number of channels, defaults to None.
    :type channels: int, optional
    :param kwargs: Additional keyword arguments to pass to the LP_connections_edge_bound function.
    :type kwargs: dict
    :return: None
    """
    # Set environment variables for Gurobi license and node file directory based on the hostname
    if laptop_run:
        os.environ['GRB_LICENSE_FILE'] = "/Users/robin/Documents/network-code/gurobi-licence/gurobi.lic"
        node_file_dir = "/Users/robin/Documents/network-code/nodefiles"
    else:
        os.environ['GRB_LICENSE_FILE'] = grb_licence_file
        node_file_dir = node_file_dir

    # Iterate over each graph in the graph list
    for graph, _id, T_c in graph_list:
        # Relabel graph node labels to start from 1
        graph = nx.relabel.convert_node_labels_to_integers(graph, first_label=1)

        # Ensure the graph is of the correct type and is connected
        assert type(graph) == nx.classes.graph.Graph
        assert nx.is_connected(graph) == True

        # Initialize the optical network with the given graph and parameters
        network = Network.OpticalNetwork(graph, channel_bandwidth=bandwidth, fibre_num=1, channels=channels)
        time_start = time.perf_counter()

        try:
            # Run the LP optimization to maximize throughput
            data = network.rwa.maximise_throughput_p(T_c=T_c, max_time=max_time,
                                                     e=e,
                                                     k=k, _id=_id,
                                                     threads=threads,
                                                     node_file_dir=node_file_dir,
                                                     node_file_start=0.001,
                                                     emphasis=0,
                                                     max_solutions=100,
                                                     edge_bound=True)

            # Calculate the time taken for optimization
            time_taken = time.perf_counter() - time_start

            # Update the database with the optimization results
            Database.update_data_with_id(db, collection, _id,
                                         newvals={"$set": {"max_e p_sdk": data["p_sdk"],
                                                           "max_e p_sdk LP gap": data["gap"],
                                                           "max_e p_sdk LP written": 1,
                                                           "max_e p_sdk LP time": time_taken,
                                                           "max_e p_sdk LP status": data["status"].value,
                                                           "max_e p_sdk LP timestamp": datetime.datetime.utcnow(),
                                                           "max_e p_sdk LP e": e,
                                                           "max_e p_sdk LP k": k,
                                                           "max_e p_sdk LP emphasis": 0,
                                                           "max_e p_sdk LP max time": max_time,
                                                           "max_e p_sdk LP channel bandwidth": network.channel_bandwidth,
                                                           "max_e p_sdk LP channels": network.channels,
                                                           "max_e p_sdk LP routing channels": network.routing_channels,
                                                           "max_e p_sdk LP fibre number": 1,
                                                           "max_e p_sdk LP threads": threads,
                                                           "max_e p_sdk LP assigned": np.floor(data["theta_star"] * T_c).sum() / 2,
                                                           "theta_star_e": data["theta_star"],
                                                           "max_e p_sdk LP hostname": socket.gethostname(),
                                                           "max_e p_sdk T_c": T_c.tolist(),
                                                           **kwargs
                                                           }})
        except Exception as err:
            traceback.print_exc()

        # Update the progress bar
        if pb_actor:
            pb_actor.update.remote(1)

def parralel_LP_connections_node_bound(graph_list, max_time=1000, collection="topology-paper", db="Topology_Data",
                                workers=50, threads=10, port=6379, hostname="128.40.43.93", fibre_num=1, local=False,
                                insert=False, bandwidth=32e9, throughput=True, blocking_rate=0, k=20, e=None, laptop_run=False,
                                **kwargs):
    """
    Run optimization to calculate the maximum achievable throughput, in terms of maximum number
    of connections allocatable. This runs a linear program to find the proportion of paths p_sdk,
    that can be allocated to each edge, such that the total number of connections is maximized. This formulation
    uses the node-bound as detailed in Chapter 4 of Robin Matzner Thesis.

    :param graph_list: List of graphs to process.
    :type graph_list: list
    :param max_time: Maximum time for LP optimization, defaults to 1000.
    :type max_time: int, optional
    :param collection: Collection name in the database, defaults to "topology-paper".
    :type collection: str, optional
    :param db: Database name, defaults to "Topology_Data".
    :type db: str, optional
    :param workers: Number of parallel workers, defaults to 50.
    :type workers: int, optional
    :param threads: Number of threads for each worker, defaults to 10.
    :type threads: int, optional
    :param port: Port number for Ray, defaults to 6379.
    :type port: int, optional
    :param hostname: Hostname for Ray, defaults to "128.40.43.93".
    :type hostname: str, optional
    :param fibre_num: Number of fibers, defaults to 1.
    :type fibre_num: int, optional
    :param local: Whether to run Ray locally, defaults to False.
    :type local: bool, optional
    :param insert: Whether to insert results into the database, defaults to False.
    :type insert: bool, optional
    :param bandwidth: Bandwidth for each channel, defaults to 32e9.
    :type bandwidth: float, optional
    :param throughput: Whether to calculate throughput, defaults to True.
    :type throughput: bool, optional
    :param blocking_rate: Blocking rate for LP optimization, defaults to 0.
    :type blocking_rate: float, optional
    :param k: Number of k-shortest paths to calculate, defaults to 20.
    :type k: int, optional
    :param e: Edge list for k-shortest paths calculation, defaults to None.
    :type e: list, optional
    :param laptop_run: Whether to run on a laptop, defaults to False.
    :type laptop_run: bool, optional
    :param kwargs: Additional keyword arguments to pass to the LP_connections_node_bound function.
    :type kwargs: dict
    """
    # Initialize Ray based on whether running locally or on a cluster
    if local:
        print('starting local run')
        ray.shutdown()
        ray.init()
    else:
        print("starting cluster run")
        ray.init(address='{}:{}'.format(hostname, port), _redis_password='5241590000000000', dashboard_port=8265)

    # Create start and stop indices for dividing the graph list among workers
    indeces = Tools.create_start_stop_list(len(graph_list), workers)

    # Initialize a progress bar for tracking the progress of the workers
    pb = Tools.ProgressBar(workers)
    actor = pb.actor

    # Distribute the LP_connections_node_bound tasks to the workers
    results = [LP_connections_node_bound.remote(bandwidth=bandwidth,
                                                db=db,
                                                collection=collection,
                                                graph_list=graph_list[indeces[ind]:indeces[ind + 1]],
                                                max_time=max_time, threads=threads, pb_actor=actor, fibre_num=fibre_num,
                                                insert=insert, throughput=throughput, blocking_rate=blocking_rate, k=k, e=e,
                                                laptop_run=laptop_run,
                                                **kwargs) for ind in range(workers)]

    # Print the progress until all tasks are done
    pb.print_until_done()

    # Retrieve the results from the workers
    results = ray.get(results)



@ray.remote(num_cpus=1, memory=5000 * 1024 * 1024)
def LP_connections_node_bound(graph_list=None, max_time=1000, collection=None, db="Topology_Data",
                    threads=10, throughput=False, pb_actor=None, e=20, k=20, bandwidth=32e9,
                    insert=False, laptop_run=False, node_file_dir="/rdata/ong/gurobi/nodefiles", grb_licence_file="/rdata/ong/gurobi/gurobi.lic",
                    **kwargs):
    """
    Run optimization to calculate the maximum achievable throughput, in terms of maximum number
    of connections allocatable. This runs a linear program to find the proportion of paths p_sdk,
    that can be allocated to each edge, such that the total number of connections is maximized. This formulation
    uses the node-bound as detailed in Chapter 4 of Robin Matzner Thesis.

    :param graph_list: List of graphs to process.
    :type graph_list: list
    :param max_time: Maximum time for LP optimization, defaults to 1000.
    :type max_time: int, optional
    :param collection: Collection name in the database, defaults to None.
    :type collection: str, optional
    :param db: Database name, defaults to "Topology_Data".
    :type db: str, optional
    :param threads: Number of threads for each worker, defaults to 10.
    :type threads: int, optional
    :param throughput: Whether to calculate throughput, defaults to False.
    :type throughput: bool, optional
    :param pb_actor: Progress bar actor for tracking progress, defaults to None.
    :type pb_actor: Tools.ProgressBar.actor, optional
    :param e: Edge list for k-shortest paths calculation, defaults to 20.
    :type e: list, optional
    :param k: Number of k-shortest paths to calculate, defaults to 20.
    :type k: int, optional
    :param bandwidth: Bandwidth for each channel, defaults to 32e9.
    :type bandwidth: float, optional
    :param insert: Whether to insert results into the database, defaults to False.
    :type insert: bool, optional
    :param laptop_run: Whether to run on a laptop, defaults to False.
    :type laptop_run: bool, optional
    :param kwargs: Additional keyword arguments to pass to the LP_connections_node_bound function.
    :type kwargs: dict
    :return: None
    """
    # Set environment variables for Gurobi license and node file directory based on the hostname
    if laptop_run:
        print("Laptop Run")
        os.environ['GRB_LICENSE_FILE'] = "/Users/robin/Documents/network-code/gurobi-licence/gurobi.lic"
        node_file_dir = "/Users/robin/Documents/network-code/nodefiles"
    else:
        os.environ['GRB_LICENSE_FILE'] = grb_licence_file
        node_file_dir = node_file_dir

    # Iterate over each graph in the graph list
    for graph, _id, T_c in graph_list:
        # Relabel graph node labels to start from 1
        graph = nx.relabel.convert_node_labels_to_integers(graph, first_label=1)

        # Ensure the graph is of the correct type and is connected
        assert type(graph) == nx.classes.graph.Graph
        assert nx.is_connected(graph) == True

        # Initialize the optical network with the given graph and parameters
        network = Network.OpticalNetwork(graph, channel_bandwidth=bandwidth, fibre_num=1)
        print("number of channels: {}".format(network.routing_channels))

        # Start the timer for optimization
        time_start = time.perf_counter()

        try:
            # Run the LP optimization to maximize throughput
            data = network.rwa.maximise_throughput_p(T_c=T_c, max_time=max_time,
                                                     e=e,
                                                     k=k, _id=_id,
                                                     threads=threads,
                                                     node_file_dir=node_file_dir,
                                                     node_file_start=0.001,
                                                     emphasis=0,
                                                     max_solutions=100)

            # Calculate the time taken for optimization
            time_taken = time.perf_counter() - time_start

            # Update the database with the optimization results
            Database.update_data_with_id(db, collection, _id,
                                         newvals={"$set": {"max_n p_sdk": data["p_sdk"],
                                                           "max_n p_sdk LP gap": data["gap"],
                                                           "max_n p_sdk LP written": 1,
                                                           "max_n p_sdk LP time": time_taken,
                                                           "max_n p_sdk LP status": data["status"].value,
                                                           "max_n p_sdk LP timestamp": datetime.datetime.utcnow(),
                                                           "max_n p_sdk LP e": e,
                                                           "max_n p_sdk LP k": k,
                                                           "max_n p_sdk LP emphasis": 0,
                                                           "max_n p_sdk LP max time": max_time,
                                                           "max_n p_sdk LP channel bandwidth": network.channel_bandwidth,
                                                           "max_n p_sdk LP channels": network.channels,
                                                           "max_n p_sdk LP routing channels": network.routing_channels,
                                                           "max_n p_sdk LP fibre number": 1,
                                                           "max_n p_sdk LP threads": threads,
                                                           "max_n p_sdk LP assigned": np.floor(data["theta_star"] * T_c).sum() / 2,
                                                           "max_n theta_star": data["theta_star"],
                                                           "max_n p_sdk LP hostname": socket.gethostname(),
                                                           "max_n T_c": T_c.tolist(),
                                                           **kwargs
                                                           }})
            print("updated database")
        except Exception as err:
            print(err)
            exit()

        # Update the progress bar
        if pb_actor:
            pb_actor.update.remote(1)


def parralel_heuristic_throughput(graph_list, collection=None, db="Topology_Data", workers=50,
                                    route_function="FF-kSP",
                                    e=10, k=10, m_step=100,
                                    channel_bandwidth=16e9, max_count=10, m_start=0, port=6379,
                                    hostname="128.40.43.93",
                                    fibre_num=1, band_selection="C", band_config=None, span_length_km=80):
    """
    Run parallel heuristic throughput optimization using Ray.

    :param graph_list: List of graphs to process.
    :type graph_list: list
    :param collection: Collection name in the database, defaults to None.
    :type collection: str, optional
    :param db: Database name, defaults to "Topology_Data".
    :type db: str, optional
    :param workers: Number of parallel workers, defaults to 50.
    :type workers: int, optional
    :param route_function: Routing function to use, defaults to "FF-kSP".
    :type route_function: str, optional
    :param e: Edge list for k-shortest paths calculation, defaults to 10.
    :type e: list, optional
    :param k: Number of k-shortest paths to calculate, defaults to 10.
    :type k: int, optional
    :param m_step: Step size for m, defaults to 100.
    :type m_step: int, optional
    :param channel_bandwidth: Bandwidth for each channel, defaults to 16e9.
    :type channel_bandwidth: float, optional
    :param max_count: Maximum count for heuristic, defaults to 10.
    :type max_count: int, optional
    :param m_start: Starting value for m, defaults to 0.
    :type m_start: int, optional
    :param port: Port number for Ray, defaults to 6379.
    :type port: int, optional
    :param hostname: Hostname for Ray, defaults to "128.40.43.93".
    :type hostname: str, optional
    :param fibre_num: Number of fibers, defaults to 1.
    :type fibre_num: int, optional
    """
    # Shutdown any existing Ray instances
    ray.shutdown()

    # Initialize Ray based on whether a hostname is provided
    # if hostname is not None:
    #     ray.init(address='{}:{}'.format(hostname, port), _redis_password='5241590000000000',
    #              ignore_reinit_error=True)
    # else:
    #     ray.init()
    if hostname is not None:
        # ray.init(address=f"ray://{hostname}:{port}")
        ray.init(address=f"{hostname}:{port}")
    else:
        ray.init()

# Create start and stop indices for dividing the graph list among workers
    indeces = Tools.create_start_stop_list(len(graph_list), workers)

    # Initialize a progress bar for tracking the progress of the workers
    pb = Tools.ProgressBar(workers)
    actor = pb.actor


    # Distribute the heuristic_throughput tasks to the workers
    results = [heuristic_throughput.remote(db=db,
                                           collection=collection,
                                           graph_list=graph_list[indeces[ind]:indeces[ind + 1]],
                                           route_function=route_function, e=e, k=k, m_step=m_step,
                                           channel_bandwidth=channel_bandwidth,
                                           max_count=max_count, m_start=m_start, fibre_num=fibre_num,
                                           pb_actor=actor,
                                           band_selection=band_selection, band_config=band_config,
                                           span_length_km=span_length_km)
               for ind in range(workers)]

    # Print the progress until all tasks are done
    pb.print_until_done()

    # Retrieve the results from the workers
    results = ray.get(results)

@ray.remote(num_cpus=1, memory=3000 * 1024 * 1024)
def heuristic_throughput(graph_list=None, collection=None, db="Topology_Data", e=10, k=10, route_function="FF-kSP",
                         m_step=100, max_count=10, channel_bandwidth=16e9, m_start=0, fibre_num=1, pb_actor=None,
                         band_selection="C", band_config=None, span_length_km=80):
    """
    Perform heuristic throughput calculation on a list of graphs.

    :param graph_list: List of graphs to process.
    :param collection: Database collection to update.
    :param db: Database name.
    :param  e: Number of edges.
    :param k: Number of shortest paths.
    :param route_function: Routing function to use.
    :param m_step: Step size for M.
    :param max_count: Maximum number of iterations.
    :param channel_bandwidth: Bandwidth of each channel.
    :param m_start: Starting value for M.
    :param fibre_num: Number of fibres.
    :param pb_actor: Progress bar actor.
    """
    for graph, _id, T_c in graph_list:
        try:
            # Convert node labels to integers starting from 1
            graph = nx.relabel.convert_node_labels_to_integers(graph, first_label=1)
            assert type(graph) == nx.classes.graph.Graph
            assert nx.is_connected(graph) is True

            # Get band configuration
            if band_config is None:
                # Default C band configuration
                B_o = 5e12
                wavelength_start_nm = 1530
                wavelength_width_nm = 40.049
                RefLambda_nm = 1550
                Cr = 0
            else:
                B_o = band_config['B_o_THz'] * 1e12
                wavelength_start_nm = band_config['wavelength_start_nm']
                wavelength_width_nm = band_config['wavelength_width_nm']
                RefLambda_nm = band_config['RefLambda_nm']
                Cr = band_config['Cr']
            
            # Initialize the optical network
            network = Network.OpticalNetwork(graph, B_o=B_o, channel_bandwidth=channel_bandwidth, routing_func=route_function,
                                             fibre_num=fibre_num, span_length_km=span_length_km)
            
            # Configure physical layer for selected band
            network.physical_layer.assign_physical_wavelengths(
                channels=network.channels,
                wavelength_start_nm=wavelength_start_nm,
                wavelength_width_nm=wavelength_width_nm
            )
            network.physical_layer.RefLambda = RefLambda_nm * 1e-9
            network.physical_layer.Cr = Cr

            rwa_assignment = False
            time_start = time.perf_counter()
            M = m_start
            demand_matrix_old = np.zeros((len(graph), len(graph)))
            rwa_active = None
            success = False
            rwa_list = []

            # Iterate to find the routing and wavelength assignment
            for i in range(max_count):
                while rwa_assignment != True:
                    

                    M += m_step
                    demand_matrix_new = np.ceil(np.array(T_c) * M)
                    print("conn: {}".format(demand_matrix_new[0,1]))
                    if route_function == "FF-kSP" or "kSP-FF":
                        if not success:
                            alternate_demand = demand_matrix_new - demand_matrix_old
                            connection_pairs = Tools.mat_to_pairs_list(alternate_demand)
                            rwa_assignment = network.route(demand_matrix_new - demand_matrix_old, e=e, k=k, connection_pairs=connection_pairs)
                        elif (demand_matrix_new - demand_matrix_old).sum() > 0:
                            time_start = time.perf_counter()
                            alternate_demand = demand_matrix_new - demand_matrix_old
                            connection_pairs = Tools.mat_to_pairs_list(alternate_demand)
                            rwa_assignment = network.route(demand_matrix_new - demand_matrix_old, e=e, k=k,
                                                           rwa_assignment_previous=rwa_assignment, connection_pairs=connection_pairs)
                            time_route = time.perf_counter() - time_start
                            print("Time taken to route: {}".format(time_route))
                        if rwa_assignment != True:
                            rwa_active = rwa_assignment
                            demand_matrix_old = demand_matrix_new
                            success = True
                            rwa_list.append(rwa_assignment)
                            # [DEBUG]
                            print("[DEBUG]",rwa_list)
                    #
                    else:
                        alternate_demand = demand_matrix_new - demand_matrix_old
                        rwa_assignment = network.route(demand_matrix_new, e=e, k=k)

                if int(M) > 1:
                    M -= m_step

                demand_matrix = np.ceil(np.array(T_c) * M)
                if route_function == "FF-kSP" or "kSP-FF":
                    rwa_assignment = rwa_active
                else:
                    rwa_assignment = network.route(demand_matrix_new, e=e, k=k)

                if int(M) == 1 and rwa_assignment == False:
                    break
                elif int(M) == 1 and rwa_assignment == True:
                    print("Cant route base demand")
                    print("nodes: {}".format(len(graph)))
                    print("edges: {}".format(len(list(graph.edges))))
                    print("graph is connected? :{}".format(nx.is_connected(graph)))
                    print("min degree: {}".format(min([degree for node, degree in nx.degree(graph)])))
                m_step /= 2
                m_step = np.ceil(m_step)

            assert rwa_assignment != True
            assert rwa_assignment is not None

            time_taken = time.perf_counter() - time_start
            network.physical_layer.add_uniform_launch_power_to_links(network.channels)

            if fibre_num > 1:
                rwa_assignment = Tools.single_to_multi_fibre_rwa(rwa_assignment, network.routing_channels,
                                                                 network.channels)
                throughput = 0
                rwa_write = []
                for i in range(fibre_num):
                    network.physical_layer.add_wavelengths_to_links(rwa_assignment[i])
                    network.physical_layer.add_non_linear_NSR_to_links()
                    throughput += network.physical_layer.get_lightpath_capacities_PLI(rwa_assignment[i])[0]
                    rwa_write.append(Tools.write_database_dict(rwa_assignment[i]))
                rwa_list = [[Tools.write_database_dict(rwa_fibre) for rwa_fibre in Tools.single_to_multi_fibre_rwa(rwa, network.routing_channels,
                                                                                                                   network.channels)] for rwa in rwa_list]
            else:
                network.physical_layer.add_wavelengths_to_links(rwa_assignment)
                network.physical_layer.add_non_linear_NSR_to_links()
                throughput = network.physical_layer.get_lightpath_capacities_PLI(rwa_assignment)[0]
                rwa_write = Tools.write_database_dict(rwa_assignment)
                rwa_list = [Tools.write_database_dict(rwa) for rwa in rwa_list]
            if db is not None and collection is not None and _id is not None:

                # Update the database with the results
                Database.update_data_with_id(db, collection, _id,
                                             newvals={"$set": {"{} RWA".format(route_function): rwa_write,
                                                               "{}-connections".format(route_function): int(M),
                                                               "{} throughput written".format(route_function): 1,
                                                               "{} sequential loading iterations".format(route_function): int(M),
                                                               "{} time".format(route_function): float(time_taken),
                                                               "{} Capacity".format(route_function): float(throughput),
                                                               "{} fibre number".format(route_function): int(fibre_num),
                                                               "{} channel number".format(route_function): int(network.channels),
                                                               "{} channel bandwidth".format(route_function): int(network.channel_bandwidth),
                                                               "{} e".format(route_function): int(e),
                                                               "{} k".format(route_function): int(k),
                                                               "{} m step".format(route_function): int(m_step),
                                                               "{} max repeat".format(route_function): int(max_count),
                                                               "{} m start".format(route_function): int(m_start),
                                                               "{} processing".format(route_function): 0,
                                                               "{} timestamp".format(route_function): datetime.datetime.utcnow(),
                                                               "{} launch power type".format(route_function): "uniform",
                                                               "{} launch power".format(route_function): 0,
                                                               "{} launch power units".format(route_function): "dBm"
                                                               }})

            pb_actor.update.remote(1)
        except Exception as err:
            traceback.print_exc()
            



# TODO: rename - make this more descriptive
def parralel_ILP_throughput(graph_list, max_time=1000, collection=None, db="Topology_Data", workers=50,
                        threads=4, e=0, k=20, port=6379, hostname="128.40.43.93", local=False,
                        bandwidth=32e9, node_file_start=0.01, **kwargs):
    """
    Run parallel ILP throughput optimization using Ray.

    :param graph_list: List of graphs to process.
    :type graph_list: list
    :param max_time: Maximum time for ILP optimization, defaults to 1000.
    :type max_time: int, optional
    :param collection: Collection name in the database, defaults to None.
    :type collection: str, optional
    :param db: Database name, defaults to "Topology_Data".
    :type db: str, optional
    :param workers: Number of parallel workers, defaults to 50.
    :type workers: int, optional
    :param threads: Number of threads for each worker, defaults to 4.
    :type threads: int, optional
    :param e: Edge list for k-shortest paths calculation, defaults to 0.
    :type e: list, optional
    :param k: Number of k-shortest paths to calculate, defaults to 20.
    :type k: int, optional
    :param port: Port number for Ray, defaults to 6379.
    :type port: int, optional
    :param hostname: Hostname for Ray, defaults to "128.40.43.93".
    :type hostname: str, optional
    :param local: Whether to run Ray locally, defaults to False.
    :type local: bool, optional
    :param bandwidth: Bandwidth for each channel, defaults to 32e9.
    :type bandwidth: float, optional
    :param node_file_start: Starting value for node file, defaults to 0.01.
    :type node_file_start: float, optional
    :param kwargs: Additional keyword arguments to pass to the ILP_throughput function.
    :type kwargs: dict
    """
    # Initialize Ray based on whether running locally or on a cluster
    # if local:
    #     ray.shutdown()
    #     ray.init()
    # else:
    #     ray.init(address='{}:{}'.format(hostname, port), _redis_password='5241590000000000', dashboard_port=8265,
    #             ignore_reinit_error=True)

    if hostname is not None:
        # ray.init(address=f"ray://{hostname}:{port}")
        ray.init(address=f"{hostname}:{port}")
    else:
        ray.init()


    # Create start and stop indices for dividing the graph list among workers
    indeces = Tools.create_start_stop_list(len(graph_list), workers)
    print(indeces)

    # Initialize a progress bar for tracking the progress of the workers
    pb = Tools.ProgressBar(workers)
    actor = pb.actor

    # Distribute the ILP_throughput tasks to the workers
    tasks = [ILP_throughput.remote(
        db=db,
        collection=collection,
        graph_list=graph_list[indeces[ind]:indeces[ind + 1]],
        max_time=max_time, threads=threads, e=e, k=k, node_file_start=node_file_start, channel_bandwidth=bandwidth,
        actor=actor,
        **kwargs
    ) for ind in range(workers)]

    # Print the progress until all tasks are done
    pb.print_until_done()

    # Retrieve the results from the workers
    ray.get(tasks)

    # Shutdown Ray
    ray.shutdown()

@ray.remote(num_cpus=1)
def ILP_throughput(graph_list=None, max_time=1000, collection=None, db="Topology_Data",
                   threads=10, channel_bandwidth=16e9, e=0, k=20, node_file_start=0.01,
                   fibre_num=1, weighted=None,
                   actor=None, capacity_constraint=False,
                   max_solutions=100, node_file_dir="/rdata/ong/gurobi/nodefiles",
                   grb_lic_file="/rdata/ong/gurobi/gurobi.lic"):
    if socket.gethostname() == "MacBook-Pro":
            print("Laptop Run")
            os.environ['GRB_LICENSE_FILE'] = "/Users/robin/Documents/network-code/gurobi-licence/gurobi.lic"
            node_file_dir = "/Users/robin/Documents/network-code/nodefiles"
    else:
        print("server run")
        
        # os.environ['GRB_LICENSE_FILE'] = "/home/uceeatz/gurobi-licences/{}/gurobi.lic".format(
        #     socket.gethostname().split('.')[0])
        os.environ['GRB_LICENSE_FILE'] = grb_lic_file
        
        
    for graph, _id in graph_list:
        try:
            print("starting throughput ILP")
            graph = nx.relabel.convert_node_labels_to_integers(graph, first_label=1)
            assert type(graph) == nx.classes.graph.Graph
            network = Network.OpticalNetwork(graph, channel_bandwidth=channel_bandwidth, fibre_num=1)
            network.routing_channels = fibre_num* network.channels
            print("network channels: {}".format(network.channels))
            print("network routing channels: {}".format(network.routing_channels))
            data = network.rwa.maximise_uniform_bandwidth_demand(max_time=max_time,
                                                                e=e,
                                                                k=k, _id=_id,
                                                                threads=threads,
                                                                node_file_dir=node_file_dir,
                                                                node_file_start=node_file_start,
                                                                c_type="I",
                                                                solution_file_dir=None,
                                                                capacity_constraint=capacity_constraint,
                                                                verbose=0, weighted=weighted,
                                                                emphasis=2, max_solutions=max_solutions, 
                                                                channels=network.channels, fibre_num=fibre_num)
        
            if data["objective"] == 0:
                max_capacity = [0]
                node_pair_capacities = 0
                rwa_assignment = None
            else:
                if fibre_num > 1:
                    

                    # rwa_assignment = Tools.single_to_multi_fibre_rwa(rwa_assignment, network.routing_channels,
                    #                                                     network.channels)
                    # print(rwa_assignment)
                    # print("starting rwa conversion")
                    
                    
                    # print(rwa_assignment)
                    rwa_assignment = Tools.convert_rwa_to_multi_fibre(data["rwa"], fibre_num, network.routing_channels )
                    # rwa_assignment = Tools.single_to_multi_fibre_rwa(data["rwa"], network.routing_channels,
                    #                                                     network.channels)
                    
                    max_capacity = 0
                    rwa_write = []
                    # print("calculating throughput")
                    for i in range(fibre_num):
                        print(i)
                        network.physical_layer.add_uniform_launch_power_to_links(int(network.channels))
                        network.physical_layer.add_wavelengths_to_links(rwa_assignment[i])
                        network.physical_layer.add_non_linear_NSR_to_links(channel_bandwidth=channel_bandwidth, 
                                                                        channels_full=int(network.channels))
                        
                        max_capacity += network.physical_layer.get_lightpath_capacities_PLI(rwa_assignment[i])[0]
                        rwa_write.append(Tools.write_database_dict(rwa_assignment[i]))
                    rwa_assignment = Tools.write_database_dict(data["rwa"])
                else:
                    network.physical_layer.add_uniform_launch_power_to_links(network.channels)
                    network.physical_layer.add_wavelengths_to_links(data["rwa"])
                    network.physical_layer.add_non_linear_NSR_to_links(channels_full=network.channels,
                                                                    channel_bandwidth=network.channel_bandwidth)
                    max_capacity = network.physical_layer.get_lightpath_capacities_PLI(data["rwa"])[0]
                    node_pair_capacities = {str(key): value for key, value in max_capacity[2].items()}
                    rwa_assignment = Tools.write_database_dict(data["rwa"])
            # print(rwa_assignment.keys())
            Database.update_data_with_id(db, collection, _id, newvals={"$set": {"ILP-throughput RWA": rwa_assignment,
                                                                                   "ILP-throughput": float(data["objective"]),
                                                                                   "ILP-throughput Capacity": max_capacity,
                                                                                   "ILP-throughput status": int(data[
                                                                                       "status"].value),
                                                                                   "ILP-throughput gap": float(data["gap"]),
                                                                                   "ILP-throughput e": e,
                                                                                   "ILP-throughput weighted":weighted,
                                                                                   "ILP-throughput k": int(k),
                                                                                   "ILP-throughput channel number": int(network.channels/fibre_num),
                                                                                   "ILP-throughput channel bandwidth": float(network.channel_bandwidth*fibre_num),
                                                                                   "ILP-throughput fibre number": int(fibre_num),
                                                                                   "ILP-throughput timestamp Capacity": datetime.datetime.utcnow(),
                                                                                   "ILP-throughput capacity constraint": False,
                                                                                   "ILP-throughput emphasis": 2
                                                                                   }})
            if actor:
                actor.update.remote(1)
        
        except Exception as err:
            traceback.print_exc()




















