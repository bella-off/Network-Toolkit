from .Routing import Router
from . import PhysicalLayer, Routing, Demand
import numpy as np


class OpticalNetwork:
    def __init__(self, graph, B_o=5e12, channel_bandwidth = 32e9,
                
                 mimic_topology="nsf", routing_func="FF-kSP", fibre_num=1,
                 multicore=False, pre_calculate_ksp=False, e=None, k=None,
                 channels=None, span_length_km=80):
        """
        Initialize the Network class.

        :param graph: The graph representing the network topology.
        :type graph: networkx.Graph
        :param B_o: The total available bandwidth, defaults to 5e12.
        :type B_o: float, optional
        :param channel_bandwidth: The bandwidth of each channel, defaults to 32e9.
        :type channel_bandwidth: float, optional
        :param mimic_topology: The topology to mimic, defaults to "nsf".
        :type mimic_topology: str, optional
        :param routing_func: The routing function to use, defaults to "FF-kSP".
        :type routing_func: str, optional
        :param fibre_num: The number of fibers, defaults to 1.
        :type fibre_num: int, optional
        :param multicore: Whether to use multicore fibers, defaults to False.
        :type multicore: bool, optional
        :param pre_calculate_ksp: Whether to pre-calculate k-shortest paths, defaults to False.
        :type pre_calculate_ksp: bool, optional
        :param e: Edge list for k-shortest paths calculation, defaults to None.
        :type e: list, optional
        :param k: Number of k-shortest paths to calculate, defaults to None.
        :type k: int, optional
        :param channels: Number of channels, defaults to None.
        :type channels: int, optional
        :param span_length_km: Fiber span length in km, defaults to 80.
        :type span_length_km: float, optional

        :Attributes:
            :channel_bandwidth: The bandwidth of each channel.
            :type channel_bandwidth: float
            :channels: The number of channels.
            :type channels: int
            :routing_channels: The total number of routing channels.
            :type routing_channels: int
            :graph: The graph representing the network topology.
            :type graph: networkx.Graph
            :rwa: The routing and wavelength assignment object.
            :type rwa: Router.RWA
            :physical_layer: The physical layer object.
            :type physical_layer: PhysicalLayer.PhysicalLayer
            :demand: The demand object.
            :type demand: Demand.Demand
            :LA: List of lightpaths.
            :type LA: list
            :WA: List of wavelength assignments.
            :type WA: list
            :edge_num: The number of edges in the graph.
            :type edge_num: int
            :node_num: The number of nodes in the graph.
            :type node_num: int
            :route: The routing function to use.
            :type route: function
        """
        self.channel_bandwidth = channel_bandwidth

        # Determine the number of channels based on the total available bandwidth and channel bandwidth
        if channels is None:
            self.channels = np.int_(np.floor(B_o / channel_bandwidth))
        else:
            self.channels = channels

        # Calculate the total number of routing channels
        self.routing_channels = int(fibre_num * self.channels)

        self.graph = graph

        # Initialize the RWA (Routing and Wavelength Assignment) object
        if pre_calculate_ksp == False and e is None and k is None:
            self.rwa = Router.RWA(self.graph, self.routing_channels, channel_bandwidth)
        else:
            ksp = Routing.Tools.get_k_shortest_paths_MNH(self.graph, e=e, k=k, data_dict=True)
            self.rwa = Router.RWA(self.graph, self.routing_channels, channel_bandwidth, ksp=ksp)

        # Initialize the physical layer object
        self.physical_layer = PhysicalLayer.PhysicalLayer(self.graph, self.channels, channel_bandwidth, span_length_km=span_length_km)

        # Initialize the demand object
        self.demand = Demand.Demand(self.graph)

        # Initialize lists for lightpaths and wavelength assignments
        self.LA = []
        self.WA = []

        # Get the number of edges and nodes in the graph
        self.edge_num = len(list(graph))
        self.node_num = len(graph)

        # Set the routing function based on the provided routing_func parameter
        if routing_func == "FF-kSP":
            self.route = self.rwa.FF_kSP
        elif routing_func == "kSP-FF":
            self.route = self.rwa.k_SP_FF_revised
        elif routing_func == "kSP-FF-multicore":
            self.route = self.rwa.k_sp_ff_multicore_revised
        elif routing_func == "FF-kSP-multicore":
            self.route = self.rwa.ff_k_sp_multicore_revised
        elif routing_func == "kSP-CA-FF":
            self.route = self.rwa.k_SP_CA_FF
        elif routing_func == "kSP-baroni-FF":
            self.route = self.rwa.k_SP_baroni_FF
        elif routing_func == "ILP-min-wave":
            self.route = self.rwa.minimise_wavelengths_used
        elif routing_func == "ILP-max-throughput":
            self.route = self.rwa.maximise_throughput
        elif routing_func == "ILP-min-congestion":
            self.route = self.rwa.minimise_congestion




    def create_dynamic_demand(self, n_t, min_bandwidth, max_bandwidth, _lambda, _mu):
        """
        Method to create a set of demand matrices with Poisson process generated bandwidth demands, given a normalized demand distribution over nodes.
        It then uses worst case SNR estimation to determine how many connections of given bandwidth to set up and return the demand matrices in terms of their connection
        request demands.

        :param n_t: The amount of connections to establish (amount of traffic).
        :type n_t: int
        :param min_bandwidth: Minimum bandwidth demands (Gbps).
        :type min_bandwidth: float
        :param max_bandwidth: Maximum bandwidth demands (Gbps).
        :type max_bandwidth: float
        :param _lambda: Distribution mean for exponential distribution to use to generate the time between connections to be established.
        :type _lambda: float
        :param _mu: Distribution mean for exponential distribution to use to generate the time between establishing connections and tearing them down.
        :type _mu: float
        :return: Array of demand matrices for connection requests shape - (2*n_t, nodes, nodes).
        :rtype: numpy.ndarray
        """
        demand_distribution = Demand.Demand.generate_random_demand_distribution(self.graph)
        demand_data = Demand.Demand.create_poisson_process_demand(self.graph, n_t, min_bandwidth, max_bandwidth, _lambda, _mu, demand_distribution)
        demand_matrix_list = Demand.Demand.construct_poisson_process_demand_matrix(graph, demand_data)

        # Estimate the worst case SNR for each node pair
        SNR_list = self.estimate_worst_case_SNR()
        SNR_matrix = np.zeros((self.node_num, self.node_num))

        # Populate the SNR matrix with the estimated SNR values
        for item in SNR_list:
            source = item[0]
            destination = item[1]
            SNR = item[2]
            SNR_matrix[source-1, destination-1] = SNR
            SNR_matrix[destination-1, source-1] = SNR

        # Adjust the demand matrix list based on the SNR values
        for k in np.arange(len(demand_data["sn"])):
            for i in np.arange(self.node_num):
                for j in np.arange(self.node_num):
                    if demand_matrix_list[k, i, j] > 1e-10:
                        demand_matrix_list[k, i, j] = np.ceil(demand_matrix_list[k, i, j] / SNR_matrix[i, j])
                    else:
                        demand_matrix_list[k, i, j] = 0

        return demand_matrix_list
    
    def get_SNR_matrix(self):
        """
        Calculate and return the SNR matrix for the network.

        The SNR matrix contains the worst case SNR values for each node pair in the network.

        :return: SNR matrix with shape (node_num, node_num).
        :rtype: numpy.ndarray
        """
        # Estimate the worst case SNR for each node pair
        SNR_list = self.estimate_worst_case_SNR()

        # Initialize the SNR matrix with zeros
        SNR_matrix = np.zeros((self.node_num, self.node_num))

        # Populate the SNR matrix with the estimated SNR values
        for item in SNR_list:
            source = item[0]
            destination = item[1]
            SNR = item[2]
            SNR_matrix[source - 1, destination - 1] = SNR
            SNR_matrix[destination - 1, source - 1] = SNR

        # Return the populated SNR matrix
        return SNR_matrix

    def convert_bandwidth_to_connection(self, bandwidth_demand, SNR_matrix):
        """
        Method to convert bandwidth demands into WDM fixed grid connection requests with SNR worst case estimation.

        :param bandwidth_demand: Traffic matrix with bandwidth demands.
        :type bandwidth_demand: numpy.ndarray
        :param SNR_matrix: SNR matrix with estimated SNR values.
        :type SNR_matrix: numpy.ndarray
        :return: Traffic matrix with connection requests.
        :rtype: numpy.ndarray
        """
        # Iterate over each node pair in the network
        for i in np.arange(self.node_num):
            for j in np.arange(self.node_num):
                # If the bandwidth demand is greater than a small threshold
                if bandwidth_demand[i, j] > 1e-3:
                    # Convert the bandwidth demand to the number of connections required
                    bandwidth_demand[i, j] = np.ceil((bandwidth_demand[i, j]) / (self.channel_bandwidth * np.log2(1 + SNR_matrix[i, j])))
                # If the bandwidth demand is negative, set it to zero
                elif bandwidth_demand[i, j] < 0:
                    bandwidth_demand[i, j] = 0
                # If the bandwidth demand is very small, set it to zero
                else:
                    bandwidth_demand[i, j] = 0

        # Return the updated bandwidth demand matrix
        return bandwidth_demand


    def estimate_worst_case_SNR(self):
        """
        Method that estimates the worst case SNR for each node pair with estimating full occupancy.

        :return: List of tuples containing source node, destination node, and SNR value.
        :rtype: list of tuples
        """
        # Add wavelengths to simulate full occupation of the channels
        self.physical_layer.add_wavelengths_full_occupation(self.channels)

        # Add uniform launch power to all links in the network
        self.physical_layer.add_uniform_launch_power_to_links(self.channels)

        # Add non-linear noise-to-signal ratio (NSR) to all links
        self.physical_layer.add_non_linear_NSR_to_links()

        # Get the shortest paths for all node pairs using Dijkstra's algorithm
        unique_paths = nt.Routing.get_shortest_dijikstra_all(self.graph)

        # Estimate the SNR for the shortest path of each node pair
        SNR_list = self.physical_layer.get_SNR_shortest_path_node_pair(self.channels, unique_paths)

        # Return the list of SNR values for each node pair
        return SNR_list

if __name__ == "__main__":
    import NetworkToolkit as nt
    from progress.bar import ShadyBar

    graph_list = nt.Database.read_topology_dataset_list("Topology_Data", "real",
                                                        find_dic={"nodes":{"$lt": 16}})
    print("hello")
    bar = ShadyBar("kSP FF Progress", max=len(graph_list))
    
    for graph in graph_list:
        # print(graph)
        graph_copy = nt.Tools.assign_congestion(graph[0].copy())
        network = nt.Network.OpticalNetwork(graph_copy, channel_bandwidth=32e9)
        print("calculating SNR list")
        SNR_list = network.get_SNR_matrix()
        print("done...")
        blocked=False
        i=0
        bandwidth_step = 0.5
        while True:

            #print("i:{}".format(i))
            demand_matrix_bandwidth = network.demand.create_uniform_bandwidth_requests(bandwidth_step*i)
            # print(demand_matrix_bandwidth[0])
            # print(SNR_list[0])
            demand_matrix_connection = network.convert_bandwidth_to_connection(demand_matrix_bandwidth, SNR_list.copy())
            print(demand_matrix_connection)
            blocked = network.rwa.FF_kSP(demand_matrix_connection)
            print(blocked)
            i+=1
            if blocked == True:
                i -=1
                demand_matrix_bandwidth = network.demand.create_uniform_bandwidth_requests(bandwidth_step*(i-1))
                demand_matrix_connection=network.convert_bandwidth_to_connection(demand_matrix_bandwidth, SNR_list)
                #network.rwa.FF_kSP(demand_matrix_connection)
                #network.rwa.k_SP_FF(demand_matrix_connection)
                network.rwa.k_SP_CA_FF(demand_matrix_connection)




                break


        # network.physical_layer.add_uniform_launch_power_to_links(network.channels)
        # network.physical_layer.add_wavelengths_to_links(network.rwa.wavelengths)
        # network.physical_layer.add_non_linear_NSR_to_links()
        # capacity = network.physical_layer.get_lightpath_capacities_PLI(network.rwa.wavelengths)
        capacity = len(list(graph[0].nodes))*(len(list(graph[0].nodes))-1)*bandwidth_step*(i-1)*1e9
        capacity_avg = bandwidth_step*(i-1)*1e9
        #print("capacity: {} Tbps".format(capacity*1e-12))
        #print("capacity average: {} Gbps".format(capacity_avg*1e-9))
        #nt.Database.update_data_with_id("Topology_Data", "real", graph[1], {"$set":{
        # "FF_kSP Capacity Total":capacity, "FF_kSP Capacity Average":capacity_avg}})
        bar.next()
    bar.finish()

    # Analysis of results
    # df = nt.Database.read_data_into_pandas("Topology_Data", "grid", {})
    # df_capacity = df["kSP_FF Capacity Total"].to_list()
    # df_capacity_avg = df["kSP_FF Capacity Average"].to_list()
    #
    # mean_df = df.groupby("scaling factor").mean()
    # scaling_factor = mean_df["scaling factor"].to_list()
    # plt.plot(scaling_factor, mean_df["kSP_FF Capacity Total"].to_list())
    # plt.savefig("")
""" for i in range(156):
    demand_matrix = network.demand.create_uniform_connection_requests(i)
    blocked = network.rwa.k_SP_FF(demand_matrix)
    if blocked:
        demand_matrix = network.demand.create_uniform_connection_requests(i-1)
        print(demand_matrix)
        network.rwa.k_SP_FF(demand_matrix)
        break

print(network.rwa.wavelengths)
network.physical_layer.add_uniform_launch_power_to_links(network.channels)
network.physical_layer.add_wavelengths_to_links(network.rwa.wavelengths)
network.physical_layer.add_non_linear_NSR_to_links()
print(network.physical_layer.get_lightpath_capacities_PLI(network.rwa.wavelengths))

"""






