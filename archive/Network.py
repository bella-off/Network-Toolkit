
def route_bandwidth(self, incremental_bandwidth, e, i4):
        """
        Archived - never was used.
        Route the given incremental bandwidth demand through the network.

        :param incremental_bandwidth: The incremental bandwidth to be routed.
        :type incremental_bandwidth: float
        :param e: Edge list for routing.
        :type e: list
        :param i: Multiplier for the incremental bandwidth.
        :type i: int
        :return: Routing and wavelength assignment (RWA) for the given bandwidth demand.
        :rtype: dict
        """
        # Create a uniform bandwidth request matrix
        demand_matrix_bandwidth = network.demand.create_uniform_bandwidth_requests(incremental_bandwidth * i)

        # Convert the bandwidth demand matrix to a connection request matrix
        demand_matrix_connection = network.convert_bandwidth_to_connection(demand_matrix_bandwidth, SNR_list.copy())

        # Print the incremental bandwidth and the connection request matrix
        print("bandwidth: {}".format(incremental_bandwidth * i))
        print(demand_matrix_connection)

        # Route the connection request matrix through the network
        rwa_assignment = network.route(demand_matrix_connection, e=e)