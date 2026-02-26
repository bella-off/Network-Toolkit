import NetworkToolkit as nt
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx

nt.Network
if __name__ == "__main__":
    # ============================================================
    # Band Selection Configuration
    # ============================================================
    # Available bands: "C", "C+L", "SCL", "SCLO"
    BAND_SELECTION = "C"  # Change this to select different bands
    
    # Band configurations
    BAND_CONFIGS = {
        "C": {
            "name": "C band",
            "wavelength_start_nm": 1530,      # Starting wavelength in nm
            "wavelength_width_nm": 40.049,   # Band width in nm
            "B_o_THz": 5.0,                  # Total bandwidth in THz
            "RefLambda_nm": 1550,            # Reference wavelength in nm
            "Cr": 0,                         # ISRS coefficient (0 for C band)
            "description": "C band: 1530-1570 nm (40 nm)"
        },
        "C+L": {
            "name": "C+L band",
            "wavelength_start_nm": 1530,
            "wavelength_width_nm": 95,       # C+L band width
            "B_o_THz": 11.8,                 # C+L band total bandwidth
            "RefLambda_nm": 1577.5,          # Center of C+L band
            "Cr": 0.028 / 1e3 / 1e12,       # Enable ISRS for C+L
            "description": "C+L band: 1530-1625 nm (95 nm)"
        },
        "SCL": {
            "name": "SCL band (Super C+L)",
            "wavelength_start_nm": 1460,
            "wavelength_width_nm": 165,      # SCL band width
            "B_o_THz": 20.86,                # SCL band total bandwidth
            "RefLambda_nm": 1542.5,          # Center of SCL band
            "Cr": 0.028 / 1e3 / 1e12,       # Enable ISRS for SCL
            "description": "SCL band: 1460-1625 nm (165 nm)"
        },
        "SCLO": {
            "name": "SCLO band (Super C+L+O)",
            "wavelength_start_nm": 1260,     # Extended to O band
            "wavelength_width_nm": 365,      # SCLO band width (1260-1625 nm)
            "B_o_THz": 46.0,                 # SCLO band total bandwidth
            "RefLambda_nm": 1442.5,          # Center of SCLO band
            "Cr": 0.028 / 1e3 / 1e12,       # Enable ISRS for SCLO
            "description": "SCLO band: 1260-1625 nm (365 nm)"
        }
    }
    
    # Get selected band configuration
    if BAND_SELECTION not in BAND_CONFIGS:
        raise ValueError(f"Invalid band selection: {BAND_SELECTION}. "
                        f"Available options: {list(BAND_CONFIGS.keys())}")
    
    band_config = BAND_CONFIGS[BAND_SELECTION]
    print("="*60)
    print(f"Selected Band: {band_config['name']}")
    print(f"Description: {band_config['description']}")
    print(f"Wavelength Range: {band_config['wavelength_start_nm']:.1f} - "
          f"{band_config['wavelength_start_nm'] + band_config['wavelength_width_nm']:.1f} nm")
    print(f"Total Bandwidth: {band_config['B_o_THz']:.2f} THz")
    print(f"Reference Wavelength: {band_config['RefLambda_nm']:.1f} nm")
    print("="*60)
    
    hostname = "128.40.42.13"
    # hostname = None   # None to use the Ray
    port = 6379
    collection = "topology-paper"
    db = "Topology_Data"
    # port = 7112
    # query = { "nodes" : 14, "ILP Capacity" : { "$exists" : True }, "ILP-connections" : { "$exists" : False }}
    # graph_list = nt.Database.read_topology_dataset_list("Topology_Data", "topology-paper",
    #                                                 find_dic=query,
    #                                                 node_data=False, max_count=10000)
    #

    graph_list = nt.Database.read_topology_dataset_list(db, collection, find_dic={"name": "NSFNET"},
                                                        node_data=True)

    matrix_one = np.ones((len(graph_list[0][0].nodes), len(graph_list[0][0].nodes)))
    np.fill_diagonal(matrix_one, 0)
    T_c = (matrix_one / (len(graph_list[0][0].nodes) * (len(graph_list[0][0].nodes) - 1))).tolist()
    graph_list = [(graph, _id, T_c) for graph,_id in graph_list]

    nt.NetworkSimulator.parralel_ILP_connections(graph_list, db="Topology_Data",collection="topology-paper", max_time=48*3600, workers=len(graph_list),
                                 threads=1, fibre_num=1, hostname=hostname, port=port,
                                 insert=False, bandwidth=50e9, throughput=True, blocking_rate=0,
                                 k=1, band_selection=BAND_SELECTION, band_config=band_config)

    # k=20



    # ============================================================
    # Print results
    # ============================================================
    print("\n" + "="*60)
    print("Results Summary")
    print("="*60)

    route_function = "ILP-connections"

    for graph, _id, T_c in graph_list:
        # Print topology information
        print(f"\nTopology ID: {_id}")
        print(f"Number of Nodes: {len(graph.nodes)}")
        print(f"Number of Edges: {len(graph.edges)}")
        print(f"Average Degree: {2*len(graph.edges)/len(graph.nodes):.2f}")

        # Read results from database
        try:
            results = list(nt.Database.read_data(db, collection,
                                                 find_dic={"_id": _id},
                                                 max_count=1))
            if len(results) > 0:
                result_data = results[0]

                # Print throughput results
                capacity_key = f"{route_function} Capacity"
                connections_key = f"{route_function}"
                time_key = f"{route_function} time"

                if capacity_key in result_data:
                    throughput = result_data[capacity_key]
                    print(f"\nThroughput: {throughput:.2e} bps ({throughput/1e12:.4f} Tbps)")
                print(f"route_function: {route_function} ")

                if connections_key in result_data:
                    connections = result_data[connections_key]
                    print(f"Max Connections M: {connections}")

                if time_key in result_data:
                    time_taken = result_data[time_key]
                    print(f"Computation Time: {time_taken:.2f} seconds")

                # Print other parameters
                if f"{route_function} channels" in result_data:
                    channels = result_data[f"{route_function} channels"]
                    print(f"Number of Channels: {channels}")

                if f"{route_function} channel bandwidth" in result_data:
                    bandwidth = result_data[f"{route_function} channel bandwidth"]
                    print(f"Channel Bandwidth: {bandwidth/1e9:.1f} GHz")

                if f"{route_function} routing channels" in result_data:
                    routing_channels = result_data[f"{route_function} routing channels"]
                    print(f"Routing Channels: {routing_channels}")

                if f"{route_function} gap" in result_data:
                    gap = result_data[f"{route_function} gap"]
                    print(f"Gap: {gap:.4f}")

                if f"{route_function} status" in result_data:
                    status = result_data[f"{route_function} status"]
                    print(f"Status: {status}")
            else:
                print(f"\nWarning: No result data found for ID {_id}")
        except Exception as e:
            print(f"\nError reading results: {e}")

    print("="*60 + "\n")

    # ============================================================
    # Visualize RWA results (following Figure 3.2 style)
    # ============================================================
    if f"{route_function} RWA" in result_data:
        rwa_result = result_data[f"{route_function} RWA"]
        print(f"\nprinting RWA heatmap...")

        try:
            from plot_rwa import plot_rwa_heatmap

            plot_rwa_heatmap(
                graph,
                rwa_result,
                title=f"NSFNET with {route_function} Routing",
                save_path=f"rwa_{route_function}_nsfnet.png"
            )
            print(f"RWA saved: rwa_{route_function}_nsfnet.png")
        except ImportError:
            print("Warning: Unable to import plot_rwa module, skipping visualization")
        except Exception as e:
            print(f"Error during visualization: {e}")
else:
    print(f"\nWarning: No result data found for ID {_id}")


print("=" * 60 + "\n")
