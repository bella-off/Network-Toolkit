import NetworkToolkit as nt
import networkx as nx
import numpy as np
import ray
import networkx as nx
from tqdm import tqdm

    
def update_dwc(graph_list, db, alpha=[1.0, 0.8, 0.6, 0.4, 0.2], gamma=0.5):
    for graph, _id, T_c, coll in tqdm(graph_list):
        dwc = nt.Tools.get_demand_weighted_cost_custom_single(graph, T_c, alpha, gamma)
        nt.Database.update_data_with_id(db, coll, _id, newvals= {"$set":{"dwc":dwc, 
                                                        "dwc alpha":alpha, 
                                                        "dwc gamma":gamma}})
if __name__ == "__main__":
    
    db = "testDB"
    graph_list = []
    graph_list += [(graph, _id, T_c, "routing_test") for graph, _id, T_c in nt.Database.read_topology_dataset_list(db, "routing_test", "T_c", find_dic={"nodes":{"$gte":5}}, max_count=10)]
    update_dwc(graph_list, db, gamma=1.0)
    