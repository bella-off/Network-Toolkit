import networkx as nx
import pymongo
from NetworkToolkit import Database, Tools
import NetworkToolkit as nt

# Function to create a sample graph
def create_sample_graph():
    G = nx.Graph()
    G.add_edges_from([(1, 2), (2, 3), (3, 4), (4, 1)])
    return G



if __name__ == "__main__":
    db_name = "TopologyDesignDB"
    collection_name = "topology_collection"
    # To write to the database there are two options:
    # 1. Database.insert_graph(graph, db, collection, node_data=True)
    #   * This inserts a graph into the database
    # 2. Database.update_data_with_id(db, collection, _id, newvals)
    #   * This updates a graph with an existing ID in the database


    # Example 1: Insert a sample graph into the database
    # Here the name and notes are **kwargs that can be used to add additional information to the document in the mongodb,
    # they could be called anything and you can add as many as you want.
    nt.Database.insert_graph(create_sample_graph(), 
                             db_name, 
                             collection_name, 
                             node_data=True, 
                             name="test graph",
                             notes="writing graphs as a test")
    
    # Example 2: Update a graph with an existing ID in the database
    # This is useful if you want to add additional information to a document in the database
    # Here newvals are the new values that you want to set, where you can update existing ones already as well.
    nt.Database.update_data_with_id(db_name,
                                    collection_name,
                                    _id="60e1b8e9b9f6d5f8b3b3f4f8",
                                    newvals={"$set": {"updated_field": "new_value"}})