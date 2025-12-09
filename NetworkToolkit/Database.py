import pymongo
from . import Tools
import pandas as pd
import networkx as nx
import pickle
from tqdm import tqdm
import os
import copy
import ray

# MongoDB connection parameters
user = "robin_admin"
pwd = "Focker_12UCL!"
port = 27017
# Initial topology data dictionary template
topology_data_template = {"connectivity": 0,
                          "topology vector": 0,
                          "D FF_kSP": 0,
                          "D ILP": 0,
                          "D upper bound": 0,
                          "D lower bound": 0,
                          "algebraic connectivity": 0,
                          "cheeger constant": 0,
                          "total network capacity ILP": 0,
                          "total network capacity FF_kSP": 0,
                          "chromatic number": 0,
                          "RWA density ILP": 0,
                          "RWA density FF_kSP": 0,
                          "h": 0,
                          "topology data": {},
                          "RWA config": {},
                          "capacity": {},
                          "capacity lower": {},
                          "capacity upper": {},
                          "capacity FF_kSP": 0,
                          "nodes": 0,
                          "edges": 0,
                          "author": "Robin Matzner"}

def download_data(db_name, collection_name, *args, find_dic=None, 
                  node_data=True, max_count=100000, skip=0, save_path="database_data/", graph_names="graphs",
                  dataframe_name="dataframe", multigraph=False, 
                  topology_data_field_name="topology data", parralel=False):
    """
    Downloads data from a MongoDB database, processes it, and saves the results as a graph list and a dataframe.

    :param db_name: The name of the database.
    :type db_name: str
    :param collection_name: The name of the collection within the database.
    :type collection_name: str
    :param args: Additional arguments to be included in the dataframe.
    :param find_dic: A dictionary specifying the query to filter the data. Defaults to None.
    :type find_dic: dict, optional
    :param node_data: Whether to include node data in the graph. Defaults to True.
    :type node_data: bool, optional
    :param max_count: The maximum number of documents to retrieve. Defaults to 100000.
    :type max_count: int, optional
    :param skip: The number of documents to skip before starting to retrieve. Defaults to 0.
    :type skip: int, optional
    :param save_path: The path where the results will be saved. Defaults to "database_data/".
    :type save_path: str, optional
    :param graph_names: The filename for the saved graph list. Defaults to "graphs".
    :type graph_names: str, optional
    :param dataframe_name: The filename for the saved dataframe. Defaults to "dataframe".
    :type dataframe_name: str, optional
    :param multigraph: Whether the graph is a multigraph. Defaults to False.
    :type multigraph: bool, optional
    :param topology_data_field_name: The field name for topology data in the database documents. Defaults to "topology data".
    :type topology_data_field_name: str, optional
    :param parralel: Whether to process the data in parallel using Ray. Defaults to False.
    :type parralel: bool, optional
    :returns: None
    :rtype: None
    """
    
    # Client to connect to database, change port number to whatever your tunnel is using
    client = pymongo.MongoClient('mongodb://localhost:{}'.format(port), username=user, password=pwd)

    # Read data from the database
    results = read_data(db_name, collection_name, *args, find_dic=find_dic,
                        max_count=max_count, skip=skip)
    results_df = copy.deepcopy(results)
    
    # read into graph list
    graph_list = []
    if node_data:
        graph_list = [(nx.convert_node_labels_to_integers(Tools.read_database_topology(result[topology_data_field_name], node_data=result["node data"], multigraph=multigraph), first_label=1),
                        result["_id"]) for result in
                        tqdm(results, desc="reading data in {}".format(collection_name), total=max_count)]
    else:
        if parralel:
            ray.init()
            apply_topology_data = lambda result, args: (
            Tools.read_database_topology(result[topology_data_field_name]), result["_id"], *(result[arg] for arg in args))
            apply_topology_data = ray.remote(apply_topology_data)
            graph_list = ray.get(
                [apply_topology_data.remote(result, args) for result in tqdm(results, desc="reading data")])
            ray.shutdown()
        else:
            graph_list = [(nx.convert_node_labels_to_integers(Tools.read_database_topology(result[topology_data_field_name], multigraph=multigraph), first_label=1), result["_id"])
                       for result in tqdm(results, desc="reading data in {}".format(collection_name), total=max_count)]
    
    # read into dataframe
    df_column_data = [[result[arg] for arg in args] for result in tqdm(results_df)]
    df = {arg: [item[ind] for item in df_column_data] for ind, arg in enumerate(args)}
    df = pd.DataFrame.from_dict(df)
    
    # Save the results
    with open(os.path.join(save_path, "{}.pickle".format(graph_names)), "wb") as handle:
        pickle.dump(graph_list, handle)
    with open(os.path.join(save_path, "{}.pickle".format(dataframe_name)), "wb") as handle:
        pickle.dump(df, handle)
    
    
    

def read_topology_dataset_list(db_name, collection_name, *args, find_dic=None,
                               node_data=False,
                               max_count=1000000, parralel=False, list_comprehension=False,
                               use_pickle=False, skip=0, workers=5, multigraph=False, topology_data_field_name="topology data",
                               df=False):
    """
    Reads a topology dataset from a MongoDB collection and returns a list of graphs with their corresponding IDs.

    :param db_name: Name of the database to read data from.
    :type db_name: str
    :param collection_name: Name of the collection to read data from.
    :type collection_name: str
    :param find_dic: Dictionary specifying the properties to search for in the collection, for example 
        {"connectivity": 0.35} or {"connectivity": {"$gt": 0.35, "$lt": 0.5}}.
    :type find_dic: dict, optional
    :param node_data: Whether to read node data as well. Defaults to False.
    :type node_data: bool, optional
    :param max_count: Maximum number of graphs to return. Defaults to 1000000.
    :type max_count: int, optional
    :param parralel: Whether to use parallel processing. Defaults to False.
    :type parralel: bool, optional
    :param list_comprehension: Whether to use list comprehension for data processing. Defaults to False.
    :type list_comprehension: bool, optional
    :param use_pickle: Whether to use pickle for data serialization. Defaults to False.
    :type use_pickle: bool, optional
    :param skip: Number of documents to skip in the collection. Defaults to 0.
    :type skip: int, optional
    :param workers: Number of workers to use for parallel processing. Defaults to 5.
    :type workers: int, optional
    :param multigraph: Whether the graph is a multigraph. Defaults to False.
    :type multigraph: bool, optional
    :param topology_data_field_name: Field name for topology data in the collection. Defaults to "topology data".
    :type topology_data_field_name: str, optional
    :param df: Whether to return the data as a DataFrame. Defaults to False.
    :type df: bool, optional
    :param args: Additional arguments to retrieve from the collection documents.
    :returns: A list of tuples containing the graph and its corresponding ID (and any requested fields), 
        or a DataFrame if df is True.
    :rtype: list or pandas.DataFrame
    """
    # Client to connect to database, change port number to whatever your tunnel is using
    client = pymongo.MongoClient('mongodb://localhost:{}'.format(port), username=user, password=pwd)

    results = read_data(db_name, collection_name, *args, find_dic=find_dic,
                        max_count=max_count, skip=skip)

    graph_list = []
    
    # reading into graph list (different ways for efficiency)
    if list_comprehension:
        if node_data:
            graph_list = [(Tools.read_database_topology(result[topology_data_field_name], node_data=result["node data"]),
                           result["_id"]) for result in results]
        else:
            graph_list = [(Tools.read_database_topology(result[topology_data_field_name]), result["_id"]) for result in results]
    else:
        if parralel:
            # parralel data read using ray
            if node_data:
                # if node data is required in the networkx graphs
                ray.init()

                apply_node_data = lambda result, args: (
                Tools.read_database_topology(result[topology_data_field_name], node_data=result["node data"]),
                result["_id"], *(result[arg] for arg in args))
                apply_node_data = ray.remote(apply_node_data)
                graph_list = ray.get(
                    [apply_node_data.remote(result, args) for result in tqdm(results, desc="reading data")])

                ray.shutdown()
            else:
                ray.init()
                apply_topology_data = lambda result, args: (
                Tools.read_database_topology(result[topology_data_field_name]), result["_id"], *(result[arg] for arg in args))
                apply_topology_data = ray.remote(apply_topology_data)
                graph_list = ray.get(
                    [apply_topology_data.remote(result, args) for result in tqdm(results, desc="reading data")])
                ray.shutdown()
            
        else:
            # can read as pandas dataframe
            if df:
                    df_column_data = [[result[arg] for arg in args] for result in tqdm(results)]
                    df = {arg: [item[ind] for item in df_column_data] for ind, arg in enumerate(args)}
                    df = pd.DataFrame.from_dict(df)
                    return df
            if node_data:
                graph_list = [(Tools.read_database_topology(result[topology_data_field_name], node_data=result["node data"], multigraph=multigraph),
                               result["_id"], *(result[arg] for arg in args)) for result in
                              tqdm(results, desc="reading data in {}".format(collection_name))]
            else:
                graph_list = [(Tools.read_database_topology(result[topology_data_field_name], multigraph=multigraph), result["_id"],
                               *(result[arg] for arg in args)) for result in tqdm(results, desc="reading data in {}".format(collection_name))]


    client.close()
    return graph_list

def insert_graph(graph, db_name, collection_name, k=None,
                 scaling_factor=None, node_data=None,
                 use_pickle=False, assert_data=False,
                 **kwargs):
    """
    Inserts a graph into the database.

    :param graph: Graph to save.
    :type graph: nx.Graph
    :param db_name: Name of the database to save to.
    :type db_name: str
    :param collection_name: Name of the collection to save to.
    :type collection_name: str
    :param k: k value to save. Defaults to None.
    :type k: int, optional
    :param scaling_factor: Scaling factor to save. Defaults to None.
    :type scaling_factor: float, optional
    :param node_data: Whether to save node data. Defaults to None.
    :type node_data: bool, optional
    :param use_pickle: Whether to use pickle for data serialization. Defaults to False.
    :type use_pickle: bool, optional
    :param assert_data: Whether to assert data types. Defaults to False.
    :type assert_data: bool, optional
    :param kwargs: Other arguments to save.
    :type kwargs: dict
    :returns: None
    :rtype: None
    """
    
    alpha_ACMN = lambda N_ACMN, L_ACMN: (2 * L_ACMN) / (
            N_ACMN * (N_ACMN - 1))  # lambda function for connectivity
    
    # convert networkx graph to dictionary
    graph_data = nx.to_dict_of_dicts(graph)
    Tools.graph_to_database_topology(graph)

    # some legacy code for saving node data not as pickle
    if use_pickle:
        graph_data = pickle.dumps(graph_data)
    else:
        graph_data = {
            str(y): {str(z): str(graph_data[y][z]) for z in graph_data[y].keys()} for y
            in graph_data.keys()}
        
    # create dictionary to save
    topology_dict = topology_data_template.copy()
    topology_dict["topology data"] = graph_data
    topology_dict["connectivity"] = alpha_ACMN(len(list(graph.nodes)),
                                               len(list(graph.edges)))
    topology_dict["nodes"] = len(list(graph.nodes()))
    topology_dict["edges"] = len(list(graph.edges()))
    topology_dict["mean k"] = k
    if scaling_factor != None:
        topology_dict["scaling factor"] = scaling_factor
    if node_data == True:
        node_data = Tools.node_data_to_database(dict(graph.nodes.data()), use_pickle=use_pickle)
        topology_dict["node data"] = node_data
    for key, value in kwargs.items():
        topology_dict[key] = value


    # assertion to test that types are correct for mongodb
    if assert_data:
        Tools.assert_python_types(topology_dict)
    # function to insert data into database
    insert_data(db_name, collection_name, topology_dict)



def insert_data(db_name, collection_name, data_dic):
    """
    Inserts data into the specified database collection.

    :param db_name: Name of the database.
    :type db_name: str
    :param collection_name: Name of the collection to insert data into.
    :type collection_name: str
    :param data_dic: Dictionary of data to insert.
    :type data_dic: dict
    :returns: The result of the insert operation.
    :rtype: pymongo.results.InsertOneResult
    """
    client = pymongo.MongoClient('mongodb://localhost:{}'.format(port), username=user, password=pwd)
    db = client[db_name]
    data = db[collection_name]
    inserted_tag = data.insert_one(data_dic)
    client.close()
    return inserted_tag


def find_dict_argv(*args):
    """
    Creates a PyMongo query object from the given arguments. This function has not been used a lot and generally it is just better to use
    your own query object for mongoDB.

    The arguments are expected to be in a form such as:
    "value1 <= $param$ >= value2" or "$param$ == value1".
    This function parses these conditions and returns a corresponding dictionary
    that can be used as a query in a PyMongo find operation.

    :param args: Conditions for the query in string form, using special markers for parameters and operators.
    :type args: tuple
    :returns: A dictionary representing a PyMongo query.
    :rtype: dict
    """
    import re

    # Initialize the dictionary that will store the query
    find_dict = {}

    # Each argument represents a query to parse
    for arg in args:
        # Locate the parameter enclosed by $...$
        node_ind = re.search(r"\$([^']*)\$", arg).start()
        node = re.findall(r"\$([^']*)\$", arg)[0]

        # Extract all comparison symbols in the argument
        conditions = re.findall(r"[<>=^\s]", arg)
        conditions_ind = re.search(r"[<>=^\s]", arg).start()

        # Extract all numeric values in the argument
        numbers = re.findall(r"[-+]?\d+\.\d+|\d+", arg)
        if len(numbers) == 0:
            # If there are no direct numeric matches, take the last split token
            numbers = arg.split()[-1]

        # Prepare a list of discovered condition markers
        conds = []
        i = 0

        # Identify conditions such as >, <, >=, <=, ==, using the correct order
        for ind, char in enumerate(conditions):
            if char == ">" or char == "<":
                # Handling reversed argument ordering when the param is after the operator
                if conditions_ind < node_ind and i == 0:
                    combo = conditions[ind] + conditions[ind + 1]
                    if combo == "> ":
                        cond_key = "$lt"
                        i += 1
                    elif combo == ">=":
                        cond_key = "$lte"
                        i += 1
                    elif combo == "< ":
                        cond_key = "$gt"
                        i += 1
                    elif combo == "<=":
                        cond_key = "$gte"
                        i += 1
                else:
                    combo = conditions[ind] + conditions[ind + 1]
                    if combo == "> ":
                        cond_key = "$gt"
                    elif combo == ">=":
                        cond_key = "$gte"
                    elif combo == "< ":
                        cond_key = "$lt"
                    elif combo == "<=":
                        cond_key = "$lte"
            elif char == "=":
                # Detect exact equality when encountering "=="
                if conditions[ind] + conditions[ind + 1] == "==":
                    cond_key = "e"
                    conds.append(cond_key)
                    break
                else:
                    continue
            else:
                continue

            conds.append(cond_key)

        # If the only condition is exact equality, store the parameter directly
        if len(conds) == 1 and conds[0] == "e":
            try:
                find_dict[node] = float(numbers[0])
            except:
                find_dict[node] = numbers
            continue
        else:
            # Otherwise, build a dictionary of one or more range-based operators
            find_dict[node] = {}

        # Map each discovered condition to the appropriate numeric value
        for ind, key in enumerate(conds):
            find_dict[node][key] = float(numbers[ind])

    return find_dict


def read_data(db_name, collection_name, *args, find_dic=None, max_count=1000000, skip=0, parralel=False):
    """
    Reads data from a MongoDB collection and returns a PyMongo query object.

    :param db_name: Name of the database to find documents from.
    :type db_name: str
    :param collection_name: Name of the collection to find documents from.
    :type collection_name: str
    :param find_dic: Dictionary specifying the query conditions. If None, the query is derived from *args.
    :type find_dic: dict, optional
    :param max_count: Maximum number of documents to return. Defaults to 1000000.
    :type max_count: int, optional
    :param skip: Number of documents to skip before returning results. Defaults to 0.
    :type skip: int, optional
    :param parralel: If True, the function returns a list containing the PyMongo cursor for parallel processing. Defaults to False.
    :type parralel: bool, optional
    :param args: Additional query conditions in string form, parsed if find_dic is not provided.
    :returns: A PyMongo cursor, or a list with one cursor if parralel is True.
    :rtype: pymongo.cursor.Cursor or list
    """
    # Connect to MongoDB
    client = pymongo.MongoClient('mongodb://localhost:{}'.format(port), username=user, password=pwd)
    
    # If no explicit query dictionary is provided, parse conditions from *args
    if not find_dic:
        find_dic = find_dict_argv(*args)
    
    # Access the specified database and collection
    db = client[db_name]
    data = db[collection_name]
    
    # Perform the query, limiting the number of documents and skipping as needed
    find_results = data.find(find_dic).limit(max_count).skip(skip)
    
    # If parallel processing is requested, return a list containing the cursor
    if parralel:
        return [find_results]
    else:
        return find_results


def delete_collection(db_name, collection_name):
    """
    Deletes a collection from the specified database.

    :param db_name: Name of the database to delete the collection from.
    :type db_name: str
    :param collection_name: Name of the collection to delete.
    :type collection_name: str
    :returns: None
    :rtype: None
    """
    # Connect to the specified database
    client = pymongo.MongoClient('mongodb://localhost:{}'.format(port), username=user, password=pwd)
    db = client[db_name]
    collection = db[collection_name]
    
    # Drop the specified collection
    collection.drop()
    client.close()


def read_data_into_pandas(db_name, collection_name, find_dic=None, max_count=1000000,
                          names=None, *args):
    """
    Reads a query from the database into a pandas DataFrame.

    :param db_name: Name of the database to search.
    :type db_name: str
    :param collection_name: Name of the collection to search.
    :type collection_name: str
    :param find_dic: Dictionary query to use for search. If None and names is provided, the query is built from names.
    :type find_dic: dict, optional
    :param max_count: Maximum count of query results to return. Defaults to 1000000.
    :type max_count: int, optional
    :param names: Name(s) of topologies to search for. Can be a list or a single value. If provided, automatically builds find_dic.
    :type names: list or str, optional
    :param args: Additional query conditions in string form, parsed if find_dic is not provided.
    :returns: A pandas DataFrame containing search results.
    :rtype: pandas.DataFrame
    """
    # Connect to the database
    client = pymongo.MongoClient('mongodb://localhost:{}'.format(port), username=user, password=pwd)

    # If names are provided but find_dic is not, build a query using names
    if names != None:
        try:
            names_length = len(names)
            find_dic = {"name": {"$in": names}}
        except:
            find_dic = {"name": names}

    # Perform the query and load results into a DataFrame
    results = read_data(db_name, collection_name, find_dic=find_dic, max_count=max_count, *args)
    df = pd.DataFrame(list(results))
    
    # Close the database connection
    client.close()
    return df


def read_topology_data(result, node_data):
    """
    Reads topology data from a result tuple and returns a graph with its corresponding ID and additional arguments.

    :param result: A tuple containing the topology data, node data, ID, and additional arguments.
    :type result: tuple
    :param node_data: Whether to read node data as well.
    :type node_data: bool
    :returns: A tuple containing the graph, its ID, and any additional arguments.
    :rtype: tuple
    """
    topology_result = result[0]
    node_result = result[1]
    _id_result = result[2]
    if len(result) > 3:
        args = result[3:]
    else:
        args = ()

    print(_id_result)
    
    # Read the topology data, handling both dictionary and pickled formats
    if type(topology_result) is dict:
        graph = Tools.read_database_topology(topology_result, use_pickle=False)
    else:
        graph = Tools.read_database_topology(topology_result, use_pickle=True)

    # If node data is requested, read and set node attributes
    if node_data:
        if type(node_result) is dict:
            nx.set_node_attributes(graph, Tools.read_database_node_data(node_result, use_pickle=False))
        else:
            nx.set_node_attributes(graph, Tools.read_database_node_data(node_result, use_pickle=True))

    return (graph, _id_result, *args)

def update_data_with_id(db_name, collection_name, _id, newvals):
    """
    Method to update data given it's unique id (normally used with graph lists whih
    reutrns a graph and id which can be used to update values.
    :param db_name:         Database where to update data
    :param collection_name: Collection where to update data
    :param _id:             _id to use for the data.
    :param newvals:         newvals to which to assign data e.g. {"$set": {"S": S}}
    :return: None
    """
    # Client to connect to database, change port number to whatever your tunnel is using
    client = pymongo.MongoClient('mongodb://localhost:{}'.format(port), username=user, password=pwd)
    db = client[db_name]
    data = db[collection_name]
    # Tools.assert_python_types(newvals)
    data.update_one({"_id": _id}, newvals)
    client.close()
    return None

def convert_topology_to_pickle(db_name, collection_name,
                               new_collection_name,
                               *args, find_dic={},
                               max_count=100000000):
    """
    Converts topology data in a MongoDB collection to a pickled format and inserts it into a new collection.

    :param db_name: Name of the database.
    :type db_name: str
    :param collection_name: Name of the collection containing the original topology data.
    :type collection_name: str
    :param new_collection_name: Name of the new collection to insert the pickled topology data.
    :type new_collection_name: str
    :param find_dic: Dictionary query to use for search. Defaults to an empty dictionary.
    :type find_dic: dict, optional
    :param max_count: Maximum count of query results to return. Defaults to 100000000.
    :type max_count: int, optional
    :param args: Additional query conditions in string form, parsed if find_dic is not provided.
    :returns: None
    :rtype: None
    """
    # Read data from the original collection
    results = read_data(db_name, collection_name, *args, find_dic=find_dic,
                        max_count=max_count)

    # Process each item in the results
    for item in results:
        data_dic = {}
        for key in item:
            if key == "topology data":
                # Convert topology data to pickled format
                graph = Tools.read_database_topology(item["topology data"], use_pickle=False)
                nx.set_node_attributes(graph, Tools.read_database_node_data(item["node data"], use_pickle=False))
                graph_data = nx.to_dict_of_dicts(graph)
                graph_data = pickle.dumps(graph_data)
                data_dic["topology data"] = graph_data

            elif key == "node data":
                # Convert node data to pickled format
                node_data = Tools.node_data_to_database(dict(graph.nodes.data()), use_pickle=True)
                data_dic["node data"] = node_data
            else:
                data_dic[key] = item[key]
        
        # Insert the converted data into the new collection
        insert_data(db_name, new_collection_name, data_dic)





