import NetworkToolkit as nt

if __name__ == "__main__":
    # to read from database there are two functions:
    # 1. nt.Database.read_data_into_pandas(db, collection, find_dic={}, max_count=<number>)
    #   * This reads data into a pandas DataFrame - it reads the whole document into a dataframe
    # 2. nt.Database.read_topology_dataset_list(db, collection, *fields, find_dic={}, max_count=<number>
    #   * This reads the data into a list of tuples - it reads only the specified fields into the list, 
    #     if no *fields are specified then only the graph, _id is read into the tuple.
    #   * If df=True is passed as an argument then the data is read into a pandas DataFrame


    # Example 1: Read all data into a pandas DataFrame
    rl_cut_df = nt.Database.read_data_into_pandas("TopologyDesignDB", 
                                                  "rl_greedy_bs_big_search_100000", 
                                                  find_dic={"ILP-connections Capacity":{"$exists":True},
                                                               "nodes":20}, 
                                                  max_count=10)
    # Example 2: Read specific data into a pandas DataFrame
    rl_cut =  nt.Database.read_topology_dataset_list("TopologyDesignDB", 
                                                     "rl_greedy_bs_big_search_100000", 
                                                     "ILP-connections Capacity", 
                                                     "ILP-throughput Capacity",
                                                     "ILP-connections routing channels", 
                                                     "ILP-connections gap", 
                                                     find_dic={"ILP-connections Capacity":{"$exists":True},
                                                               "nodes":20}, 
                                                     df=True)
    
    # Example 3: Read data into a list of tuples of (networx, _id)
    rl_cut_graphs =  nt.Database.read_topology_dataset_list("TopologyDesignDB", 
                                                     "rl_greedy_bs_big_search_100000",  
                                                     find_dic={"ILP-connections Capacity":{"$exists":True},
                                                               "nodes":20}, 
                                                     df=False)
    