from unittest import TestCase
import NetworkToolkit as nt
import pandas as pd
import networkx as nx
from pymongo import MongoClient
import os
import pickle


class TestDatabase(TestCase):
    """
    TestDatabase is a test suite for testing various functionalities of the nt.Database class.

    Methods
    -------
    setUpClass(cls):
        Sets up the MongoDB connection and inserts test data into the test_collection.

    tearDownClass(cls):
        Cleans up the test data by dropping the test_collection and closing the MongoDB connection.

    test_read_data(self):
        Tests the read_data method of nt.Database by querying the test_collection with different conditions.

    test_find_dict_argv(self):
        Tests the find_dict_argv method of nt.Database by converting query strings into MongoDB query dictionaries.

    test_read_data_into_pandas(self):
        Tests the read_data_into_pandas method of nt.Database by querying the test_collection and checking the returned DataFrame.

    test_read_topology_dataset_list(self):
        Tests the read_topology_dataset_list method of nt.Database by querying the test_collection and checking the returned list of graphs.

    test_insert_graph(self):
        Tests the insert_graph method of nt.Database by inserting a graph into the test_collection and verifying the insertion.

    test_delete_collection(self):
        Tests the delete_collection method of nt.Database by deleting the test_collection and verifying its deletion.

    test_download_data(self):
        Tests the download_data method of nt.Database by downloading data from the test_collection and verifying the saved files.

    test_update_data_with_id(self):
        Tests the update_data_with_id method of nt.Database by updating a document in the test_collection and verifying the update.

    test_convert_topology_to_pickle(self):
        Tests the convert_topology_to_pickle method of nt.Database by converting topology data to pickle format and verifying the conversion.
    """


    def test_read_data_into_pandas(self):
        """
        Tests the read_data_into_pandas function from the Database module.

        This test checks the following scenarios:
        - Querying for nodes greater than or equal to 10 and verifying the result is a DataFrame with 3 entries.

        :param self: The test case instance.
        :type self: unittest.TestCase
        """
        df = nt.Database.read_data_into_pandas("Topology_Data", "test_collection", "$nodes$ >= 10")
        self.assertIsInstance(df, pd.DataFrame)
        self.assertEqual(len(df), 3)

    def test_read_topology_dataset_list(self):
        """
        Tests the read_topology_dataset_list function from the Database module.

        This test checks the following scenarios:
        - Querying for nodes greater than or equal to 10 and verifying the result is a list of 3 graphs with their IDs.

        :param self: The test case instance.
        :type self: unittest.TestCase
        """
        graph_list = nt.Database.read_topology_dataset_list("Topology_Data", "test_collection", "$nodes$ >= 10")
        self.assertEqual(len(graph_list), 3)
        for graph, _id in graph_list:
            self.assertIsInstance(graph, nx.Graph)
            self.assertIsNotNone(_id)

    def test_insert_graph(self):
        """
        Tests the insert_graph function from the Database module.

        This test checks the following scenarios:
        - Inserting a graph and verifying it is correctly inserted by querying for nodes equal to 3.

        :param self: The test case instance.
        :type self: unittest.TestCase
        """
        graph = nx.Graph()
        graph.add_nodes_from([1, 2, 3])
        graph.add_edges_from([(1, 2), (2, 3)])
        nt.Database.insert_graph(graph, "Topology_Data", "test_collection", k=2, scaling_factor=1.0)
        results = nt.Database.read_data("Topology_Data", "test_collection", "$nodes$ == 3")
        self.assertEqual(len(list(results)), 1)

    def test_delete_collection(self):
        """
        Tests the delete_collection function from the Database module.

        This test checks the following scenarios:
        - Deleting a collection and verifying it no longer exists.

        :param self: The test case instance.
        :type self: unittest.TestCase
        """
        nt.Database.delete_collection("Topology_Data", "test_collection")
        collections = self.db.list_collection_names()
        self.assertNotIn("test_collection", collections)

    def test_download_data(self):
        """
        Tests the download_data function from the Database module.

        This test checks the following scenarios:
        - Downloading data and verifying the saved files exist and contain the correct data.

        :param self: The test case instance.
        :type self: unittest.TestCase
        """
        save_path = "test_database_data"
        if not os.path.exists(save_path):
            os.makedirs(save_path)
        nt.Database.download_data("Topology_Data", "test_collection", "$nodes$ >= 10", save_path=save_path)
        self.assertTrue(os.path.exists(os.path.join(save_path, "graphs.pickle")))
        self.assertTrue(os.path.exists(os.path.join(save_path, "dataframe.pickle")))
        with open(os.path.join(save_path, "graphs.pickle"), "rb") as handle:
            graph_list = pickle.load(handle)
            self.assertEqual(len(graph_list), 3)
        with open(os.path.join(save_path, "dataframe.pickle"), "rb") as handle:
            df = pickle.load(handle)
            self.assertIsInstance(df, pd.DataFrame)
            self.assertEqual(len(df), 3)
        # Clean up
        for file in os.listdir(save_path):
            os.remove(os.path.join(save_path, file))
        os.rmdir(save_path)

    def test_update_data_with_id(self):
        """
        Tests the update_data_with_id function from the Database module.

        This test checks the following scenarios:
        - Updating a document by its ID and verifying the update is correctly applied.

        :param self: The test case instance.
        :type self: unittest.TestCase
        """
        result = self.collection.find_one({"nodes": 10})
        _id = result["_id"]
        nt.Database.update_data_with_id("Topology_Data", "test_collection", _id, {"$set": {"alpha": 0.5}})
        updated_result = self.collection.find_one({"_id": _id})
        self.assertEqual(updated_result["alpha"], 0.5)

    def test_convert_topology_to_pickle(self):
        """
        Tests the convert_topology_to_pickle function from the Database module.

        This test checks the following scenarios:
        - Converting topology data to pickled format and verifying the conversion is correctly applied.

        :param self: The test case instance.
        :type self: unittest.TestCase
        """
        new_collection_name = "test_collection_pickle"
        nt.Database.convert_topology_to_pickle("Topology_Data", "test_collection", new_collection_name)
        new_collection = self.db[new_collection_name]
        results = new_collection.find()
        for result in results:
            self.assertIsInstance(result["topology data"], bytes)
            self.assertIsInstance(result["node data"], bytes)
        new_collection.drop()
