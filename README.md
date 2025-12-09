# Network-Toolkit

## Dependencies
### NetworkToolkit
To setup NetworkToolkit git clone repository and run the following:
`pip install -e <NetworkToolkit path> -r <path to package/requirements.txt>`


## Description
The package code resides in NetworkToolkit, where most the useful functions will be. Main use case with be creating a Network object, which will have a PhysicalLayer, Routing and Demand object inside its creation.
## Keeping the Code Up-to-date
To keep the code up to date, one needs to take part in effective git version control management. A normal workflow would consist of pulling the master branch, creating your own branch to work on your features, then to commit your changes as you develop your code (to this branch). When you want to add features to the master branch, merge your branch to the master, then push it to the remote source.
Make sure your local project is up to date. Then develop within your own branch, commit as you make changes. Write tests to test the working of your code, when ready to merge to master, create a merge request and assign **uceeatz** as the assignee.

## Using MongoDB Database
If using the database, you will have to configure the client portname corresponding to the port you are using (depends on which server you are running code). Since the database lives on lyon.ee.ucl.ac.uk on port 27018 you will need to SSH tunnel if using another server for computation. If running code on barcelona use the following client:
```python
client = pymongo.MongoClient('mongodb://localhost:27019')
```
If using another server configure your ssh tunnel like this:
```
ssh -Nf -L <localportnumber>:localhost:27019 mammoth
```
Then configure your client correspondingly:
```python
client = pymongo.MongoClient('mongodb://localhost:<localportnumber>')
```
Current mongodb database is hosten on mammoth.ee.ucl.ac.uk:27019.

## Example Database
There are three main methods in Database that are useful:
1. Reading a set of graphs via a query, the results comes as [(graph1, _id1), ..., (graphn, idn)]
```python
import NetworkToolkit as nt
graph_list = read_topology_dataset_list("Topology_Data", "ER", find_dic={"nodes": 8, "mean k": 3})[:100]
```
2. Reading datasets into a pandas dataframe
```python
import NetworkToolkit as nt
df = nt.Database.read_data_into_pandas("Topology_Data", "ER", find_dic={"nodes": 14, "mean k":4})
```
3. Updating data with an id from the graph list
```python 
nt.Database.update_data_with_id("Topology_Data", "real", graph[1], {"$set":{"FF_kSP Capacity Total":capacity, "FF_kSP Capacity Average":capacity_avg}})
```

