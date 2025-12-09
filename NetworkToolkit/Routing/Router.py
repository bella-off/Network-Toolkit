import logging
from .Heuristics import Heuristics
from .ML import ML
from .ILP import ILP
logging.basicConfig(level=26)


class RWA(ML, ILP, Heuristics):
    """class that can take in a graph and store RWA methods for this graph.

    :param graph: an input graph generated from Topology
    """
    def __init__(self, graph, channels, channel_bandwidth, ksp=None):
        Heuristics.__init__(self,graph, channels, channel_bandwidth, ksp=ksp)
        ILP.__init__(self,graph, channels, channel_bandwidth)
        ML.__init__(self,graph, channels, channel_bandwidth)
    