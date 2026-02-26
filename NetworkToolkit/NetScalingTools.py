import networkx as nx


class Scaling():
    def __init__(self, rwa_data, topology_data):
        self.rwa_ = rwa_data
        self.topology_ = topology_data

    def links_dividing(self, original_list,split_list):
        for i in range(len(original_list) - 1):
            pair = [original_list[i], original_list[i + 1]]
            split_list.append(pair)
        return split_list

    def link_cong_(self):
        # print(self.rwa_, self.topology_)
        # print('edges list = ', list(self.topology_.edges))
        # print('number of channels: ', len(self.rwa_))
        congestion_ = dict(zip(list(self.topology_.edges), [0]*len(list(self.topology_.edges))))
        for ch_no in self.rwa_:
            # print('ch:', ch_no, 'lps:', self.rwa_[ch_no])
            for LPs in self.rwa_[ch_no]:
                LPs_to_sub_links = []
                LP_links = self.links_dividing(LPs, LPs_to_sub_links)
                for edges in LP_links:
                    if any(value == tuple(edges) for value in congestion_):
                        congestion_[tuple(edges)] += 1
                    else:
                        new_edge = [edges[1], edges[0]]
                        congestion_[tuple(new_edge)] += 1

        return congestion_

