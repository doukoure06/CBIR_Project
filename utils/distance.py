# utils/distance.py

from scipy.spatial import distance

def compute_distances(query_feat, dataset_feats, metric="euclidean"):
    dist_list = []
    for feat in dataset_feats:
        if metric == "euclidean":
            d = distance.euclidean(query_feat, feat)
        elif metric == "manhattan":
            d = distance.cityblock(query_feat, feat)
        elif metric == "chebyshev":
            d = distance.chebyshev(query_feat, feat)
        elif metric == "canberra":
            d = distance.canberra(query_feat, feat)
        dist_list.append(d)
    return dist_list

def get_top_matches(distances, top_n):
    return sorted(range(len(distances)), key=lambda i: distances[i])[:top_n]
