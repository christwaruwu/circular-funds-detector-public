import networkx as nx
import pandas as pd
import numpy as np
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent))
from data_loading import load_banking_data, load_nft_data, load_elliptic_data
from data_cleaning import clean_banking_data
from nft_data_cleaning import clean_nft_data
from feature_engineering import create_account_features
from graph_preparation import prepare_graph_data


def build_banking_graph(edge_list, account_features):
    print("🏗️  BUILDING BANKING GRAPH")
    print("=" * 50)

    G = nx.DiGraph()

    print("\n[1] Adding nodes with attributes...")
    for _, row in account_features.iterrows():
        G.add_node(
            row['ACCOUNT_ID'],
            customer_id   = row['CUSTOMER_ID'],
            account_type  = row.get('ACCOUNT_TYPE', 'Unknown'),
            is_fraud      = row['IS_FRAUD'],
            init_balance  = row['INIT_BALANCE'],
            tx_sent_count = row.get('tx_sent_count', 0),
            tx_recv_count = row.get('tx_recv_count', 0),
            net_flow      = row.get('net_flow', 0),
        )
    print(f"  Total nodes: {G.number_of_nodes():,}")

    print("\n[2] Adding edges with attributes...")
    for _, row in edge_list.iterrows():
        G.add_edge(
            row['source'],
            row['target'],
            weight      = row['weight'],
            tx_count    = row['tx_count'],
            avg_amount  = row['avg_amount'],
            fraud_ratio = row['fraud_ratio'],
            time_span   = row['time_span'],
        )
    print(f"  Total edges: {G.number_of_edges():,}")

    print("\n[3] Graph statistics:")
    print(f"  Nodes:   {G.number_of_nodes():,}")
    print(f"  Edges:   {G.number_of_edges():,}")
    print(f"  Density: {nx.density(G):.6f}")

    in_degrees  = [d for _, d in G.in_degree()]
    out_degrees = [d for _, d in G.out_degree()]
    print(f"  Avg in-degree:  {np.mean(in_degrees):.2f}")
    print(f"  Avg out-degree: {np.mean(out_degrees):.2f}")
    print(f"  Max in-degree:  {max(in_degrees)}")
    print(f"  Max out-degree: {max(out_degrees)}")

    self_loops = list(nx.selfloop_edges(G))
    print(f"  Self-loops: {len(self_loops)}")

    print("\n[4] Analyzing connectivity...")
    wcc = list(nx.weakly_connected_components(G))
    scc = list(nx.strongly_connected_components(G))
    print(f"  Weakly Connected Components:   {len(wcc):,}")
    print(f"  Strongly Connected Components: {len(scc):,}")

    suspicious_scc = [c for c in scc if len(c) > 1]
    print(f"  SCC dengan >1 node (berpotensi cycle): {len(suspicious_scc)}")

    return G, suspicious_scc


def build_nft_graph(nft_edge_list, collection_name=None):
    print(f"\n🏗️  BUILDING NFT GRAPH" +
          (f" [{collection_name}]" if collection_name else " [ALL COLLECTIONS]"))

    data = nft_edge_list if not collection_name else \
           nft_edge_list[nft_edge_list['collection_name'] == collection_name]

    G = nx.DiGraph()

    for _, row in data.iterrows():
        G.add_edge(
            row['from'],
            row['to'],
            trade_count     = row['trade_count'],
            total_value_usd = row['total_value_usd'],
            unique_tokens   = row['unique_tokens'],
            collection      = row.get('collection_name', 'unknown')
        )

    print(f"  Nodes (wallets):     {G.number_of_nodes():,}")
    print(f"  Edges (trade pairs): {G.number_of_edges():,}")

    mutual_edges = [(u, v) for u, v in G.edges() if G.has_edge(v, u) and u != v]
    print(f"  Mutual edges (wash trading): {len(mutual_edges)//2:,} pairs")

    return G


def build_elliptic_graph(elliptic_edges, elliptic_classes):
    print("\n🏗️  BUILDING ELLIPTIC BITCOIN GRAPH")

    G = nx.DiGraph()

    for _, row in elliptic_edges.iterrows():
        G.add_edge(row['txId1'], row['txId2'])

    class_map = dict(zip(elliptic_classes['txId'], elliptic_classes['class']))
    nx.set_node_attributes(G, class_map, 'label')

    print(f"  Total nodes: {G.number_of_nodes():,}")
    print(f"  Total edges: {G.number_of_edges():,}")

    illicit = [n for n, d in G.nodes(data=True) if d.get('label') == '1']
    licit   = [n for n, d in G.nodes(data=True) if d.get('label') == '2']
    unknown = [n for n, d in G.nodes(data=True) if d.get('label') == 'unknown']
    print(f"  Illicit nodes: {len(illicit):,}")
    print(f"  Licit nodes:   {len(licit):,}")
    print(f"  Unknown nodes: {len(unknown):,}")

    return G


if __name__ == "__main__":
    transactions_raw, accounts_raw, alerts_raw = load_banking_data()
    transactions_clean, accounts_clean, _ = clean_banking_data(
        transactions_raw, accounts_raw, alerts_raw
    )

    nft_all, nft_all_flagged = load_nft_data()
    nft_clean, _ = clean_nft_data(nft_all, nft_all_flagged)

    elliptic_features, elliptic_classes, elliptic_edges = load_elliptic_data()

    account_features = create_account_features(transactions_clean, accounts_clean)

    edge_list, nft_edge_list, wash_candidates = prepare_graph_data(
        transactions_clean, nft_clean
    )

    G_banking, suspicious_scc = build_banking_graph(edge_list, account_features)
    G_nft                     = build_nft_graph(nft_edge_list)
    G_elliptic                = build_elliptic_graph(elliptic_edges, elliptic_classes)
