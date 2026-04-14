import pandas as pd
import numpy as np
import networkx as nx
from collections import defaultdict
import time
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))
from data_loading import load_banking_data, load_nft_data, load_elliptic_data
from data_cleaning import clean_banking_data
from nft_data_cleaning import clean_nft_data
from feature_engineering import create_account_features
from graph_preparation import prepare_graph_data
from graph_modeling import build_banking_graph, build_nft_graph, build_elliptic_graph

# ── Load semua data ───────────────────────────────────────────
transactions_raw, accounts_raw, alerts_raw = load_banking_data()
transactions_clean, accounts_clean, alerts_clean = clean_banking_data(
    transactions_raw, accounts_raw, alerts_raw
)

nft_all, nft_all_flagged = load_nft_data()
nft_clean, nft_merged = clean_nft_data(nft_all, nft_all_flagged)

elliptic_features, elliptic_classes, elliptic_edges = load_elliptic_data()

account_features = create_account_features(transactions_clean, accounts_clean)
edge_list, nft_edge_list, wash_candidates = prepare_graph_data(
    transactions_clean, nft_clean
)

# ── Bangun graph ──────────────────────────────────────────────
G_banking, suspicious_scc = build_banking_graph(edge_list, account_features)
G_nft                     = build_nft_graph(nft_edge_list)
G_elliptic                = build_elliptic_graph(elliptic_edges, elliptic_classes)

# ── Metode 1: DFS Cycle Detection ────────────────────────────

def dfs_cycle_detection(G):
    """
    Mendeteksi apakah ada cycle dalam directed graph menggunakan DFS.

    3-Color Algorithm:
    - WHITE (0): belum dikunjungi
    - GRAY  (1): sedang dalam DFS stack (rekursif aktif)
    - BLACK (2): sudah selesai dikunjungi

    Jika kita menemukan edge ke GRAY node = BACK EDGE = CYCLE!

    Complexity: O(V + E)

    Returns:
        has_cycle (bool): True jika ada cycle
        cycles (list): List cycle yang ditemukan
    """
    WHITE, GRAY, BLACK = 0, 1, 2
    color = {node: WHITE for node in G.nodes()}
    cycles_found = []

    def dfs_visit(u, path):
        color[u] = GRAY
        path.append(u)
        for v in G.neighbors(u):
            if color[v] == GRAY:
                cycle_start = path.index(v)
                cycle = path[cycle_start:] + [v]
                cycles_found.append(cycle)
            elif color[v] == WHITE:
                dfs_visit(v, path)
        path.pop()
        color[u] = BLACK

    for node in G.nodes():
        if color[node] == WHITE:
            dfs_visit(node, [])

    return len(cycles_found) > 0, cycles_found


print("🔍 METODE 1: DFS Cycle Detection")
print("Testing pada subgraph (100 node)...")

if suspicious_scc:
    sample_nodes = list(suspicious_scc[0])[:100]
    G_sub        = G_banking.subgraph(sample_nodes)

    start = time.time()
    has_cycle, dfs_cycles = dfs_cycle_detection(G_sub)
    elapsed = time.time() - start

    print(f"  Has cycle: {has_cycle}")
    print(f"  Cycles found: {len(dfs_cycles)}")
    print(f"  Time: {elapsed:.3f}s")

    if dfs_cycles:
        print(f"  Example cycle: {dfs_cycles[0]}")


#Metode 2: Tarjan's SCC Algorithm

sys.setrecursionlimit(15000)

def tarjans_scc(G):
    """
    Implementasi Tarjan's Algorithm untuk menemukan
    Strongly Connected Components (SCC).

    Setiap SCC dengan lebih dari 1 node PASTI mengandung cycle.

    Konsep kunci:
    - disc[v]: Discovery time node v
    - low[v]: Nilai terendah yang bisa dicapai dari subtree v
    - stack: Node yang sedang diproses
    - on_stack[v]: Apakah v ada di stack

    Jika low[v] == disc[v] → v adalah ROOT dari SCC baru

    Complexity: O(V + E) — LINEAR!

    Returns:
        sccs: List of sets, setiap set adalah satu SCC
    """
    timer    = [0]
    disc     = {}
    low      = {}
    on_stack = defaultdict(bool)
    stack    = []
    sccs     = []

    def strongconnect(v):
        disc[v] = low[v] = timer[0]
        timer[0] += 1
        stack.append(v)
        on_stack[v] = True

        for w in G.neighbors(v):
            if w not in disc:
                strongconnect(w)
                low[v] = min(low[v], low[w])
            elif on_stack[w]:
                low[v] = min(low[v], disc[w])

        if low[v] == disc[v]:
            scc = set()
            while True:
                w = stack.pop()
                on_stack[w] = False
                scc.add(w)
                if w == v:
                    break
            sccs.append(scc)

    for v in G.nodes():
        if v not in disc:
            strongconnect(v)

    return sccs


print("\n🔍 METODE 2: Tarjan's SCC Algorithm")
print("Running on banking graph...")

G_demo      = G_banking.subgraph(list(G_banking.nodes())[:1000])
start       = time.time()
tarjan_sccs = tarjans_scc(G_demo)
elapsed     = time.time() - start

scc_sizes  = [len(s) for s in tarjan_sccs]
suspicious = [(i, s) for i, s in enumerate(tarjan_sccs) if len(s) > 1]

print(f"  Total SCC ditemukan: {len(tarjan_sccs):,}")
print(f"  SCC dengan >1 node: {len(suspicious)}")
print(f"  SCC terbesar: {max(scc_sizes)} node")
print(f"  Waktu eksekusi: {elapsed:.3f}s")

#Metode 3: NetworkX Built-In

def networkx_cycle_analysis(G, max_cycle_length=10):

    print("\n🔍 METODE 3: NetworkX Analysis")

    #Strongly Connected Components
    print("\n[A] Strongly Connected Components...")
    sccs = list(nx.strongly_connected_components(G))
    scc_df = pd.DataFrame([{
        'scc_id'       : i,
        'size'         : len(scc),
        'nodes'        : list(scc),
        'is_suspicious': len(scc) > 1
    } for i, scc in enumerate(sccs)])

    suspicious_sccs = scc_df[scc_df['is_suspicious']]
    print(f"  Total SCC: {len(sccs):,}")
    print(f"  Suspicious SCC (size>1): {len(suspicious_sccs)}")
    print(f"  Total akun dalam suspicious SCC: {suspicious_sccs['size'].sum()}")

    cycle_accounts = set()
    for nodes_list in suspicious_sccs['nodes']:
        cycle_accounts.update(nodes_list)
    print(f"  Unique suspicious accounts: {len(cycle_accounts)}")

    #B. Simple Cycles
    print("\n[B] Finding simple cycles in suspicious subgraph...")

    #Ambil hanya SCC kecil (2-10 node)
    small_suspicious_scc = [
        row['nodes'] for _, row in suspicious_sccs.iterrows()
        if 2 <= row['size'] <= 10
    ]
    print(f"  SCC kecil (2-10 node): {len(small_suspicious_scc)}")

    small_scc_nodes = set()
    for nodes_list in small_suspicious_scc:
        small_scc_nodes.update(nodes_list)
    print(f"  Total node dalam small SCC: {len(small_scc_nodes)}")

    all_cycles = []
    if small_scc_nodes:
        G_small = G.subgraph(small_scc_nodes)
        try:
            for cycle in nx.simple_cycles(G_small):
                if len(cycle) <= max_cycle_length:
                    all_cycles.append({
                        'length'  : len(cycle),
                        'nodes'   : cycle,
                        'node_str': '→'.join(map(str, cycle)) + f'→{cycle[0]}'
                    })
                if len(all_cycles) >= 1000:
                    print("  ⚠️  Cycle limit 1,000 reached. Truncating...")
                    break
        except Exception as e:
            print(f"  ⚠️  Error: {e}")

    #KONVERSI ke DataFrame — INI yang sebelumnya hilang
    cycle_df = pd.DataFrame(all_cycles)

    if not cycle_df.empty:
        print(f"  Total cycles found: {len(cycle_df):,}")
        print(f"  Cycle length distribution:")
        print(cycle_df['length'].value_counts().sort_index())
    else:
        print("  Tidak ada cycle ditemukan dalam small SCC")

    #C. Condensation Graph
    print("\n[C] Building condensation graph...")
    condensation = nx.condensation(G, scc=sccs)
    print(f"  Condensation nodes: {condensation.number_of_nodes():,}")
    print(f"  Condensation edges: {condensation.number_of_edges():,}")

    #D. PageRank
    print("\n[D] Computing PageRank (node importance in fund flow)...")
    pagerank  = nx.pagerank(G, weight='weight', alpha=0.85)
    pr_series = pd.Series(pagerank).sort_values(ascending=False)
    print(f"  Top 5 highest PageRank accounts:")
    for acc_id, pr in pr_series.head(5).items():
        is_fraud = G.nodes[acc_id].get('is_fraud', 'N/A')
        print(f"    Account {acc_id}: PR={pr:.6f}, is_fraud={is_fraud}")

    return scc_df, cycle_df, cycle_accounts, pagerank


#Jalankan
scc_df, cycle_df, cycle_accounts, pagerank = networkx_cycle_analysis(
    G_banking, max_cycle_length=6
)

#PERBANDINGAN METODE

comparison_table = """
┌─────────────────────┬──────────────────┬───────────────────┬───────────────────┐
│ Aspek               │ DFS-based        │ Tarjan's SCC      │ NetworkX          │
├─────────────────────┼──────────────────┼───────────────────┼───────────────────┤
│ Kompleksitas        │ O(V+E)           │ O(V+E)            │ O(V+E) atau       │
│                     │                  │                   │ O(n·(V+E))        │
├─────────────────────┼──────────────────┼───────────────────┼───────────────────┤
│ Output              │ Individual       │ Kelompok SCC      │ Individual        │
│                     │ cycles           │                   │ cycles + SCC      │
├─────────────────────┼──────────────────┼───────────────────┼───────────────────┤
│ Kelebihan           │ Mudah dipahami   │ Paling efisien    │ Siap pakai,       │
│                     │ & dimodifikasi   │ untuk deteksi     │ banyak fitur      │
│                     │                  │ awal              │ tambahan          │
├─────────────────────┼──────────────────┼───────────────────┼───────────────────┤
│ Kekurangan          │ Recursion limit  │ Tidak langsung    │ simple_cycles()   │
│                     │ Python           │ kasih detail      │ lambat di graph   │
│                     │                  │ cycle             │ besar             │
├─────────────────────┼──────────────────┼───────────────────┼───────────────────┤
│ Best for            │ Edukasi,         │ Produksi,         │ Portfolio,        │
│                     │ small graphs     │ large graphs      │ rapid prototyping │
└─────────────────────┴──────────────────┴───────────────────┴───────────────────┘

REKOMENDASI WORKFLOW:
1. Gunakan Tarjan's SCC untuk identifikasi CEPAT area mencurigakan
2. Gunakan NetworkX simple_cycles() pada subgraph SCC yang mencurigakan
3. Gunakan DFS custom untuk penjelasan di interview / presentasi
"""
print(comparison_table)