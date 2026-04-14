import pandas as pd
import numpy as np
import networkx as nx
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))
from data_loading import load_banking_data, load_nft_data, load_elliptic_data
from data_cleaning import clean_banking_data
from nft_data_cleaning import clean_nft_data
from feature_engineering import create_account_features
from graph_preparation import prepare_graph_data
from graph_modeling import build_banking_graph, build_nft_graph, build_elliptic_graph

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

G_banking, suspicious_scc = build_banking_graph(edge_list, account_features)

def detect_circular_funds(G, transactions, accounts, min_cycle_length=2,
                           max_cycle_length=8, min_total_amount=1000):
    """
    Pipeline lengkap untuk mendeteksi circular funds.
    
    Langkah:
    1. Identifikasi SCC mencurigakan
    2. Ekstrak cycles dari SCC
    3. Filter cycles berdasarkan threshold bisnis
    4. Enrich dengan data akun & transaksi
    5. Buat laporan
    
    Parameters:
        min_cycle_length: Cycle minimum (2 = A→B→A)
        max_cycle_length: Cycle maksimum untuk analisis (terlalu panjang = noise)
        min_total_amount: Minimum total dana dalam cycle (filter noise)
    """
    
    print("🔍 CIRCULAR FUNDS DETECTION PIPELINE")
    print("=" * 60)
    
    # ── LANGKAH 1: SCC Analysis ──────────────────────────────
    print("\n[STEP 1] Identifying Strongly Connected Components...")
    sccs = list(nx.strongly_connected_components(G))
    suspicious_sccs = [scc for scc in sccs if len(scc) >= min_cycle_length]
    
    print(f"  Total SCCs: {len(sccs):,}")
    print(f"  Suspicious SCCs (≥{min_cycle_length} nodes): {len(suspicious_sccs)}")
    
    all_suspicious_nodes = set()
    for scc in suspicious_sccs:
        all_suspicious_nodes.update(scc)
    
    # ── LANGKAH 2: Extract Cycles ─────────────────────────────
    print(f"\n[STEP 2] Extracting cycles (length {min_cycle_length}-{max_cycle_length})...")

    # Filter: hanya SCC kecil (2-10 node) yang dienumerasi cyclenya
    # SCC besar = terlalu banyak cycle, gunakan SCC membership sebagai proxy
    small_sccs = [scc for scc in suspicious_sccs if len(scc) <= 10]
    large_sccs = [scc for scc in suspicious_sccs if len(scc) > 10]

    print(f"  SCC kecil (2-10 node): {len(small_sccs)} → akan dicari cyclenya")
    print(f"  SCC besar (>10 node):  {len(large_sccs)} → ditandai suspicious tanpa enumerasi")

    # Kumpulkan node dari SCC kecil saja untuk cycle enumeration
    small_scc_nodes = set()
    for scc in small_sccs:
        small_scc_nodes.update(scc)

    # Node dari SCC besar langsung ditandai suspicious
    large_scc_nodes = set()
    for scc in large_sccs:
        large_scc_nodes.update(scc)

    print(f"  Node dalam small SCC: {len(small_scc_nodes)}")
    print(f"  Node dalam large SCC: {len(large_scc_nodes)} (langsung suspicious)")

    # Jalankan simple_cycles HANYA pada small SCC
    detected_cycles = []
    if small_scc_nodes:
        G_sub = G.subgraph(small_scc_nodes)
        try:
            for cycle in nx.simple_cycles(G_sub):
                if min_cycle_length <= len(cycle) <= max_cycle_length:
                    detected_cycles.append(cycle)
                if len(detected_cycles) >= 5000:
                    print("  ⚠️  Cycle limit 5,000 reached. Truncating...")
                    break
        except Exception as e:
            print(f"  ⚠️  Error: {e}")

    print(f"  Raw cycles detected: {len(detected_cycles):,}")
    
    # ── LANGKAH 3: Enrich Cycles dengan Data Transaksi ───────
    print("\n[STEP 3] Enriching cycles with transaction data...")
    
    enriched_cycles = []
    
    for cycle in detected_cycles:
        # Hitung total amount dalam cycle ini
        total_amount = 0
        fraud_edges = 0
        total_edges = len(cycle)
        
        for i in range(len(cycle)):
            u = cycle[i]
            v = cycle[(i + 1) % len(cycle)]  # Next node (modulo untuk kembali ke awal)
            
            if G.has_edge(u, v):
                edge_data = G[u][v]
                total_amount += edge_data.get('weight', 0)
                if edge_data.get('fraud_ratio', 0) > 0:
                    fraud_edges += 1
        
        # Cek apakah akun dalam cycle adalah fraud account
        fraud_accounts_in_cycle = sum(
            1 for node in cycle 
            if G.nodes[node].get('is_fraud', False)
        )
        
        enriched_cycles.append({
            'cycle_nodes': cycle,
            'cycle_length': len(cycle),
            'cycle_str': '→'.join(map(str, cycle)) + f'→{cycle[0]}',
            'total_amount': total_amount,
            'fraud_edges': fraud_edges,
            'fraud_accounts': fraud_accounts_in_cycle,
            'fraud_account_ratio': fraud_accounts_in_cycle / len(cycle),
            'all_fraud': fraud_accounts_in_cycle == len(cycle),
            'suspicion_score': (
                fraud_accounts_in_cycle / len(cycle) * 0.5 +  # 50% weight ke fraud accounts
                (fraud_edges / total_edges) * 0.3 +           # 30% weight ke fraud edges
                min(total_amount / 1_000_000, 1) * 0.2        # 20% weight ke amount
            )
        })
    
    cycle_df = pd.DataFrame(enriched_cycles)
    
    # ── LANGKAH 4: Filter Berdasarkan Threshold ───────────────
    print(f"\n[STEP 4] Filtering by business thresholds...")
    print(f"  Minimum total amount: ${min_total_amount:,}")
    
    if not cycle_df.empty:
        cycle_df_filtered = cycle_df[
            cycle_df['total_amount'] >= min_total_amount
        ].copy()
        
        # Sort by suspicion score (tertinggi = paling mencurigakan)
        cycle_df_filtered = cycle_df_filtered.sort_values(
            'suspicion_score', ascending=False
        )
        
        print(f"  Cycles setelah filter amount: {len(cycle_df_filtered):,}")
        print(f"\n  Top 5 Most Suspicious Cycles:")
        print(cycle_df_filtered[['cycle_str', 'cycle_length', 'total_amount', 
                                   'fraud_accounts', 'suspicion_score']].head(5).to_string())
    else:
        cycle_df_filtered = pd.DataFrame()
        print("  Tidak ada cycle yang memenuhi threshold")
    
    # ── LANGKAH 5: Summary Report ─────────────────────────────
    print(f"\n[STEP 5] Summary Report:")
    print(f"  ┌─────────────────────────────────────────────────┐")
    print(f"  │ CIRCULAR FUNDS DETECTION SUMMARY                │")
    print(f"  ├─────────────────────────────────────────────────┤")
    print(f"  │ Total suspicious SCCs:     {len(suspicious_sccs):>8,}             │")
    print(f"  │ Total accounts in SCCs:    {len(all_suspicious_nodes):>8,}             │")
    print(f"  │ Raw cycles detected:       {len(detected_cycles):>8,}             │")
    if not cycle_df_filtered.empty:
        print(f"  │ Cycles after filtering:    {len(cycle_df_filtered):>8,}             │")
        print(f"  │ Confirmed fraud cycles:    {cycle_df_filtered['all_fraud'].sum():>8,}             │")
        print(f"  │ Total suspicious amount:   ${cycle_df_filtered['total_amount'].sum():>14,.0f} │")
    print(f"  └─────────────────────────────────────────────────┘")
    
    return cycle_df_filtered, all_suspicious_nodes

# Jalankan deteksi
circular_funds_results, suspicious_accounts = detect_circular_funds(
    G_banking,
    transactions_clean,
    accounts_clean,
    min_cycle_length=2,
    max_cycle_length=6,
    min_total_amount=500
)

def analyze_alerts(alerts, transactions, accounts):
    """
    Menggunakan alert data (ground truth) untuk memvalidasi
    dan memahami pola circular funds.
    """
    print("📊 ALERT PATTERN ANALYSIS")
    print("=" * 50)
    
    # ── Cycle Alerts ──────────────────────────────────────────
    cycle_alerts = alerts[alerts['ALERT_TYPE'] == 'cycle']
    fanin_alerts = alerts[alerts['ALERT_TYPE'] == 'fan_in']
    
    print(f"\nAlert distribution:")
    print(f"  Cycle alerts:  {len(cycle_alerts):,} ({len(cycle_alerts)/len(alerts)*100:.1f}%)")
    print(f"  Fan-in alerts: {len(fanin_alerts):,} ({len(fanin_alerts)/len(alerts)*100:.1f}%)")
    
    # ── Amount Analysis ───────────────────────────────────────
    print(f"\nAmount analysis by alert type:")
    print(alerts.groupby('ALERT_TYPE')['TX_AMOUNT'].describe().round(2))
    
    # ── Akun yang Paling Banyak Muncul dalam Alert ────────────
    print(f"\nTop 10 akun paling sering muncul dalam cycle alerts:")
    cycle_senders = cycle_alerts['SENDER_ACCOUNT_ID'].value_counts().head(10)
    print(cycle_senders)
    
    # ── Validasi: Apakah Akun Alert Terdeteksi oleh Kita? ────
    print(f"\n🎯 VALIDASI HASIL DETEKSI:")
    alert_accounts = set(cycle_alerts['SENDER_ACCOUNT_ID']) | \
                     set(cycle_alerts['RECEIVER_ACCOUNT_ID'])
    
    detected_and_in_alert = suspicious_accounts & alert_accounts
    
    print(f"  Akun dalam cycle alerts (ground truth): {len(alert_accounts)}")
    print(f"  Akun yang kita deteksi sebagai suspicious: {len(suspicious_accounts)}")
    print(f"  Overlap (True Positive candidates): {len(detected_and_in_alert)}")
    
    if len(alert_accounts) > 0:
        recall = len(detected_and_in_alert) / len(alert_accounts)
        print(f"  Recall (dari ground truth): {recall:.2%}")
    
    return cycle_alerts, fanin_alerts

cycle_alerts, fanin_alerts = analyze_alerts(alerts_clean, transactions_clean, accounts_clean)