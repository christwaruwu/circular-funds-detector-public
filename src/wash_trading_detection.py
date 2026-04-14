import pandas as pd
import numpy as np
import networkx as nx
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))
from data_loading import load_banking_data, load_nft_data
from data_cleaning import clean_banking_data
from nft_data_cleaning import clean_nft_data
from feature_engineering import create_account_features
from graph_preparation import prepare_graph_data
from graph_modeling import build_banking_graph

transactions_raw, accounts_raw, alerts_raw = load_banking_data()
transactions_clean, accounts_clean, alerts_clean = clean_banking_data(
    transactions_raw, accounts_raw, alerts_raw
)

nft_all, nft_all_flagged = load_nft_data()
nft_clean, nft_merged = clean_nft_data(nft_all, nft_all_flagged)

account_features = create_account_features(transactions_clean, accounts_clean)
edge_list, nft_edge_list, wash_candidates = prepare_graph_data(
    transactions_clean, nft_clean
)

G_banking, suspicious_scc = build_banking_graph(edge_list, account_features)

def detect_wash_trading_nft(nft_clean, nft_flagged_merged):
    """
    Mendeteksi wash trading dalam NFT data menggunakan multiple rules.
    
    Rules:
    R1: Wallet yang sama sebagai pengirim DAN penerima untuk token yang sama
    R2: Transaksi bolak-balik (A→B→A) dalam waktu singkat
    R3: Harga naik drastis dalam beberapa transaksi antar wallet yang sama
    R4: Wallet membeli NFT lalu menjual kembali ke diri sendiri (via intermediary)
    R5: Volume tinggi dari sedikit wallet (dominasi pasar)
    """
    
    print("🚨 WASH TRADING DETECTION — NFT")
    print("=" * 60)
    
    results = {}
    
    # ── RULE 1: Self-Trade (from == to) ───────────────────────
    print("\n[R1] Self-trades (same wallet sender & receiver)...")
    r1 = nft_clean[nft_clean['from'] == nft_clean['to']].copy()
    r1['wash_rule'] = 'R1_self_trade'
    print(f"  Self-trades detected: {len(r1):,}")
    if len(r1) > 0:
        print(f"  Collections affected: {r1['collection_name'].nunique()}")
    results['r1_self_trade'] = r1
    
    # ── RULE 2: Bolak-Balik Transaksi (A→B→A) ────────────────
    print("\n[R2] Back-and-forth trades (A→B then B→A, same token)...")
    
    # Buat pair key untuk setiap transaksi
    nft_sorted = nft_clean.sort_values('timestamp')
    
    wash_pairs = []
    # Untuk setiap token, cek apakah ada A→B diikuti B→A
    for (collection, token_id), group in nft_clean.groupby(['collection_name', 'token_id']):
        group = group.sort_values('timestamp').reset_index(drop=True)
        
        for i in range(len(group) - 1):
            tx_a = group.iloc[i]
            tx_b = group.iloc[i+1]
            
            # Cek: tx_a adalah A→B, tx_b adalah B→A
            if (tx_a['from'] == tx_b['to'] and tx_a['to'] == tx_b['from']):
                time_diff = tx_b['timestamp'] - tx_a['timestamp']
                
                wash_pairs.append({
                    'collection_name': collection,
                    'token_id': token_id,
                    'wallet_a': tx_a['from'],
                    'wallet_b': tx_a['to'],
                    'tx1_time': tx_a['timestamp'],
                    'tx2_time': tx_b['timestamp'],
                    'time_diff_seconds': time_diff,
                    'tx1_price_usd': tx_a['price_usd'],
                    'tx2_price_usd': tx_b['price_usd'],
                    'price_change_pct': (
                        (tx_b['price_usd'] - tx_a['price_usd']) / tx_a['price_usd'] * 100
                        if pd.notna(tx_a['price_usd']) and tx_a['price_usd'] > 0
                        else None
                    ),
                    'wash_rule': 'R2_back_and_forth'
                })
    
    r2 = pd.DataFrame(wash_pairs)
    print(f"  Back-and-forth pairs detected: {len(r2):,}")
    if not r2.empty:
        print(f"  Dengan time_diff < 1 jam: {(r2['time_diff_seconds'] < 3600).sum()}")
        print(f"  Dengan time_diff < 1 hari: {(r2['time_diff_seconds'] < 86400).sum()}")
        print(f"  Avg price change: {r2['price_change_pct'].mean():.1f}%")
    results['r2_back_and_forth'] = r2
    
    # ── RULE 3: Price Manipulation ────────────────────────────
    print("\n[R3] Price manipulation (rapid price increase via wash trading)...")
    
    if not r2.empty:
        # Wash trade dengan kenaikan harga > 50% dalam 24 jam
        rapid_pump = r2[
            (r2['price_change_pct'] > 50) & 
            (r2['time_diff_seconds'] < 86400)
        ]
        print(f"  Rapid price pump (>50% in 24h): {len(rapid_pump):,}")
        results['r3_price_pump'] = rapid_pump
    
    # ── RULE 4: High Frequency Wallet Pairs ───────────────────────
    print("\n[R4] High-frequency wallet pairs (same wallets trading repeatedly)...")

    # Hitung frekuensi setiap pasangan wallet (A→B)
    wallet_pair_freq = nft_clean.groupby(
        ['from', 'to']
    ).size().reset_index(name='trade_count')

    # Filter pasangan dengan trade ≥ 3
    high_freq = wallet_pair_freq[wallet_pair_freq['trade_count'] >= 3].copy()

    # Buat lookup set dari semua pasangan yang ada
    # Format: (from, to) sebagai tuple dalam set → O(1) lookup
    pair_set = set(zip(wallet_pair_freq['from'], wallet_pair_freq['to']))

    # Cek apakah pasangan balik (B→A) juga ada — tanpa .apply()
    high_freq['has_reverse'] = [
        (row['to'], row['from']) in pair_set
        for _, row in high_freq.iterrows()
    ]

    bilateral_wash = high_freq[high_freq['has_reverse']].copy()

    print(f"  High-freq pairs (≥3 trades): {len(high_freq):,}")
    print(f"  Bilateral wash pairs:        {len(bilateral_wash):,}")
    results['r4_high_freq_pairs'] = bilateral_wash
    
    # ── RULE 5: Validasi dengan Flagged Data ──────────────────
    print("\n[R5] Validation against ground truth (flagged_nfts)...")
    
    flagged_tokens = nft_flagged_merged[nft_flagged_merged['flagged_trades'] > 0]
    print(f"  Total flagged tokens (ground truth): {len(flagged_tokens):,}")
    
    if not r2.empty:
        # Berapa banyak token yang kita deteksi ada di flagged list?
        detected_tokens = set(r2['token_id'])
        flagged_token_ids = set(flagged_tokens['token_id'])
        overlap = detected_tokens & flagged_token_ids
        print(f"  Tokens kita deteksi: {len(detected_tokens):,}")
        print(f"  Overlap dengan ground truth: {len(overlap):,}")
        if len(detected_tokens) > 0:
            precision = len(overlap) / len(detected_tokens)
            print(f"  Precision: {precision:.2%}")
    
    # ── Summary ───────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"WASH TRADING DETECTION SUMMARY")
    print(f"{'='*60}")
    print(f"  R1 Self-trades:          {len(results.get('r1_self_trade', [])):>6,}")
    print(f"  R2 Back-and-forth:       {len(results.get('r2_back_and_forth', [])):>6,}")
    print(f"  R3 Price pump:           {len(results.get('r3_price_pump', [])):>6,}")
    print(f"  R4 High-freq bilateral:  {len(results.get('r4_high_freq_pairs', [])):>6,}")
    
    return results

wash_results = detect_wash_trading_nft(nft_clean, nft_merged)

def detect_banking_wash_trading(G, edge_list, min_reciprocal_ratio=0.8):
    """
    Mendeteksi pola wash trading dalam banking data.
    
    Fokus pada: pasangan akun yang terus-menerus mengirim dan menerima
    dana satu sama lain (reciprocal transactions).
    """
    print("\n🚨 WASH TRADING DETECTION — BANKING")
    print("=" * 60)
    
    # ── Reciprocal Edge Detection ─────────────────────────────
    print("\n[1] Finding reciprocal transaction pairs...")
    
    reciprocal_pairs = []
    
    for u, v in G.edges():
        if G.has_edge(v, u) and u < v:  # u < v untuk hindari duplikasi
            data_uv = G[u][v]
            data_vu = G[v][u]
            
            amount_uv = data_uv.get('weight', 0)
            amount_vu = data_vu.get('weight', 0)
            
            # Hitung rasio (seberapa simetris)
            if max(amount_uv, amount_vu) > 0:
                balance_ratio = min(amount_uv, amount_vu) / max(amount_uv, amount_vu)
            else:
                balance_ratio = 0
            
            reciprocal_pairs.append({
                'account_a': u,
                'account_b': v,
                'amount_a_to_b': amount_uv,
                'amount_b_to_a': amount_vu,
                'total_amount': amount_uv + amount_vu,
                'tx_count_a_to_b': data_uv.get('tx_count', 0),
                'tx_count_b_to_a': data_vu.get('tx_count', 0),
                'total_tx': data_uv.get('tx_count', 0) + data_vu.get('tx_count', 0),
                'balance_ratio': balance_ratio,
                'fraud_a': G.nodes[u].get('is_fraud', False),
                'fraud_b': G.nodes[v].get('is_fraud', False),
                'both_fraud': G.nodes[u].get('is_fraud', False) and G.nodes[v].get('is_fraud', False),
                'wash_suspicion': balance_ratio >= min_reciprocal_ratio,
            })
    
    reciprocal_df = pd.DataFrame(reciprocal_pairs)
    
    if not reciprocal_df.empty:
        wash_banking = reciprocal_df[reciprocal_df['wash_suspicion']]
        print(f"  Total reciprocal pairs: {len(reciprocal_df):,}")
        print(f"  Highly balanced (≥{min_reciprocal_ratio:.0%} ratio): {len(wash_banking):,}")
        print(f"  Both accounts fraud: {wash_banking['both_fraud'].sum():,}")
        print(f"  Total suspicious amount: ${wash_banking['total_amount'].sum():,.0f}")
    
    return reciprocal_df

reciprocal_df = detect_banking_wash_trading(G_banking, edge_list)