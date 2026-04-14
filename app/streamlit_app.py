import streamlit as st
import pandas as pd
import numpy as np
import networkx as nx
import plotly.graph_objects as go
import plotly.express as px
from pathlib import Path
import pickle

# ── Page Config ───────────────────────────────────────────────
st.set_page_config(
    page_title="🔍 Fraud Graph Detector",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        text-align: center;
        padding: 1rem;
    }
</style>
""", unsafe_allow_html=True)

# ── Header ─────────────────────────────────────────────────────
st.markdown('<div class="main-header">🔍 Circular Funds & Wash Trading Detector</div>',
            unsafe_allow_html=True)
st.markdown("*Graph-Based Fraud Detection System | Built with NetworkX + Streamlit*")

# ── Load Data ──────────────────────────────────────────────────
@st.cache_data
def load_data():
    transactions = pd.read_csv("data/raw/transactions.csv")
    accounts = pd.read_csv("data/raw/accounts.csv")
    alerts = pd.read_csv("data/raw/alerts.csv")
    return transactions, accounts, alerts

@st.cache_resource
def load_graph():
    # Load pre-computed graph (simpan setelah preprocessing)
    with open("data/processed/banking_graph.pkl", "rb") as f:
        G = pickle.load(f)
    return G

try:
    transactions, accounts, alerts = load_data()
    st.success("✅ Data loaded successfully!")
except:
    st.error("❌ Could not load data. Please run preprocessing first.")
    st.stop()

# ── Sidebar Controls ───────────────────────────────────────────
with st.sidebar:
    # ── Toggle Tema ───────────────────────────────────────────
    st.markdown("### 🎨 Theme")
    theme = st.radio(
        "Pilih Tema",
        options=["🌙 Dark", "☀️ Light"],
        index=0,
        horizontal=True,
        key="theme_toggle"
    )

    if theme == "☀️ Light":
        st.markdown("""
        <style>
            .stApp,
            [data-testid="stAppViewContainer"],
            [data-testid="stHeader"],
            [data-testid="stMainBlockContainer"] {
                background-color: #ffffff !important;
                color: #000000 !important;
            }
            [data-testid="stSidebar"] {
                background-color: #f0f2f6 !important;
                color: #000000 !important;
            }
            p, h1, h2, h3, h4, h5, h6,
            label, span, div, li, a,
            [data-testid="stMarkdownContainer"] {
                color: #000000 !important;
            }
        </style>
        """, unsafe_allow_html=True)

    else:  # Dark mode
        st.markdown("""
        <style>
            .stApp,
            [data-testid="stAppViewContainer"],
            [data-testid="stHeader"],
            [data-testid="stMainBlockContainer"] {
                background-color: #0d1117 !important;
                color: #ffffff !important;
            }
            [data-testid="stSidebar"] {
                background-color: #161b22 !important;
                color: #ffffff !important;
            }
            p, h1, h2, h3, h4, h5, h6,
            label, span, li, a,
            [data-testid="stMarkdownContainer"],
            [data-testid="stMetricValue"],
            [data-testid="stMetricLabel"],
            [data-testid="stMetricDelta"],
            .stMarkdown, .stText {
                color: #ffffff !important;
            }
            /* Metric cards */
            [data-testid="metric-container"] {
                background-color: #161b22 !important;
                border: 1px solid #30363d !important;
                border-radius: 8px !important;
                padding: 10px !important;
            }
            /* Tab labels */
            [data-testid="stTabs"] button {
                color: #ffffff !important;
            }
            /* Subheader */
            .stSubheader {
                color: #ffffff !important;
            }
        </style>
        """, unsafe_allow_html=True)

    st.markdown("---")

    # ── Detection Settings ────────────────────────────────────
    st.header("⚙️ Detection Settings")

    min_cycle_length = st.slider(
        "Min Cycle Length", 2, 5, 2, key="min_cycle"
    )
    max_cycle_length = st.slider(
        "Max Cycle Length", 3, 10, 6, key="max_cycle"
    )
    min_amount = st.number_input(
        "Min Amount Threshold ($)", value=500, step=100, key="min_amount"
    )
    suspicion_threshold = st.slider(
        "Suspicion Score Threshold", 0.0, 1.0, 0.5, 0.05,
        key="suspicion_thresh"
    )

    st.markdown("---")
    st.header("🔍 Search Account")
    search_account = st.text_input(
        "Enter Account ID", "", key="search_account"
    )

    st.markdown("---")
    st.markdown("**Dataset Info:**")
    st.markdown(f"- Transactions: {len(transactions):,}")
    st.markdown(f"- Accounts: {len(accounts):,}")
    st.markdown(f"- Alerts: {len(alerts):,}")

# ── Main Dashboard Tabs ────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Overview",
    "🔴 Circular Funds",
    "🔄 Wash Trading",
    "🕸️ Network View",
    "🔍 Account Lookup"
])

with tab1:
    st.header("📊 Dataset Overview")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Transactions", f"{len(transactions):,}",
                  f"{transactions['IS_FRAUD'].sum()} fraud")
    with col2:
        fraud_rate = transactions['IS_FRAUD'].mean()
        st.metric("Fraud Rate", f"{fraud_rate:.3%}",
                  "transactions flagged")
    with col3:
        st.metric("Fraud Accounts", 
                  f"{accounts['IS_FRAUD'].sum():,}",
                  f"of {len(accounts):,} total")
    with col4:
        st.metric("Total Alerts", f"{len(alerts):,}",
                  f"100% confirmed fraud")
    
    # Transaction amount distribution
    st.subheader("Transaction Amount Distribution")
    fig_dist = px.histogram(
        transactions.assign(log_amount=np.log1p(transactions['TX_AMOUNT'])),
        x='log_amount',
        color='IS_FRAUD',
        color_discrete_map={True: '#ff4444', False: '#4488ff'},
        nbins=50,
        title="Log-scaled Transaction Amounts (Red=Fraud, Blue=Normal)",
        template="plotly_dark"
    )
    st.plotly_chart(fig_dist, use_container_width=True)
    
    # Alert breakdown
    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Alert Type Distribution")
        alert_counts = alerts['ALERT_TYPE'].value_counts().reset_index()
        fig_pie = px.pie(alert_counts, values='count', names='ALERT_TYPE',
                         color_discrete_sequence=['#ff4444', '#ff8800'],
                         template="plotly_dark")
        st.plotly_chart(fig_pie, use_container_width=True)
    
    with col_b:
        st.subheader("Alert Amount Statistics")
        st.dataframe(
            alerts.groupby('ALERT_TYPE')['TX_AMOUNT'].describe().round(2),
            use_container_width=True
        )

with tab2:
    st.header("🔴 Circular Funds Detection")

    st.info(f"""
    **Detection Parameters:**
    - Cycle length: {min_cycle_length} to {max_cycle_length} hops
    - Minimum amount threshold: ${min_amount:,}
    - Suspicion score threshold: {suspicion_threshold}
    """)

    if st.button("🚀 Run Detection", type="primary"):
        with st.spinner("Building graph and analyzing circular patterns..."):

            # ── Bangun graph langsung dari data ───────────────
            progress = st.progress(0, text="Building transaction graph...")

            G = nx.DiGraph()
            edge_data = transactions.groupby(
                ['SENDER_ACCOUNT_ID', 'RECEIVER_ACCOUNT_ID']
            ).agg(
                weight      = ('TX_AMOUNT', 'sum'),
                tx_count    = ('TX_ID', 'count'),
                fraud_count = ('IS_FRAUD', 'sum'),
            ).reset_index()

            for _, row in edge_data.iterrows():
                G.add_edge(
                    row['SENDER_ACCOUNT_ID'],
                    row['RECEIVER_ACCOUNT_ID'],
                    weight      = row['weight'],
                    tx_count    = row['tx_count'],
                    fraud_ratio = row['fraud_count'] / row['tx_count']
                )

            progress.progress(40, text="Running SCC analysis...")

            # ── SCC Analysis ──────────────────────────────────
            sccs = list(nx.strongly_connected_components(G))

            # Hanya SCC kecil (2-10 node) untuk cycle enumeration
            small_sccs = [s for s in sccs
                          if min_cycle_length <= len(s) <= 10]
            large_sccs = [s for s in sccs if len(s) > 10]

            suspicious_nodes = set()
            for scc in small_sccs + large_sccs:
                if len(scc) >= min_cycle_length:
                    suspicious_nodes.update(scc)

            progress.progress(60, text="Finding cycles...")

            # ── Cycle Detection ───────────────────────────────
            small_nodes = set()
            for scc in small_sccs:
                small_nodes.update(scc)

            cycles = []
            if small_nodes:
                G_small = G.subgraph(small_nodes)
                for cycle in nx.simple_cycles(G_small):
                    if min_cycle_length <= len(cycle) <= max_cycle_length:
                        cycles.append(cycle)
                    if len(cycles) >= 1000:
                        break

            progress.progress(80, text="Enriching results...")

            # ── Enrich cycles ─────────────────────────────────
            enriched = []
            fraud_accounts = set(
                accounts[accounts['IS_FRAUD']]['ACCOUNT_ID']
            )

            for cycle in cycles:
                total_amount = 0
                for i in range(len(cycle)):
                    u = cycle[i]
                    v = cycle[(i + 1) % len(cycle)]
                    if G.has_edge(u, v):
                        total_amount += G[u][v].get('weight', 0)

                fraud_in_cycle = sum(
                    1 for n in cycle if n in fraud_accounts
                )

                if total_amount >= min_amount:
                    enriched.append({
                        'cycle_str'     : '→'.join(map(str, cycle)) + f'→{cycle[0]}',
                        'cycle_length'  : len(cycle),
                        'total_amount'  : total_amount,
                        'fraud_accounts': fraud_in_cycle,
                        'suspicion_score': round(
                            fraud_in_cycle / len(cycle) * 0.5 +
                            min(total_amount / 1_000_000, 1) * 0.2, 4
                        )
                    })

            progress.progress(100, text="Done!")
            results_df = pd.DataFrame(enriched).sort_values(
                'suspicion_score', ascending=False
            ) if enriched else pd.DataFrame()

        # ── Tampilkan Hasil ───────────────────────────────────
        st.success(f"✅ Analysis complete!")

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total SCCs",          len(sccs))
        col2.metric("Suspicious Accounts", len(suspicious_nodes))
        col3.metric("Cycles Detected",     len(cycles))
        col4.metric("After Filter",        len(results_df))

        if not results_df.empty:
            st.subheader("🔴 Top Suspicious Cycles")
            st.dataframe(
                results_df[['cycle_str', 'cycle_length',
                             'total_amount', 'fraud_accounts',
                             'suspicion_score']].head(20),
                use_container_width=True
            )

            # Chart: cycle length distribution
            fig_cycle = px.histogram(
                results_df,
                x='cycle_length',
                title="Cycle Length Distribution",
                template="plotly_dark",
                color_discrete_sequence=['#ff4444']
            )
            st.plotly_chart(fig_cycle, use_container_width=True)

            # Download hasil
            csv = results_df.to_csv(index=False)
            st.download_button(
                label     = "⬇️ Download Results as CSV",
                data      = csv,
                file_name = "circular_funds_results.csv",
                mime      = "text/csv"
            )
        else:
            st.warning("Tidak ada cycle yang memenuhi threshold yang ditentukan.")

with tab3:
    st.header("🔄 Wash Trading Analysis")
    
    # Reciprocal transactions
    st.subheader("Reciprocal Transaction Patterns")
    
    # Hitung pasangan yang saling bertransaksi
    sent = transactions.groupby(['SENDER_ACCOUNT_ID', 'RECEIVER_ACCOUNT_ID'])['TX_AMOUNT'].sum().reset_index()
    sent.columns = ['account_a', 'account_b', 'amount_a_to_b']
    
    recv = sent.rename(columns={'account_a': 'account_b', 'account_b': 'account_a', 
                                 'amount_a_to_b': 'amount_b_to_a'})
    
    reciprocal = sent.merge(recv, on=['account_a', 'account_b'])
    reciprocal = reciprocal[reciprocal['account_a'] < reciprocal['account_b']]  # Deduplicate
    reciprocal['balance_ratio'] = reciprocal[['amount_a_to_b', 'amount_b_to_a']].min(axis=1) / \
                                   reciprocal[['amount_a_to_b', 'amount_b_to_a']].max(axis=1)
    
    high_balance = reciprocal[reciprocal['balance_ratio'] >= 0.8]
    
    col1, col2 = st.columns(2)
    col1.metric("Reciprocal Pairs", f"{len(reciprocal):,}")
    col2.metric("Highly Balanced (≥80%)", f"{len(high_balance):,}",
                "potential wash trading")
    
    st.subheader("Balance Ratio Distribution")
    fig_ratio = px.histogram(reciprocal, x='balance_ratio', nbins=50,
                              title="Transaction Balance Ratio (1.0 = perfectly balanced = suspicious!)",
                              template="plotly_dark",
                              color_discrete_sequence=['#aa44ff'])
    fig_ratio.add_vline(x=0.8, line_dash="dash", line_color="red",
                         annotation_text="Suspicious Threshold")
    st.plotly_chart(fig_ratio, use_container_width=True)
    
    if not high_balance.empty:
        st.subheader("🚨 Top Suspicious Pairs")
        display_cols = ['account_a', 'account_b', 'amount_a_to_b', 
                        'amount_b_to_a', 'balance_ratio']
        st.dataframe(
            high_balance[display_cols].sort_values('balance_ratio', ascending=False).head(20),
            use_container_width=True
        )

with tab4:
    st.header("🕸️ Interactive Network View")
    
    st.info("📌 Network visualization menggunakan Plotly untuk tampilan yang lebih cepat.")
    
    n_sample = st.slider("Sample nodes to display", 50, 500, 100)
    
    # Buat sample graph
    sample_accounts = accounts.sample(min(n_sample, len(accounts)), random_state=42)
    sample_ids = set(sample_accounts['ACCOUNT_ID'])
    
    sample_txs = transactions[
        (transactions['SENDER_ACCOUNT_ID'].isin(sample_ids)) & 
        (transactions['RECEIVER_ACCOUNT_ID'].isin(sample_ids))
    ]
    
    # Build mini graph
    G_mini = nx.DiGraph()
    for _, row in sample_txs.iterrows():
        G_mini.add_edge(row['SENDER_ACCOUNT_ID'], row['RECEIVER_ACCOUNT_ID'],
                        weight=row['TX_AMOUNT'])
    
    pos = nx.spring_layout(G_mini, k=2, seed=42)
    
    # Plotly visualization
    edge_x, edge_y = [], []
    for u, v in G_mini.edges():
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])
    
    node_x = [pos[n][0] for n in G_mini.nodes()]
    node_y = [pos[n][1] for n in G_mini.nodes()]
    
    fraud_info = dict(zip(accounts['ACCOUNT_ID'], accounts['IS_FRAUD']))
    node_colors = ['#ff4444' if fraud_info.get(n, False) else '#4488ff' 
                   for n in G_mini.nodes()]
    
    fig_net = go.Figure()
    
    fig_net.add_trace(go.Scatter(x=edge_x, y=edge_y, mode='lines',
                                  line=dict(color='#444466', width=0.5),
                                  hoverinfo='none', showlegend=False))
    
    fig_net.add_trace(go.Scatter(x=node_x, y=node_y, mode='markers',
                                  marker=dict(size=8, color=node_colors, opacity=0.8),
                                  text=[f"Account {n}" for n in G_mini.nodes()],
                                  hoverinfo='text',
                                  name='Accounts'))
    
    fig_net.update_layout(
        title=f"Transaction Network ({n_sample} sampled accounts)",
        template="plotly_dark",
        height=500,
        showlegend=False,
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False)
    )
    
    st.plotly_chart(fig_net, use_container_width=True)
    st.caption("🔴 Red = Fraud Account | 🔵 Blue = Clean Account")

with tab5:
    st.header("🔍 Account Lookup")
    
    account_id_input = st.number_input("Enter Account ID to investigate:", 
                                        min_value=0, max_value=9999, value=0)
    
    if st.button("🔍 Investigate Account"):
        account_info = accounts[accounts['ACCOUNT_ID'] == account_id_input]
        
        if account_info.empty:
            st.error(f"Account {account_id_input} not found!")
        else:
            acc = account_info.iloc[0]
            
            # Status badge
            if acc['IS_FRAUD']:
                st.error(f"🚨 Account {account_id_input} is a CONFIRMED FRAUD ACCOUNT")
            else:
                st.success(f"✅ Account {account_id_input} is a clean account")
            
            # Account info
            col1, col2 = st.columns(2)
            with col1:
                st.subheader("Account Information")
                st.write(f"**Customer ID:** {acc['CUSTOMER_ID']}")
                st.write(f"**Account Type:** {acc['ACCOUNT_TYPE']}")
                st.write(f"**Country:** {acc.get('COUNTRY', 'N/A')}")
                st.write(f"**Initial Balance:** ${acc['INIT_BALANCE']:,.2f}")
                st.write(f"**Behavior Pattern:** {acc['TX_BEHAVIOR_ID']}")
            
            with col2:
                st.subheader("Transaction Activity")
                sent = transactions[transactions['SENDER_ACCOUNT_ID'] == account_id_input]
                received = transactions[transactions['RECEIVER_ACCOUNT_ID'] == account_id_input]
                
                st.metric("Transactions Sent", len(sent))
                st.metric("Transactions Received", len(received))
                if len(sent) > 0:
                    st.metric("Total Sent", f"${sent['TX_AMOUNT'].sum():,.2f}")
                if len(received) > 0:
                    st.metric("Total Received", f"${received['TX_AMOUNT'].sum():,.2f}")
            
            # Transaction history
            st.subheader("Recent Transaction History")
            recent = pd.concat([
                sent.assign(direction='SENT').rename(columns={'RECEIVER_ACCOUNT_ID': 'counterparty'}),
                received.assign(direction='RECEIVED').rename(columns={'SENDER_ACCOUNT_ID': 'counterparty'})
            ]).sort_values('TIMESTAMP', ascending=False).head(20)
            
            st.dataframe(
                recent[['direction', 'counterparty', 'TX_AMOUNT', 'TIMESTAMP', 'IS_FRAUD']],
                use_container_width=True
            )
            
            # Alerts terkait
            acc_alerts = alerts[
                (alerts['SENDER_ACCOUNT_ID'] == account_id_input) |
                (alerts['RECEIVER_ACCOUNT_ID'] == account_id_input)
            ]
            if not acc_alerts.empty:
                st.subheader(f"🚨 Alerts ({len(acc_alerts)} found)")
                st.dataframe(acc_alerts, use_container_width=True)

