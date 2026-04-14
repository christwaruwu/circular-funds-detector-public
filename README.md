# Circular Funds & Wash Trading Detector

Graph-Based Fraud Detection System for FinTech and Crypto

---

## Problem Statement

Circular fund flows and wash trading are among the hardest fraud
patterns to detect with traditional SQL. This project implements
a graph-based fraud detection system that:

- Detects circular fund flows using Tarjan SCC and DFS algorithms
- Identifies wash trading in NFT marketplaces (11 collections)
- Analyzes layering behavior in money laundering scenarios
- Provides an interactive real-time dashboard

---

## Dataset

| Dataset | Records | Description |
|---------|---------|-------------|
| Banking Transactions | 1,323,234 | Transfer transactions |
| Account Data | 10,000 | Account profiles |
| Fraud Alerts | 1,719 | Ground truth labels |
| Elliptic Bitcoin | 203,769 nodes | Real Bitcoin transactions |
| NFT Trades 11 collections | 534,488 | Marketplace transactions |

---

## Key Results

| Metric | Value |
|--------|-------|
| Circular cycles detected | 21 |
| Suspicious accounts | 9,890 |
| NFT wash trading pairs | 14,914 |
| Recall vs ground truth | 100% |
| NFT detection precision | 79.94% |
| Total suspicious amount | $2,566,928 |

---

## System Architecture

Raw Data → Preprocessing → Graph Construction → Detection → Dashboard

Algorithms implemented:
- Tarjan Strongly Connected Components O(V+E)
- DFS 3-Color Cycle Detection O(V+E)
- NetworkX Simple Cycles with SCC pre-filtering
- Rule-based Wash Trading Detection (5 rules)

---

## Quick Start

Clone repository:
git clone git@github.com:christwaruwu/circular-funds-detector-public.git

Install dependencies:
pip install -r requirements.txt

Run dashboard:
streamlit run app/streamlit_app.py

---

## Project Structure

src/
- cycle_detection.py — DFS + Tarjan + NetworkX
- graph_modeling.py — Graph construction
- circular_funds_detection.py — Circular funds pipeline
- wash_trading_detection.py — Wash trading rules

app/
- streamlit_app.py — Interactive dashboard

output/visualizations/ — Charts and graphs

---

## Screenshots

Analysis Dashboard:
output/visualizations/analysis_dashboard.png

Suspicious Cycles:
output/visualizations/suspicious_cycles.png

---

## Open for Freelance Projects

Building fraud detection systems, graph analytics pipelines,
or FinTech data science solutions.

Contact: christbastian@gmail.com
LinkedIn: https://www.linkedin.com/in/christ-bastian-waruwu-584a36149/
