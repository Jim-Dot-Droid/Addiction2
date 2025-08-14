
import streamlit as st
import pandas as pd
import numpy as np
import os
from math import sqrt
from scipy.stats import norm

# ---- Files ----
HISTORY_FILE = "history.csv"
RESULTS_FILE = "results.csv"
BALANCE_FILE = "sol_balance.txt"

# ---- Config ----
INITIAL_BALANCE = 0.1     # starting SOL
BET_AMOUNT = 0.02         # wagered only when prediction == "Above"
WINDOW = 20               # last N rounds window
FAIR_UNDER_RATE = 0.5     # 100% fair crash game

# ---- Helpers ----
@st.cache_data
def load_csv(file):
    df = pd.read_csv(file)
    if 'multiplier' in df.columns:
        return df['multiplier'].astype(float).tolist()
    return df.iloc[:, 0].astype(float).tolist()

def load_history():
    if os.path.exists(HISTORY_FILE):
        df = pd.read_csv(HISTORY_FILE)
        return df['multiplier'].astype(float).tolist()
    return []

def save_history(data):
    pd.DataFrame({'multiplier': data}).to_csv(HISTORY_FILE, index=False)

def load_results():
    if os.path.exists(RESULTS_FILE):
        return pd.read_csv(RESULTS_FILE)
    return pd.DataFrame(columns=['prediction','actual','correct'])

def save_result(prediction, actual):
    correct = ((prediction == "Above") and actual > 2.0) or ((prediction == "Under") and actual <= 2.0)
    df = load_results()
    df.loc[len(df)] = [prediction, actual, correct]
    df.to_csv(RESULTS_FILE, index=False)
    update_balance(prediction, actual)

def get_balance():
    if os.path.exists(BALANCE_FILE):
        try:
            return float(open(BALANCE_FILE).read().strip())
        except:
            pass
    return INITIAL_BALANCE

def set_balance(x: float):
    with open(BALANCE_FILE, "w") as f:
        f.write(str(float(x)))

def update_balance(prediction, actual):
    # Only bet when prediction == "Above"
    bal = get_balance()
    if prediction == "Above":
        bal += BET_AMOUNT if actual > 2.0 else -BET_AMOUNT
    set_balance(bal)

def reset_all():
    for f in [HISTORY_FILE, RESULTS_FILE, BALANCE_FILE]:
        if os.path.exists(f):
            os.remove(f)

def normalize_input(value: float) -> float:
    return value/100 if value > 10 else value

# ---- Core: Fair-game reversion predictor ----
def fair_game_prediction(data, window=WINDOW, threshold=2.0, fair_under_rate=FAIR_UNDER_RATE):
    """Pure statistical predictor from last `window` values using p=0.5 under-rate."""
    if len(data) < window:
        return None

    recent = np.array(data[-window:])
    under_count = int(np.sum(recent < threshold))
    expected_mean = window * fair_under_rate
    std_dev = sqrt(window * fair_under_rate * (1 - fair_under_rate))
    z = (under_count - expected_mean) / std_dev if std_dev > 0 else 0.0
    # Probability that next is OVER given recent unders deviation under normal approx
    prob_over_next = 1 - norm.cdf(z)  # larger z (too many unders) -> higher over probability

    return {
        "window": window,
        "under_count": under_count,
        "expected_mean": round(expected_mean, 2),
        "std_dev": round(std_dev, 3),
        "z_score": round(z, 3),
        "prob_over_next": round(prob_over_next * 100, 2),
        "prediction": "Above" if prob_over_next > 0.55 else "Under"
    }

# ---- UI ----
def main():
    st.title("🎯 Fair Crash Predictor — Last 20 + SOL Betting")
    st.caption("Pure mean-reversion using a 100% fair crash model (p=0.5 under 2.0x). Bets only when prediction = 'Above' ({} SOL).".format(BET_AMOUNT))

    if "history" not in st.session_state:
        st.session_state.history = load_history()
    if "last_prediction" not in st.session_state:
        st.session_state.last_prediction = None

    left, right = st.columns([2,1])

    with left:
        uploaded = st.file_uploader("Upload multipliers CSV (needs a 'multiplier' column or first column)", type=["csv"])
        if uploaded:
            try:
                st.session_state.history = load_csv(uploaded)
                save_history(st.session_state.history)
                st.success(f"Loaded {len(st.session_state.history)} multipliers.")
            except Exception as e:
                st.error(f"Failed to load: {e}")

    with right:
        if st.button("Reset all data"):
            st.session_state.history = []
            reset_all()
            st.success("Cleared history, results, and balance.")

    # Manual input
    st.subheader("Add new round")
    new_val = st.text_input("Enter new multiplier (e.g., 1.87 or 187)")
    if st.button("Add multiplier"):
        try:
            v = normalize_input(float(new_val))
            # If we have a pending prediction, log the result + update balance
            if st.session_state.last_prediction:
                save_result(st.session_state.last_prediction, v)
                st.session_state.last_prediction = None
            st.session_state.history.append(v)
            save_history(st.session_state.history)
            st.success(f"Added {v}x")
        except:
            st.error("Invalid number.")

    # Stats + current prediction
    if st.session_state.history:
        st.write(f"History length: **{len(st.session_state.history)}**")
        stats = fair_game_prediction(st.session_state.history)
        if stats:
            st.subheader("📊 Fair Game Stats (last 20)")
            st.write(f"Unders: **{stats['under_count']}** (expected {stats['expected_mean']})")
            st.write(f"Std Dev: **{stats['std_dev']}**, Z-Score: **{stats['z_score']}**")
            st.write(f"Prob Over Next: **{stats['prob_over_next']}%**")
            st.session_state.last_prediction = stats["prediction"]  # store for next round result entry
            if stats["prediction"] == "Above":
                st.success("Prediction: **Above 2.0x** — a bet will be recorded for the next entered result.")
            else:
                st.warning("Prediction: **Under 2.0x** — no bet will be recorded for the next result.")
        else:
            st.info(f"Need at least {WINDOW} results to compute stats.")
    else:
        st.info("No history yet. Upload a CSV or add multipliers manually.")

    # Show only the last 20 logged results (latest first), no accuracy metrics
    st.subheader("🧾 Last 20 Recorded Bets/Results")
    results_df = load_results()
    if not results_df.empty:
        # Only keep last 20 and show newest first
        subset = results_df.tail(20).iloc[::-1].reset_index(drop=True)
        st.dataframe(subset)
    else:
        st.write("No results recorded yet. A result is recorded when you add a multiplier *after* a prediction.")

    # Balance
    st.subheader("💰 SOL Balance")
    st.metric("Current Balance", f"{get_balance():.4f} SOL")
    st.caption("Balance changes only when the stored prediction was 'Above' and the next actual result is submitted.")

if __name__ == "__main__":
    main()
