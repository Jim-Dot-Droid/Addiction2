# Fair Crash Predictor — Last 20 + SOL Betting

Pure mean-reversion predictor using a 100% fair crash assumption (p=0.5 under 2.0x). 
Bets only when the current prediction is **Above**; when you input the *next* actual multiplier, the bet is settled at 0.02 SOL.

## Features
- Fair math only: last-20 window, under-count deviation -> Z-score -> P(Over next)
- Predicts Above/Under (stores the prediction to settle on next entry)
- Shows only the **last 20** recorded results (latest first)
- SOL balance tracking (no accuracy %s)

## Run
```bash
pip install -r requirements.txt
streamlit run app.py
```