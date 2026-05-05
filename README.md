# AR Modeling

This folder contains a small autoregressive mean-reversion simulation. The main script, `static_thresholds.py`, simulates an AR(1) process, converts it into rolling z-scores, and tests a grid of static entry and exit thresholds.

The strategy uses the z-score signal to hold one of three positions:

- `-1` when the z-score is above the entry threshold
- `1` when the z-score is below the negative entry threshold
- `0` when the absolute z-score falls inside the exit epsilon

## Current Assumptions

The main parameters are defined near the top of `static_thresholds.py`:

- `N_STEPS`: number of simulated observations
- `COEF`: AR(1) coefficient
- `EPS_VAR`: innovation variance
- `LOOKBACK`: rolling z-score window
- `INITIAL_PRICE`: starting synthetic price level
- `INITIAL_CAPITAL`: starting cash balance
- `CASH_MIN`: minimum allowed cash balance
- `CASH_MAX`: maximum allowed cash balance
- `TRADE_SIZE`: target notional size for a full long or short position
- `TRANSACTION_COST_BPS`: transaction cost in basis points
- `THRESHOLDS`: entry threshold grid
- `EPSILONS`: exit epsilon grid

Cash is constrained so trades are only accepted if they keep cash between `CASH_MIN` and `CASH_MAX`. With the current defaults, the strategy starts with `$1,000,000`, cannot spend cash below `$0`, and cannot increase cash above `$2,000,000` from shorting.

## Outputs

Running `static_thresholds.py` creates:

- `mr_grid_results.csv`: sorted grid results with PnL, Sharpe, trade count, ending cash, ending capital, and return
- `mr_heatmap.png`: heatmap of total PnL by threshold and exit epsilon

The script uses `numba` when available to speed up the parameter-grid evaluation. If `numba` is not installed, it falls back to a threaded NumPy implementation.

## Run

From this folder:

```powershell
.\TestEnv\Scripts\python.exe .\static_thresholds.py
```
