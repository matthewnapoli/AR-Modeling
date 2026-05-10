import sys
import itertools
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.signal import lfilter
from multiprocessing import cpu_count
from multiprocessing.pool import ThreadPool
from tqdm import tqdm

try:
    from numba import njit, prange
except ImportError:
    njit = None
    prange = range


N_STEPS = 10_000_000
COEF = -0.176255
EPS_STD_BPS = 1.754620
EPS_VAR = EPS_STD_BPS * EPS_STD_BPS
LOOKBACK = 500
INITIAL_PRICE = 1.18
INITIAL_CAPITAL = 1_000_000.0
CASH_MIN = 0.0
CASH_MAX = 2_000_000.0
TRADE_SIZE = 40_000.0
TRANSACTION_COST_BPS = 0.1 / 2
TRANSACTION_COST_RATE = TRANSACTION_COST_BPS / 10_000.0
COMMISSION_BPS = 0.20
COMMISSION_RATE = COMMISSION_BPS / 10_000.0
MIN_COMMISSION_PER_ORDER = 2.00
RETURN_SHOCK_BPS = 30.0
TRADE_COOLDOWN_TICKS = 10

THRESHOLDS = np.arange(0.10, 5.05, 0.025)
EPSILONS = np.arange(0.0, 2.05, 0.025)
MIN_TRADES = 100
N_WORKERS = 2
Z_GLOBAL = None
PRICE_GLOBAL = None


if njit is not None:
    @njit(parallel=True, cache=True)
    def run_grid_numba(
        z,
        price,
        params,
        initial_capital,
        cash_min,
        cash_max,
        trade_size,
        transaction_cost_rate,
        commission_rate,
        min_commission_per_order,
        return_shock_bps,
        trade_cooldown_ticks,
    ):
        n_params = params.shape[0]
        n_periods = price.shape[0] - 1
        results = np.empty((n_params, 8), dtype=np.float64)

        for i in prange(n_params):
            thresh = params[i, 0]
            eps = params[i, 1]
            pos = 0
            shares = 0.0
            cash = initial_capital
            trades = 0
            pnl_sum = 0.0
            pnl_sumsq = 0.0
            cooldown = 0

            for t in range(1, z.shape[0]):
                prev_pos = pos
                z_t = z[t]
                target_pos = pos
                trade_cost = 0.0
                price_return_bps = (price[t] / price[t - 1] - 1.0) * 10_000.0

                if abs(price_return_bps) > return_shock_bps:
                    cooldown = trade_cooldown_ticks

                if z_t > thresh:
                    target_pos = -1
                elif z_t < -thresh:
                    target_pos = 1
                elif abs(z_t) < eps:
                    target_pos = 0

                if cooldown == 0 and target_pos != pos:
                    trade_price = price[t]
                    target_shares = target_pos * trade_size / trade_price
                    share_delta = target_shares - shares
                    traded_notional = abs(share_delta) * trade_price
                    spread_cost = traded_notional * transaction_cost_rate
                    commission = max(
                        traded_notional * commission_rate,
                        min_commission_per_order,
                    )
                    cost = spread_cost + commission
                    next_cash = cash - share_delta * trade_price - cost

                    if next_cash >= cash_min and next_cash <= cash_max:
                        pos = target_pos
                        shares = target_shares
                        cash = next_cash
                        trades += 1
                        trade_cost = cost

                if t < n_periods:
                    pnl_t = shares * (price[t + 1] - price[t]) - trade_cost
                    pnl_sum += pnl_t
                    pnl_sumsq += pnl_t * pnl_t
                else:
                    pnl_sum -= trade_cost

                if cooldown > 0:
                    cooldown -= 1

            ending_equity = cash + shares * price[-1]
            total_pnl = ending_equity - initial_capital
            pnl_mean = pnl_sum / n_periods
            pnl_var = pnl_sumsq / n_periods - pnl_mean * pnl_mean
            pnl_std = np.sqrt(max(pnl_var, 0.0))

            results[i, 0] = thresh
            results[i, 1] = eps
            results[i, 2] = total_pnl
            results[i, 3] = pnl_mean / pnl_std * np.sqrt(252) if pnl_std > 0 else np.nan
            results[i, 4] = trades
            results[i, 5] = cash
            results[i, 6] = ending_equity
            results[i, 7] = total_pnl / initial_capital

        return results
else:
    run_grid_numba = None


def simulate_ar1(n_steps, coef, eps_var):
    eps = np.random.normal(0, np.sqrt(eps_var), n_steps)
    x = lfilter([1.0], [1.0, -coef], eps)
    x[0] = 0.0
    return x


def make_zscore(x, lookback=500):
    x = np.asarray(x, dtype=np.float64)
    z = np.full(x.shape, np.nan, dtype=np.float64)

    csum = np.cumsum(x)
    csum2 = np.cumsum(x * x)

    window_sum = csum[lookback - 1:].copy()
    window_sum[1:] -= csum[:-lookback]

    window_sum2 = csum2[lookback - 1:].copy()
    window_sum2[1:] -= csum2[:-lookback]

    mu = window_sum / lookback
    var = (window_sum2 - window_sum * window_sum / lookback) / (lookback - 1)
    sd = np.sqrt(np.maximum(var, 0.0))

    valid = sd > 0
    z_tail = z[lookback - 1:]
    z_tail[valid] = (x[lookback - 1:][valid] - mu[valid]) / sd[valid]
    return z


def init_globals(z, price):
    global Z_GLOBAL, PRICE_GLOBAL
    Z_GLOBAL = z
    PRICE_GLOBAL = price


def run_one(params):
    thresh, eps = params
    z = Z_GLOBAL
    price = PRICE_GLOBAL

    pos = 0
    shares = 0.0
    cash = INITIAL_CAPITAL
    trades = 0
    pnl = np.zeros(len(price) - 1, dtype=np.float64)
    cooldown = 0

    for t in range(1, len(z)):
        target_pos = pos
        trade_cost = 0.0
        price_return_bps = (price[t] / price[t - 1] - 1.0) * 10_000.0

        if abs(price_return_bps) > RETURN_SHOCK_BPS:
            cooldown = TRADE_COOLDOWN_TICKS

        if z[t] > thresh:
            target_pos = -1
        elif z[t] < -thresh:
            target_pos = 1
        elif abs(z[t]) < eps:
            target_pos = 0

        if cooldown == 0 and target_pos != pos:
            target_shares = target_pos * TRADE_SIZE / price[t]
            share_delta = target_shares - shares
            traded_notional = abs(share_delta) * price[t]
            spread_cost = traded_notional * TRANSACTION_COST_RATE
            commission = max(
                traded_notional * COMMISSION_RATE,
                MIN_COMMISSION_PER_ORDER,
            )
            cost = spread_cost + commission
            next_cash = cash - share_delta * price[t] - cost

            if CASH_MIN <= next_cash <= CASH_MAX:
                pos = target_pos
                shares = target_shares
                cash = next_cash
                trades += 1
                trade_cost = cost

        if t < len(pnl):
            pnl[t] = shares * (price[t + 1] - price[t]) - trade_cost

        if cooldown > 0:
            cooldown -= 1

    ending_equity = cash + shares * price[-1]
    pnl_sum = ending_equity - INITIAL_CAPITAL
    n = len(pnl)
    pnl_sumsq = np.dot(pnl, pnl)

    pnl_mean = pnl_sum / n
    pnl_var = pnl_sumsq / n - pnl_mean * pnl_mean
    pnl_std = np.sqrt(max(pnl_var, 0.0))

    return {
        "thresh": thresh,
        "eps": eps,
        "pnl": pnl_sum,
        "sharpe": pnl_mean / pnl_std * np.sqrt(252) if pnl_std > 0 else np.nan,
        "trades": trades,
        "ending_cash": cash,
        "ending_capital": ending_equity,
        "return": pnl_sum / INITIAL_CAPITAL,
    }


if __name__ == "__main__":
    x = simulate_ar1(N_STEPS, COEF, EPS_VAR)
    # Empirical inputs from 199-second microprice return_bps AR(1):
    # beta=-0.176255, eps_std=1.754620 bps. User rationale: cumsum
    # returns are the realistic way to form prices, but the tradable edge is
    # the short-horizon AR behavior in returns rather than a fixed price anchor.
    price = INITIAL_PRICE * np.cumprod(1.0 + x / 10_000.0)

    z = make_zscore(x, lookback=LOOKBACK)
    init_globals(z, price)

    params = np.array([
        (thresh, eps)
        for thresh, eps in itertools.product(THRESHOLDS, EPSILONS)
        if eps < thresh
    ], dtype=np.float64)

    if run_grid_numba is not None:
        print(f"running {len(params)} parameter pairs with numba...")
        result_values = run_grid_numba(
            z,
            price,
            params,
            INITIAL_CAPITAL,
            CASH_MIN,
            CASH_MAX,
            TRADE_SIZE,
            TRANSACTION_COST_RATE,
            COMMISSION_RATE,
            MIN_COMMISSION_PER_ORDER,
            RETURN_SHOCK_BPS,
            TRADE_COOLDOWN_TICKS,
        )
        res = pd.DataFrame(
            result_values,
            columns=[
                "thresh",
                "eps",
                "pnl",
                "sharpe",
                "trades",
                "ending_cash",
                "ending_capital",
                "return",
            ],
        )
    else:
        print(f"numba unavailable; running {len(params)} parameter pairs with threads...")
        with ThreadPool(N_WORKERS) as pool:
            results = list(tqdm(
                pool.imap_unordered(run_one, params, chunksize=1),
                total=len(params),
                file=sys.stdout,
                dynamic_ncols=True,
            ))
        res = pd.DataFrame(results)

    res = res[res["trades"] >= MIN_TRADES]
    res = res.sort_values("sharpe", ascending=False)

    print("best by Sharpe:")
    print(res.head(10))
    res.to_csv("mr_grid_results.csv", index=False)

    heat = res.pivot(index="eps", columns="thresh", values="sharpe").sort_index()

    plt.figure(figsize=(10, 5))
    plt.imshow(
        heat,
        aspect="auto",
        origin="lower",
        extent=[
            heat.columns.min(),
            heat.columns.max(),
            heat.index.min(),
            heat.index.max(),
        ],
    )
    plt.colorbar(label="Sharpe")
    plt.xlabel("threshold")
    plt.ylabel("exit epsilon")
    plt.title("Mean-Reversion Strategy Sharpe")
    plt.tight_layout()
    plt.savefig("mr_heatmap.png", dpi=200)
    plt.close()

    print("saved: mr_grid_results.csv")
    print("saved: mr_heatmap.png")
