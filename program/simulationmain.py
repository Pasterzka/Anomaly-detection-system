import pandas as pd
import matplotlib.pyplot as plt
from simulation.simulation import TradingSimulation1, TradingSimulation2


def plot_simulation_results(df, simulation_results, stock_name, method_name, anomalies_flag=None, ref_fraction="50%"):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 9), sharex=True)

    # Extract trade logs for the reference allocation fraction
    trades = simulation_results[ref_fraction]['trades']
    buy_dates = [t[0] for t in trades if t[1] == 'BUY']
    buy_prices = [t[2] for t in trades if t[1] == 'BUY']
    sell_dates = [t[0] for t in trades if t[1] == 'SELL']
    sell_prices = [t[2] for t in trades if t[1] == 'SELL']

    # Top subplot
    for fraction_key, res in simulation_results.items():
        ax1.plot(df.index, res['history'], label=f"Portfolio ({fraction_key} allocation)", linewidth=1.5)

    for d in buy_dates:
        ax1.axvline(d, color='green', linestyle=':', alpha=0.35)
    for d in sell_dates:
        ax1.axvline(d, color='red', linestyle=':', alpha=0.35)

    ax1.set_title(f"Anomaly-Based Trading Simulation ({method_name}) for {stock_name}", fontsize=14, fontweight='bold')
    ax1.set_ylabel("Portfolio Value ($)", fontsize=11)
    ax1.legend(loc="upper left")
    ax1.grid(True, linestyle="--", alpha=0.6)

    # Bottom subplot
    ax2.plot(df.index, df['close'], color='black', label=f"Stock Price ({stock_name})", linewidth=1.2, zorder=2)

    if anomalies_flag is not None:
        ax2.scatter(
            df.index[anomalies_flag],
            df['close'][anomalies_flag],
            color='orange',
            s=45,
            alpha=0.7,
            zorder=3,
            label=f"Detected Anomaly ({int(anomalies_flag.sum())})"
        )

    ax2.scatter(buy_dates, buy_prices, marker='^', color='green', s=120, zorder=5, label=f"BUY ({len(buy_dates)})")
    ax2.scatter(sell_dates, sell_prices, marker='v', color='red', s=120, zorder=5, label=f"SELL ({len(sell_dates)})")

    ax2.set_ylabel("Stock Price ($)", fontsize=11)
    ax2.set_xlabel("Date", fontsize=11)
    ax2.legend(loc="upper left")
    ax2.grid(True, linestyle="--", alpha=0.6)

    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()


def main():
    print("[INFO] Starting trading simulation from CSV files...")

    STOCK = "INTC"
    DATA_FILENAME = "intel_data.csv"
    ANOMALIES_FILENAME = "intel_labeling_dataset.csv"

    # "ZScore_Point", "ZScore_Collective", "ZScore_Contextual"
    # "IQR_Point",    "IQR_Collective",    "IQR_Contextual"
    # "LOF_Point",    "LOF_Collective",    "LOF_Contextual"
    # "DBSCAN_Point", "DBSCAN_Collective", "DBSCAN_Contextual"
    ANOMALY_COLUMN = "LOF_Contextual"

    REF_FRACTION = "50%"
    INIT_CASH = 10000
    INIT_SHARES = 100

    # clear csv file
    df_data = pd.read_csv(DATA_FILENAME, sep=None, engine="python", index_col="Date", parse_dates=True)
    df_anomalies = pd.read_csv(ANOMALIES_FILENAME, sep=None, engine="python", index_col="Date", parse_dates=True)

    df_data.sort_index(inplace=True)
    df_anomalies.sort_index(inplace=True)

    common_dates = df_data.index.intersection(df_anomalies.index)
    df_sim = df_data.loc[common_dates].copy()
    df_anomalies = df_anomalies.loc[common_dates]

    if ANOMALY_COLUMN not in df_anomalies.columns:
        available = [c for c in df_anomalies.columns if not c.startswith("XAI_")]
        raise ValueError(f"Brak kolumny '{ANOMALY_COLUMN}'. Dostępne: {available}")

    anomalies_sim = (pd.to_numeric(df_anomalies[ANOMALY_COLUMN], errors="coerce").fillna(0).astype(int) == 1).values
    xai_col = f"XAI_{ANOMALY_COLUMN}"

    simulator = TradingSimulation1(init_cash=INIT_CASH, init_shares=INIT_SHARES)
    simulation_results = simulator.run(df_sim, anomalies_sim)

    # Podsumowanie w konsoli
    print("\n" + "=" * 65)
    print(f"[SUMMARY] Simulation Results | {STOCK} | Method: {ANOMALY_COLUMN}")
    print(f"Window: {df_sim.index.min().date()} -> {df_sim.index.max().date()} ({len(df_sim)} days)")
    print(f"Detected Anomalies: {int(anomalies_sim.sum())}")
    print("=" * 65)

    initial_total_val = float(INIT_CASH) + (float(INIT_SHARES) * df_sim['close'].iloc[0])
    bh_final_val = float(INIT_CASH) + (float(INIT_SHARES) * df_sim['close'].iloc[-1])
    bh_roi = ((bh_final_val - initial_total_val) / initial_total_val) * 100

    print(f"Initial Portfolio Value: ${initial_total_val:.2f}")
    print(f"Buy & Hold Final Value:  ${bh_final_val:.2f} (ROI: {bh_roi:.2f}%)")

    for fraction, res in simulation_results.items():
        print(f"\n--- Allocation Strategy: {fraction} ---")
        print(f"Final Portfolio Value: ${res['final_portfolio_value']:.2f}")
        print(f"Return on Investment (ROI): {res['roi_pct']:.2f}%")
        print(f"Total Trades Executed: {len(res['trades'])}")

        # if len(res['trades']) > 0:
        #     print("  Trades log:")
        #     for date, t_type, price, amount in res['trades']:
        #         reason = f" | {df_anomalies.loc[date, xai_col]}" if xai_col in df_anomalies.columns else ""
        #         print(f"   -> [{date.date()}] {t_type:<4} | Price: ${price:.2f} | Shares: {amount:.2f}{reason}")

    # plot
    plot_simulation_results(
        df=df_sim,
        simulation_results=simulation_results,
        stock_name=STOCK,
        method_name=ANOMALY_COLUMN,
        anomalies_flag=anomalies_sim,
        ref_fraction=REF_FRACTION,
    )


if __name__ == "__main__":
    main()