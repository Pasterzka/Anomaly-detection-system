import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch


def main():
    filename = "intel_data.csv"
    stock_name = "INTC"

    # Import
    df = pd.read_csv(filename, index_col="Date", parse_dates=True)
    df.sort_index(inplace=True)

    # Console
    uptrend_days = (df["Trend"] == "Uptrend").sum()
    downtrend_days = (df["Trend"] == "Downtrend").sum()
    print(f"\n[SUMMARY] Market data from {filename}")
    print(f"Window: {df.index.min().date()} -> {df.index.max().date()} ({len(df)} days)")
    print(f"Close range: {df['close'].min():.2f} - {df['close'].max():.2f}")
    print(f"Uptrend: {uptrend_days} days | Downtrend: {downtrend_days} days\n")

    # Plot
    fig, (ax1, ax2) = plt.subplots(nrows=2, ncols=1, figsize=(12, 8), sharex=True)

    # Top panel
    ax1.plot(
        df.index,
        df["close"],
        label=f"Close price ({stock_name})",
        color="royalblue",
        linewidth=1.5,
        alpha=0.9,
    )

    for i in range(len(df) - 1):
        color = "green" if df["Trend"].iloc[i] == "Uptrend" else "crimson"
        ax1.axvspan(df.index[i], df.index[i + 1], color=color, alpha=0.08, linewidth=0)

    handles, _ = ax1.get_legend_handles_labels()
    handles.extend([
        Patch(facecolor="green", alpha=0.15, label="Uptrend (SMA50)"),
        Patch(facecolor="crimson", alpha=0.15, label="Downtrend (SMA50)"),
    ])

    ax1.set_title(f"Market Data & Trend - {stock_name}", fontsize=14)
    ax1.set_ylabel("Close Price", fontsize=12)
    ax1.legend(handles=handles, loc="upper left")
    ax1.grid(True, linestyle="--", alpha=0.5)

    # Bottom panel
    ax2.plot(df.index, df["Return"], label="Return", color="darkorange", linewidth=1.5)
    ax2.axhline(0, color="gray", linestyle="--", alpha=0.7, label="Zero Baseline")

    ax2.set_xlabel("Dates", fontsize=12)
    ax2.set_ylabel("Return", fontsize=12)
    ax2.legend(loc="lower left")
    ax2.grid(True, linestyle="--", alpha=0.5)

    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()