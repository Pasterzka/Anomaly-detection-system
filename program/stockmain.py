import matplotlib.pyplot as plt
from influxDB.database_manager import InfluxDBManager
from preprocessing.new_data_preprocesing import newDataPreprocessor


def main():
    # Parameters
    STOCK = "INTC"

    # Data import
    db_manager = InfluxDBManager()
    # db_manager.downloadAndStoreData(STOCK, period="10y")
    data_frame = db_manager.fetchStockData(STOCK)

    preprocessor = newDataPreprocessor()
    data_frame = preprocessor.interpolateData(data_frame)

    # Summary
    print(f"\n[SUMMARY] Close price check for {STOCK}")
    print(f"Window: {data_frame.index.min().date()} -> {data_frame.index.max().date()}")
    print(f"Total records: {len(data_frame)}")
    print(f"Missing values (close): {data_frame['close'].isna().sum()}")
    print(f"Min close: {data_frame['close'].min():.2f} ({data_frame['close'].idxmin().date()})")
    print(f"Max close: {data_frame['close'].max():.2f} ({data_frame['close'].idxmax().date()})")
    print(f"Last close: {data_frame['close'].iloc[-1]:.2f}")

    # Plot
    plt.figure(figsize=(12, 4))
    plt.plot(
        data_frame.index,
        data_frame["close"],
        label=f"Close price of {STOCK}",
        color="royalblue",
        linewidth=1.5,
        alpha=0.8,
    )

    plt.title(f"Close Price - {STOCK}", fontsize=14)
    plt.xlabel("Dates", fontsize=12)
    plt.ylabel("Price", fontsize=12)
    plt.legend(loc="upper left")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()