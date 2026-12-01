from influxDB.database_manager import InfluxDBManager
from preprocessing.new_data_preprocesing import newDataPreprocessor
from preprocessing.technical_indicators import TechnicalIndicators
from rules.new_point_anomaly_detector import newPointAnomalyDetector
from rules.new_collective_anomaly_detector import newCollectiveAnomalyDetector
from rules.new_contextual_anomaly_detector import newContextualAnomalyDetector
from plot.new_polt_anomalies import new_plot_anomalies, statistic_plot_anomalies


def print_summary(label, df, anomalies):
    count = int(anomalies.sum())
    pct = (count / len(df)) * 100
    print(f"\n[SUMMARY] {label}")
    print(f"Window: {df.index.min().date()} -> {df.index.max().date()}")
    print(f"Detected: {count} / {len(df)} days ({pct:.1f}%)")


def main():
    # Parameters
    STOCK = "INTC"
    INDICATOR_WINDOW = 7
    METHOD = "3sigma"

    WINDOW_SIZE = 7
    MULTIPLIER = 2.0
    PLOT_DAYS = 140

    # Data import and process
    db_manager = InfluxDBManager()
    data_frame = db_manager.fetchStockData(STOCK)

    preprocessor = newDataPreprocessor()
    indicators = TechnicalIndicators(window=INDICATOR_WINDOW)

    data_frame = preprocessor.interpolateData(data_frame)
    data_frame = indicators.apply_all(data_frame)
    data_frame.dropna(inplace=True)

    # Point anomalies
    point_detector = newPointAnomalyDetector(
        method=METHOD,
        multiplier=MULTIPLIER,
        window_size=WINDOW_SIZE,
    )
    point_anomalies, point_xai, point_upper, point_lower = point_detector.detect(data_frame["Return"])

    # Collective anomalies
    collective_detector = newCollectiveAnomalyDetector(
        method=METHOD,
        multiplier=MULTIPLIER,
        window_size=WINDOW_SIZE,
    )
    collective_anomalies, collective_xai, collective_upper, collective_lower = collective_detector.detect(
        data_frame["Return"]
    )

    # Contextual anomalies
    contextual_detector = newContextualAnomalyDetector(
        method=METHOD,
        multiplier=MULTIPLIER,
        window_size=WINDOW_SIZE,
    )
    contextual_anomalies, contextual_xai, contextual_upper, contextual_lower = contextual_detector.detect(
        series=data_frame["Return"],
        context_series=data_frame["SMA50"],
        return_series=data_frame["Return"],
    )

    df_plot = data_frame.tail(PLOT_DAYS)

    point_anom_plot = point_anomalies[-PLOT_DAYS:]
    point_upper_plot = point_upper[-PLOT_DAYS:]
    point_lower_plot = point_lower[-PLOT_DAYS:]

    collective_anom_plot = collective_anomalies[-PLOT_DAYS:]

    contextual_anom_plot = contextual_anomalies[-PLOT_DAYS:]
    contextual_upper_plot = contextual_upper[-PLOT_DAYS:]
    contextual_lower_plot = contextual_lower[-PLOT_DAYS:]

    # Summary & Plots: Point
    print_summary(f"{METHOD.upper()} Point (window={WINDOW_SIZE}, multiplier={MULTIPLIER})", df_plot, point_anom_plot)
    statistic_plot_anomalies(
        df=df_plot,
        anomalies_array=point_anom_plot,
        target_feature="close",
        stock_name=STOCK,
        title=f"{METHOD.upper()} Point Anomalies - Last {len(df_plot)} Days (window={WINDOW_SIZE}, multiplier={MULTIPLIER})",
        lower_bound=point_lower_plot,
        upper_bound=point_upper_plot,
        metric_feature="Return",
    )

    # Summary & Plots: Collective
    print_summary(
        f"{METHOD.upper()} Collective (window={WINDOW_SIZE}, multiplier={MULTIPLIER})",
        df_plot,
        collective_anom_plot,
    )
    new_plot_anomalies(
        df=df_plot,
        anomalies_array=collective_anom_plot,
        target_feature="close",
        stock_name=STOCK,
        title=f"{METHOD.upper()} Collective Anomalies - Last {len(df_plot)} Days (window={WINDOW_SIZE}, multiplier={MULTIPLIER})",
    )

    # Summary & Plots: Contextual
    print_summary(
        f"{METHOD.upper()} Contextual (window={WINDOW_SIZE}, multiplier={MULTIPLIER})",
        df_plot,
        contextual_anom_plot,
    )
    statistic_plot_anomalies(
        df=df_plot,
        anomalies_array=contextual_anom_plot,
        target_feature="close",
        stock_name=STOCK,
        title=f"{METHOD.upper()} Contextual Anomalies - Last {len(df_plot)} Days (window={WINDOW_SIZE}, multiplier={MULTIPLIER})",
        lower_bound=contextual_lower_plot,
        upper_bound=contextual_upper_plot,
        metric_feature="Return",
    )


if __name__ == "__main__":
    main()