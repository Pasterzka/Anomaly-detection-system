from influxDB.database_manager import InfluxDBManager
from preprocessing.new_data_preprocesing import newDataPreprocessor
from preprocessing.technical_indicators import TechnicalIndicators
from rules.DBSCAN_anomaly_detector import (
    DBSCANPointAnomalyDetector,
    DBSCANCollectiveAnomalyDetector,
    DBSCANContextualAnomalyDetector,
)
from plot.new_polt_anomalies import dbscan_plot_anomalies


def print_summary(label, df, anomalies):
    count = int(anomalies.sum())
    pct = (count / len(df)) * 100
    print(f"\n[SUMMARY] {label}")
    print(f"Window: {df.index.min().date()} -> {df.index.max().date()}")
    print(f"Detected: {count} / {len(df)} days ({pct:.1f}%)")


def main():
    # Parameters
    STOCK = "AAPL"
    INDICATOR_WINDOW = 7
    WINDOW_SIZE = 7

    EPS = 0.2
    MIN_SAMPLE = 20
    PLOT_DAYS = 400

    # Data import and process
    db_manager = InfluxDBManager()
    data_frame = db_manager.fetchStockData(STOCK)

    preprocessor = newDataPreprocessor()
    indicators = TechnicalIndicators(window=INDICATOR_WINDOW)

    data_frame = preprocessor.interpolateData(data_frame)
    data_frame = indicators.apply_all(data_frame)
    data_frame.dropna(inplace=True)

    # Point anomalies
    point_detector = DBSCANPointAnomalyDetector(
        eps=EPS,
        min_sample=MIN_SAMPLE,
    )
    point_anomalies, point_xai, point_k_dist = point_detector.detect(data_frame["Return"])

    # Collective anomalies
    collective_detector = DBSCANCollectiveAnomalyDetector(
        window_size=WINDOW_SIZE,
        eps=EPS,
        min_sample=MIN_SAMPLE,
    )
    collective_anomalies, collective_xai, collective_k_dist = collective_detector.detect(data_frame["Return"])

    # Contextual anomalies
    contextual_detector = DBSCANContextualAnomalyDetector(
        eps=EPS,
        min_sample=MIN_SAMPLE,
    )
    contextual_anomalies, contextual_xai, contextual_k_dist = contextual_detector.detect(
        series=data_frame["close"],
        context_series=data_frame["SMA50"],
        return_series=data_frame["Return"],
    )

    df_plot = data_frame.tail(PLOT_DAYS)

    point_anom_plot = point_anomalies[-PLOT_DAYS:]
    point_k_dist_plot = point_k_dist[-PLOT_DAYS:]

    collective_anom_plot = collective_anomalies[-PLOT_DAYS:]
    collective_k_dist_plot = collective_k_dist[-PLOT_DAYS:]

    contextual_anom_plot = contextual_anomalies[-PLOT_DAYS:]
    contextual_k_dist_plot = contextual_k_dist[-PLOT_DAYS:]

    # Summary & Plots: Point
    print_summary(
        f"DBSCAN Point (eps={EPS}, min_sample={MIN_SAMPLE})",
        df_plot,
        point_anom_plot,
    )
    dbscan_plot_anomalies(
        df=df_plot,
        anomalies_array=point_anom_plot,
        k_distances=point_k_dist_plot,
        eps=EPS,
        target_feature="close",
        stock_name=STOCK,
        title=f"DBSCAN Point Anomalies - Last {len(df_plot)} Days (eps={EPS}, min_sample={MIN_SAMPLE})",
    )

    # Summary & Plots: Collective
    print_summary(
        f"DBSCAN Collective (window={WINDOW_SIZE}, eps={EPS}, min_sample={MIN_SAMPLE})",
        df_plot,
        collective_anom_plot,
    )
    dbscan_plot_anomalies(
        df=df_plot,
        anomalies_array=collective_anom_plot,
        k_distances=collective_k_dist_plot,
        eps=EPS,
        target_feature="close",
        stock_name=STOCK,
        title=f"DBSCAN Collective Anomalies - Last {len(df_plot)} Days (window={WINDOW_SIZE}, eps={EPS}, min_sample={MIN_SAMPLE})",
    )

    # Summary & Plots: Contextual
    print_summary(
        f"DBSCAN Contextual (eps={EPS}, min_sample={MIN_SAMPLE})",
        df_plot,
        contextual_anom_plot,
    )
    dbscan_plot_anomalies(
        df=df_plot,
        anomalies_array=contextual_anom_plot,
        k_distances=contextual_k_dist_plot,
        eps=EPS,
        target_feature="close",
        stock_name=STOCK,
        title=f"DBSCAN Contextual Anomalies - Last {len(df_plot)} Days (eps={EPS}, min_sample={MIN_SAMPLE})",
    )


if __name__ == "__main__":
    main()