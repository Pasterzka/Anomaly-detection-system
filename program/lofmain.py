from influxDB.database_manager import InfluxDBManager
from preprocessing.new_data_preprocesing import newDataPreprocessor
from preprocessing.technical_indicators import TechnicalIndicators
from rules.LOF_anomaly_detector import (
    LOFPointAnomalyDetector,
    LOFColectiveAbomalyDetector,
    LOFContextualAnomalyDetector,
)
from plot.new_polt_anomalies import lof_plot_anomalies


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

    NEIGHBOURS = 10
    CONTAMINATION = 0.1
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
    point_detector = LOFPointAnomalyDetector(
        neighbours=NEIGHBOURS,
        contamination=CONTAMINATION,
    )
    point_anomalies, point_xai, point_scores = point_detector.detect(data_frame["Return"])

    # Collective anomalies
    collective_detector = LOFColectiveAbomalyDetector(
        window_size=WINDOW_SIZE,
        neighbours=NEIGHBOURS,
        contamination=CONTAMINATION,
    )
    collective_anomalies, collective_xai, collective_scores = collective_detector.detect(data_frame["Return"])

    # Contextual anomalies
    contextual_detector = LOFContextualAnomalyDetector(
        neighbours=NEIGHBOURS,
        contamination=CONTAMINATION,
    )
    contextual_anomalies, contextual_xai, contextual_scores = contextual_detector.detect(
        series=data_frame["close"],
        context_series=data_frame["SMA50"],
        return_series=data_frame["Return"],
    )

    df_plot = data_frame.tail(PLOT_DAYS)

    point_anom_plot = point_anomalies[-PLOT_DAYS:]
    point_score_plot = point_scores[-PLOT_DAYS:]

    collective_anom_plot = collective_anomalies[-PLOT_DAYS:]
    collective_score_plot = collective_scores[-PLOT_DAYS:]

    contextual_anom_plot = contextual_anomalies[-PLOT_DAYS:]
    contextual_score_plot = contextual_scores[-PLOT_DAYS:]

    # Summary & Plots: Point
    print_summary(
        f"LOF Point (neighbours={NEIGHBOURS}, contamination={CONTAMINATION})",
        df_plot,
        point_anom_plot,
    )
    lof_plot_anomalies(
        df=df_plot,
        anomalies_array=point_anom_plot,
        lof_scores=point_score_plot,
        target_feature="close",
        stock_name=STOCK,
        title=f"LOF Point Anomalies - Last {len(df_plot)} Days (neighbours={NEIGHBOURS}, contamination={CONTAMINATION})",
    )

    # Summary & Plots: Collective
    print_summary(
        f"LOF Collective (window={WINDOW_SIZE}, neighbours={NEIGHBOURS}, contamination={CONTAMINATION})",
        df_plot,
        collective_anom_plot,
    )
    lof_plot_anomalies(
        df=df_plot,
        anomalies_array=collective_anom_plot,
        lof_scores=collective_score_plot,
        target_feature="close",
        stock_name=STOCK,
        title=f"LOF Collective Anomalies - Last {len(df_plot)} Days (window={WINDOW_SIZE}, neighbours={NEIGHBOURS}, contamination={CONTAMINATION})",
    )

    # Summary & Plots: Contextual
    print_summary(
        f"LOF Contextual (neighbours={NEIGHBOURS}, contamination={CONTAMINATION})",
        df_plot,
        contextual_anom_plot,
    )
    lof_plot_anomalies(
        df=df_plot,
        anomalies_array=contextual_anom_plot,
        lof_scores=contextual_score_plot,
        target_feature="close",
        stock_name=STOCK,
        title=f"LOF Contextual Anomalies - Last {len(df_plot)} Days (neighbours={NEIGHBOURS}, contamination={CONTAMINATION})",
    )


if __name__ == "__main__":
    main()