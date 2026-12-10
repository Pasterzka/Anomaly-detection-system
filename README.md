# Stock Market Anomaly Detection System

A time-series data analysis and anomaly detection system designed for financial instruments. The project evaluates and compares the effectiveness of four algorithms across two major anomaly detection paradigms: **statistical methods** (Z-score, IQR) and **distance-based methods** (LOF, DBSCAN).

The system includes an evaluation module benchmarked against domain expert annotations as well as a trading strategy simulator (buy/sell execution).

---

## How It Works

1. **Data Acquisition & Storage:** Using the `yfinance` library, the system fetches historical stock market quotes (including Apple and Intel) and stores them locally in an **InfluxDB** time-series database.
2. **Preprocessing:** Raw stock prices are cleaned and transformed into **daily returns**, then segmented using a **sliding window** mechanism.
3. **Anomaly Detection:** The system identifies **point**, **collective (group)**, and **contextual** anomalies using four distinct algorithms:
   - **Z-score** – a parametric method based on standard deviations from the rolling mean.
   - **IQR (Interquartile Range)** – a non-parametric method utilizing quartiles and the $1.5 \times \mathrm{IQR}$ rule.
   - **LOF (Local Outlier Factor)** – a proximity-based method evaluating local neighborhood density.
   - **DBSCAN** – a density-based clustering algorithm isolating observations that do not belong to any dense cluster.
4. **Hyperparameter Tuning & Evaluation:** Algorithm parameters were tuned on **Apple** stock data, while the primary evaluation was conducted on **Intel** stock quotes (June–October 2026). Detection outputs are compared against ground-truth labels provided by a domain expert (data analyst) using a **confusion matrix** and standard classification metrics (such as *Accuracy* and *F1-score*).
5. **Trading Simulation & Visualization:** Buy and sell simulations are executed based on detected point and contextual anomalies, and the results are visualized using `matplotlib`.

---

## Project Structure

The project follows a modular architecture where each component handles a specific stage of the data pipeline:

- `program/newmain.py` – main file where all program analisis is made, function create file with all flagged anomaliess and amother file with data for analitic for flag anomalies
- `program/influxDB/db_manager.py` – `InfluxDBManager` class handling database connections, time-series writes, and queries.
- `program/preprocessing/preprocessor.py` – `DataPreprocessor` class responsible for calculating daily returns and interpolation and another technical indictors.
- `program/rules/` – implementations of the **Z-score**, **IQR**, **LOF**, and **DBSCAN** anomaly detectors.
- `program/confiusionmatrix.py` – module give information about confiusion matrix base on anomalyy detected by all algoritms and expert.
- `program/expertanomalymain.py` - a file that generates a chart for an analyst, used to identify anomalies
- `program/stockmain.py` - displaying a valuable instrument at the right time.
- `program/dbscanmain.py` `program/lofmain.py`, `program/statisticmain.py` - files used for customizing anomaly detection methods.
- `program/simluation/simulation.py` - a class used for conducting simulations on specified anomalies.
- `program/simulationmain.py` - a function used to perform buy/sell simulations  from `program/simluation/simulation.py`  based on anomalies detected via DBSCAN LOF IQR Z-SCORE.
- `.env` – (untracked in repository) configuration file storing InfluxDB credentials.
- `requirements.txt` – list of required Python packages (`pandas`, `numpy`, `scikit-learn`, `yfinance`, `influxdb-client`, `matplotlib`, etc.).

---

## Technical Requirements

- **Database:** A running local instance of **InfluxDB 2.x**.

---

## Installation & Setup

1. Clone the repository and navigate to the project directory:
   ```bash
   git clone https://github.com/Pasterzka/Anomaly-detection-system.git
   cd Anomaly-detection-system
   ```

2. Create and activate a virtual environment, then install the dependencies:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

3. Start the **InfluxDB** service (example for macOS via Homebrew) and generate an API token in the web UI (`http://localhost:8086`):
   ```bash
   brew services start influxdb@2
   ```

4. Create a `.env` file in the root directory and configure your InfluxDB instance credentials (get your token on `http://localhost:8086`):
   ```env
   INFLUXDB_TOKEN=your_generated_token
   ```

5. An example of using the program to replicate a study.
   
   The study was conducted using data collected for the period from January 15, 2026, to October 30, 2026. For this reason, functions were added to the `influxDb` class to retrieve data based on a specific date, and these were then incorporated into the `newFetchStockDataByDate` and `downloadAndStoreDataByDate` programs. First, to view the results of detected anomalies, you need to use:
   ```bash
   python3 program/newmain.py
   ```
   Once detection has been performed, two files are automatically created: `intel_labeling_dataset.csv`, which stores data on detected anomalies, and `intel_data.csv`, which contains data required by an analyst for anomaly detection.

   Next, a plot is generated using `print_data.py`. 
   ```bash
   python3 print_data.py
   ```
   Based on this plot, an analyst identifies the locations of anomalies and saves them to the file `intel_expert_labeling_dataset.csv`.

   Once an anomaly has been detected by an analyst, we can use:
   ```bash
   python3 confiusionmatrix.py
   ```
   This program will generate a confusion matrix for anomalies, using the `intel_labeling_dataset.csv` file in relation to the `intel_expert_labeling_dataset.csv` file. All results will be saved to the `evaluation_metrics.csv` file.

   Additionally, to conduct buy/sell simulations based on anomalies detected in the `intel_labeling_dataset.csv` file, the following was used:
   ```bash
   python3 program/simulationmain.py
   ```

   Adapting algorithms involves using programs:
   ```bash
   python3 program/dbscanmain.py

   python3 program/lofmain.py

   python3 program/statistican.py
   ```