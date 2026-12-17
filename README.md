# Vehicle Health Monitoring and Predictive Fault Detection

A Python-based machine learning project that analyses engine sensor
parameters, explores patterns in engine data, predicts the dataset's
engine-condition label, and estimates coolant temperature through an
interactive Streamlit dashboard.

> **Project scope:** This is an academic, software-only demonstration
> using an existing dataset. It is not connected to a physical vehicle,
> does not collect live sensor readings, and is not a real-world vehicle
> diagnostic system.

## Features

The application contains six sections:

1.  **Dashboard** -- Displays dataset statistics, a dataset preview,
    engine-condition distribution, and a sensor correlation heatmap.
2.  **Dataset Analysis** -- Shows descriptive statistics, missing-value
    counts, duplicate records, class distribution, and feature
    correlations.
3.  **Classification Models** -- Trains and evaluates K-Nearest
    Neighbors (KNN), Decision Tree, and Logistic Regression. Displays
    accuracy, a classification report, and a confusion matrix.
4.  **Linear Regression** -- Predicts coolant temperature from five
    other engine parameters. Displays Mean Squared Error (MSE),
    R-squared (R²), and an actual-versus-predicted plot. Also accepts
    user-entered sensor values.
5.  **K-Means Clustering** -- Groups records using the six sensor
    features. Allows selection of 2--6 clusters, and displays cluster
    distribution, Silhouette Score, and clustered records.
6.  **Vehicle Prediction** -- Accepts six sensor readings, lets the user
    select KNN, Decision Tree, or Logistic Regression, and returns a
    predicted `Engine Condition` label.

## Dataset

This project uses the [Engine Predictive Maintenance Dataset on Hugging
Face](https://huggingface.co/datasets/AshishTatapuzha/engine-predictive-maintenance-dataset).

The dataset used in this project contains **19,535 records** and seven
columns:

  Column               Description
  -------------------- -----------------------------
  `Engine rpm`         Engine rotational speed
  `Lub oil pressure`   Lubricating oil pressure
  `Fuel pressure`      Fuel pressure
  `Coolant pressure`   Coolant pressure
  `lub oil temp`       Lubricating oil temperature
  `Coolant temp`       Coolant temperature
  `Engine Condition`   Target class label

The six sensor parameters are used as input features for classification
and clustering. `Engine Condition` is the classification target. For
regression, `Coolant temp` is the target and the other five sensor
parameters are the inputs.

**Note:** The application displays target labels as `0` and `1`, as
stored in the dataset. Verify their real-world interpretation from the
dataset documentation before describing either label as "normal" or
"faulty".

## Machine Learning Algorithms

  -----------------------------------------------------------------------
  Algorithm               Learning type           Purpose
  ----------------------- ----------------------- -----------------------
  K-Nearest Neighbors     Supervised              Predicts a class using
  (KNN)                   classification          the five nearest
                                                  training records

  Decision Tree           Supervised              Predicts a class using
                          classification          learned decision rules

  Logistic Regression     Supervised              Estimates class
                          classification          probability and
                                                  predicts a class

  Linear Regression       Supervised regression   Estimates coolant
                                                  temperature

  K-Means                 Unsupervised clustering Groups records with
                                                  similar sensor readings
  -----------------------------------------------------------------------

### Evaluation Metrics

-   **Classification:** Accuracy, precision, recall, F1-score, and
    confusion matrix.
-   **Regression:** Mean Squared Error (MSE) and R-squared (R²).
-   **Clustering:** Silhouette Score.

Observed classification accuracies during project testing:

  Classifier              Observed accuracy
  --------------------- -------------------
  KNN                                62.61%
  Decision Tree                      63.76%
  Logistic Regression                66.11%

These results may vary if the dataset, preprocessing, or train-test
split changes. They are experimental results on this dataset and do not
establish real-world diagnostic performance.

## Technology Stack

-   Python
-   Streamlit
-   Pandas
-   NumPy
-   Matplotlib
-   Seaborn
-   Scikit-learn

## Repository Structure

``` text
Vehicle-Health-Monitoring/
├── app.py
├── dataset/
│   └── engine_data.csv
└── .gitignore
```

The application loads the CSV file from `dataset/engine_data.csv`,
relative to the project root.

## Installation and Setup

### 1. Clone the repository

``` bash
git clone https://github.com/thilak-cloud37/Vehicle-Health-Monitoring.git
cd Vehicle-Health-Monitoring
```

### 2. Create and activate a virtual environment (recommended)

**Windows:**

``` bash
python -m venv .venv
.venv\Scripts\activate
```

**macOS / Linux:**

``` bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

``` bash
python -m pip install streamlit pandas numpy matplotlib seaborn scikit-learn
```

### 4. Check the dataset

Ensure the CSV file exists at:

``` text
dataset/engine_data.csv
```

If it is not present in your local copy, obtain the dataset from the
Hugging Face source linked above and place the required CSV at that
location. The filename and column names must match those used by
`app.py`.

### 5. Run the application

``` bash
streamlit run app.py
```

Open the local URL shown in the terminal. It is usually:

``` text
http://localhost:8501
```

To stop the application, press `Ctrl + C` in the terminal.

## How to Use

1.  Open the application in your browser.
2.  Select a section from the sidebar.
3.  Review the dataset and statistical analysis.
4.  Select a classification algorithm and inspect its evaluation
    metrics.
5.  Explore coolant-temperature estimation in the Linear Regression
    section.
6.  Change the number of clusters in the K-Means section.
7.  Enter sensor readings and choose a classifier in Vehicle Prediction
    to obtain a predicted dataset label.

## Limitations

-   The application uses a static dataset, not live vehicle sensor data.
-   It does not connect to an ECU, OBD device, or vehicle hardware.
-   The meaning of target labels `0` and `1` must be verified from the
    dataset documentation.
-   K-Means cluster numbers are group identifiers and do not
    automatically represent fault labels.
-   Further validation on representative real-world vehicle data is
    necessary before practical diagnostic use.

## Future Improvements

-   Validate the models using additional real-world engine datasets.
-   Add cross-validation and more detailed model evaluation.
-   Investigate class-wise errors and improve model performance.
-   Save trained models for reuse.
-   Explore real-time sensor integration only if suitable hardware and
    validated data become available.

## Contributors

-   **Thilak J**
-   **V Nithin**

## License

No license is currently specified for this repository. Add an
appropriate open-source license if you intend others to reuse, modify,
or distribute the project.
