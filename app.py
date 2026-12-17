import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.cluster import KMeans
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    mean_squared_error,
    r2_score,
    silhouette_score
)

st.set_page_config(
    page_title="Vehicle Health Monitoring",
    page_icon="🚗",
    layout="wide"
)

st.title("Vehicle Health Monitoring and Predictive Fault Detection")
st.write("Machine Learning Based Engine Condition Analysis")

df = pd.read_csv("dataset/engine_data.csv")

features = [
    "Engine rpm",
    "Lub oil pressure",
    "Fuel pressure",
    "Coolant pressure",
    "lub oil temp",
    "Coolant temp"
]

target = "Engine Condition"

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select a section",
    [
        "Dashboard",
        "Dataset Analysis",
        "Classification Models",
        "Linear Regression",
        "K-Means Clustering",
        "Vehicle Prediction"
    ]
)

if page == "Dashboard":

    st.header("Project Dashboard")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Records", len(df))
    col2.metric("Total Features", len(features))
    col3.metric("Target Classes", df[target].nunique())

    st.subheader("Dataset Preview")
    st.dataframe(df.head(10), use_container_width=True)

    st.subheader("Engine Condition Distribution")

    fig, ax = plt.subplots()
    sns.countplot(data=df, x=target, ax=ax)
    ax.set_title("Engine Condition Distribution")
    st.pyplot(fig)

    st.subheader("Sensor Correlation")

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="coolwarm", ax=ax)
    st.pyplot(fig)


elif page == "Dataset Analysis":

    st.header("Dataset Analysis")

    st.subheader("Statistical Summary")
    st.dataframe(df.describe(), use_container_width=True)

    st.subheader("Missing Values")
    st.dataframe(df.isnull().sum().rename("Missing Values"))

    st.subheader("Duplicate Records")
    st.write(df.duplicated().sum())

    st.subheader("Engine Condition Distribution")
    st.write(df[target].value_counts())

    st.subheader("Feature Correlation")

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="coolwarm", ax=ax)
    st.pyplot(fig)


elif page == "Classification Models":

    st.header("Engine Condition Classification")

    model_name = st.selectbox(
        "Select Classification Algorithm",
        ["KNN", "Decision Tree", "Logistic Regression"]
    )

    X = df[features]
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    if model_name == "KNN":
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

        model = KNeighborsClassifier(n_neighbors=5)

    elif model_name == "Decision Tree":
        model = DecisionTreeClassifier(
            random_state=42,
            max_depth=10
        )

    else:
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

        model = LogisticRegression(max_iter=1000)

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    st.metric("Model Accuracy", f"{accuracy * 100:.2f}%")

    st.subheader("Classification Report")

    report = classification_report(
        y_test,
        predictions,
        output_dict=True,
        zero_division=0
    )

    st.dataframe(pd.DataFrame(report).transpose())

    st.subheader("Confusion Matrix")

    cm = confusion_matrix(y_test, predictions)

    fig, ax = plt.subplots()
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    st.pyplot(fig)


elif page == "Linear Regression":

    st.header("Coolant Temperature Prediction")

    regression_features = [
        "Engine rpm",
        "Lub oil pressure",
        "Fuel pressure",
        "Coolant pressure",
        "lub oil temp"
    ]

    X = df[regression_features]
    y = df["Coolant temp"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    model = LinearRegression()
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    mse = mean_squared_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)

    col1, col2 = st.columns(2)

    col1.metric("Mean Squared Error", f"{mse:.2f}")
    col2.metric("R2 Score", f"{r2:.4f}")

    st.subheader("Actual vs Predicted Temperature")

    fig, ax = plt.subplots()
    ax.scatter(y_test, predictions, alpha=0.5)
    ax.set_xlabel("Actual Coolant Temperature")
    ax.set_ylabel("Predicted Coolant Temperature")
    ax.set_title("Actual vs Predicted")
    st.pyplot(fig)

    st.subheader("Enter Sensor Values")

    values = []

    for feature in regression_features:
        value = st.number_input(
            feature,
            value=float(df[feature].median())
        )
        values.append(value)

    if st.button("Predict Coolant Temperature"):
        result = model.predict([values])[0]
        st.success(f"Predicted Coolant Temperature: {result:.2f}")


elif page == "K-Means Clustering":

    st.header("Engine Sensor Data Clustering")

    n_clusters = st.slider(
        "Select Number of Clusters",
        min_value=2,
        max_value=6,
        value=3
    )

    X = df[features]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = KMeans(
        n_clusters=n_clusters,
        random_state=42,
        n_init=10
    )

    clusters = model.fit_predict(X_scaled)

    st.subheader("Cluster Distribution")

    cluster_counts = pd.Series(clusters).value_counts().sort_index()
    st.bar_chart(cluster_counts)

    if len(set(clusters)) > 1:
        score = silhouette_score(X_scaled, clusters)
        st.metric("Silhouette Score", f"{score:.4f}")

    result_df = df.copy()
    result_df["Cluster"] = clusters

    st.subheader("Clustered Dataset")
    st.dataframe(result_df.head(20), use_container_width=True)

    st.info(
        "Cluster numbers represent groups of similar sensor readings. "
        "They do not automatically mean normal or faulty engine conditions."
    )


elif page == "Vehicle Prediction":

    st.header("Vehicle Engine Condition Prediction")

    st.write("Enter the sensor readings to predict the engine condition.")

    values = []

    for feature in features:
        value = st.number_input(
            feature,
            value=float(df[feature].median())
        )
        values.append(value)

    model_name = st.selectbox(
        "Choose Prediction Model",
        ["KNN", "Decision Tree", "Logistic Regression"]
    )

    X = df[features]
    y = df[target]

    if model_name == "KNN":
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        model = KNeighborsClassifier(n_neighbors=5)
        model.fit(X_scaled, y)
        input_data = scaler.transform([values])

    elif model_name == "Decision Tree":
        model = DecisionTreeClassifier(
            random_state=42,
            max_depth=10
        )
        model.fit(X, y)
        input_data = [values]

    else:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        model = LogisticRegression(max_iter=1000)
        model.fit(X_scaled, y)
        input_data = scaler.transform([values])

    if st.button("Predict Engine Condition"):

        prediction = model.predict(input_data)[0]

        st.success(f"Predicted Engine Condition: {prediction}")

        st.info(
            "The dataset's 0 and 1 labels are shown as recorded. "
            "Their real-world meaning must be verified from the dataset documentation."
        )
