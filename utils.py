# Name: Sofiia Praslova
# Course: CPSC-222-02
# Assignment: Final Project
# Description: This file contains helper functions. This functions are used to load and clean the study datasets, merge the tables, create visualizations, run hypothesis test, and train classification models. 

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from scipy import stats

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Loads both CSV files (study-level and daily-level) and removes empty rows
def load_study_data(study_file, daily_file):
    study_df = pd.read_csv(study_file)
    daily_df = pd.read_csv(daily_file)

    study_df = study_df.dropna(how="all")
    daily_df = daily_df.dropna(how="all")

    study_df.columns = study_df.columns.str.strip()
    daily_df.columns = daily_df.columns.str.strip()

    if "Total Hours" in daily_df.columns:
        daily_df = daily_df.rename(columns={"Total Hours": "TotalHours"})

    return study_df, daily_df

# Cleans the data: fixes date format, removes spaces, converts columns to correct types
def clean_study_data(study_df, daily_df):
    study_df = study_df.copy()
    daily_df = daily_df.copy()

    study_df["Date"] = pd.to_datetime(study_df["Date"])
    daily_df["Date"] = pd.to_datetime(daily_df["Date"])

    study_df["Class"] = study_df["Class"].astype(str).str.strip()
    study_df["DayOfWeek"] = study_df["DayOfWeek"].astype(str).str.strip()
    daily_df["DayOfWeek"] = daily_df["DayOfWeek"].astype(str).str.strip()

    study_df["Hours"] = pd.to_numeric(study_df["Hours"], errors="coerce")
    study_df["IsWeekend"] = pd.to_numeric(study_df["IsWeekend"], errors="coerce").astype(int)
    study_df["HighStudy"] = pd.to_numeric(study_df["HighStudy"], errors="coerce").astype(int)

    daily_df["TotalHours"] = pd.to_numeric(daily_df["TotalHours"], errors="coerce")
    daily_df["NumClasses"] = pd.to_numeric(daily_df["NumClasses"], errors="coerce").astype(int)
    daily_df["IsWeekend"] = pd.to_numeric(daily_df["IsWeekend"], errors="coerce").astype(int)

    study_df = study_df.dropna()
    daily_df = daily_df.dropna()

    return study_df, daily_df

# Merges the study table with the daily summary table using Date column
def merge_tables(study_df, daily_df):
    merged_df = pd.merge(
        study_df,
        daily_df[["Date", "TotalHours", "NumClasses"]],
        on="Date",
        how="left"
    )
    return merged_df

# Returns basic information about the dataset (number of rows, date range, classes)
def basic_dataset_summary(study_df, daily_df):
    summary = {
        "study_rows": len(study_df),
        "daily_rows": len(daily_df),
        "start_date": study_df["Date"].min(),
        "end_date": study_df["Date"].max(),
        "number_of_classes": study_df["Class"].nunique(),
        "classes": sorted(study_df["Class"].unique())
    }
    return summary

# Creates a bar chart showing average study hours for each class
def plot_average_hours_by_class(study_df):
    avg_by_class = study_df.groupby("Class")["Hours"].mean().sort_values(ascending=False)

    plt.figure(figsize=(9, 5))
    avg_by_class.plot(kind="bar")
    plt.title("Average Study Hours by Class")
    plt.xlabel("Class")
    plt.ylabel("Average Hours")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

    return avg_by_class

# Creates a line plot showing total study hours over time
def plot_total_hours_by_day(daily_df):
    plt.figure(figsize=(12, 5))
    plt.plot(daily_df["Date"], daily_df["TotalHours"], marker="o")
    plt.title("Total Study Hours Over Time")
    plt.xlabel("Date")
    plt.ylabel("Total Hours")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

# Creates a bar chart shoring average hours by day of the week
def plot_average_hours_by_day_of_week(study_df):
    order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

    avg_day = study_df.groupby("DayOfWeek")["Hours"].mean()
    avg_day = avg_day.reindex(order)

    plt.figure(figsize=(9, 5))
    avg_day.plot(kind="bar")
    plt.title("Average Study Hours by Day of Week")
    plt.xlabel("Day of Week")
    plt.ylabel("Average Hours")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

    return avg_day

# Shows how many high-study and low-study sessions exist in the dataset
def plot_high_study_distribution(study_df):
    counts = study_df["HighStudy"].value_counts().sort_index()

    plt.figure(figsize=(6, 4))
    counts.plot(kind="bar")
    plt.title("Distribution of HighStudy Labels")
    plt.xlabel("HighStudy Label")
    plt.ylabel("Count")
    plt.xticks([0, 1], ["Low Study", "High Study"], rotation=0)
    plt.tight_layout()
    plt.show()

    return counts

# Creates a scatter plot showing relationship between number of classes and total hours
def plot_daily_workload_relationship(daily_df):
    plt.figure(figsize=(7, 5))
    plt.scatter(daily_df["NumClasses"], daily_df["TotalHours"])
    plt.title("Total Hours vs. Number of Classes Studied")
    plt.xlabel("Number of Classes Studied")
    plt.ylabel("Total Study Hours")
    plt.tight_layout()
    plt.show()

# Performs a t-test to compare weekday and weekend study hours
def weekday_weekend_ttest(study_df):
    weekday_hours = study_df[study_df["IsWeekend"] == 0]["Hours"]
    weekend_hours = study_df[study_df["IsWeekend"] == 1]["Hours"]

    t_stat, p_value = stats.ttest_ind(weekday_hours, weekend_hours, equal_var=False)

    return t_stat, p_value, weekday_hours.mean(), weekend_hours.mean()

# Performs ANOVA test to check if study hours differ across classes
def class_anova_test(study_df):
    groups = [group["Hours"].values for _, group in study_df.groupby("Class")]
    f_stat, p_value = stats.f_oneway(*groups)

    return f_stat, p_value

# Prepares features and labels for machine learning (encoding + scaling)
def prepare_classification_data(merged_df):
    data = merged_df.copy()

    class_encoder = LabelEncoder()
    day_encoder = LabelEncoder()

    data["ClassEncoded"] = class_encoder.fit_transform(data["Class"])
    data["DayEncoded"] = day_encoder.fit_transform(data["DayOfWeek"])

    X = data[["ClassEncoded", "DayEncoded", "IsWeekend", "TotalHours", "NumClasses"]]
    y = data["HighStudy"]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return X_scaled, y, class_encoder, day_encoder, scaler

# Training kNN and decision tree models and evaluates their performance
def train_classifiers(X, y, random_state=42):
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=random_state,
        stratify=y
    )

    knn = KNeighborsClassifier(n_neighbors=5)
    knn.fit(X_train, y_train)

    tree = DecisionTreeClassifier(
        max_depth=4,
        random_state=random_state
    )
    tree.fit(X_train, y_train)

    knn_predictions = knn.predict(X_test)
    tree_predictions = tree.predict(X_test)

    results = {
        "knn_accuracy": accuracy_score(y_test, knn_predictions),
        "tree_accuracy": accuracy_score(y_test, tree_predictions),
        "knn_confusion_matrix": confusion_matrix(y_test, knn_predictions),
        "tree_confusion_matrix": confusion_matrix(y_test, tree_predictions),
        "knn_report": classification_report(y_test, knn_predictions),
        "tree_report": classification_report(y_test, tree_predictions),
        "y_test": y_test,
        "knn_predictions": knn_predictions,
        "tree_predictions": tree_predictions
    }

    return knn, tree, results