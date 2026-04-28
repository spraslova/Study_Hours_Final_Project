# Study_Hours_Final_Project

## Overview

This project analyzes my personal study habits using a quantified-self dataset that I collected over time. The goal is to understand how my study behavior changes depending on the class, day of the week, and overall daily workload.

In addition to analysis, I built machine learning models to predict whether a study session is a **high-study session** or not.

---

## Files

- **Study_Data.csv**  
  Main dataset (session-level). Each row represents one class studied on a specific date.

- **Daily_Data.csv**  
  Secondary dataset (daily-level). Each row summarizes total study hours and number of classes studied per day.

- **Project_Final.ipynb**  
  Main Jupyter Notebook containing:
  - data preparation
  - exploratory data analysis (EDA)
  - hypothesis testing
  - classification models (kNN and Decision Tree)
  - conclusions and insights

- **utils.py**  
  Contains helper functions used in the notebook for:
  - loading and cleaning data  
  - merging datasets  
  - visualizations  
  - hypothesis testing  
  - training machine learning models  

---

## Dataset Description

### Study_Data.csv

This dataset contains study sessions recorded over time.

Columns:
- `Date` – date of study  
- `Class` – class name  
- `Hours` – number of hours studied  
- `DayOfWeek` – day name  
- `IsWeekend` – 1 if weekend, 0 if weekday  
- `HighStudy` – classification label (1 if Hours ≥ 2, else 0)

---

### Daily_Data.csv

This dataset summarizes daily workload.

Columns:
- `Date` – date  
- `TotalHours` – total study hours for that day  
- `NumClasses` – number of classes studied that day (excluding zero-hour sessions)  
- `DayOfWeek` – day name  
- `IsWeekend` – 1 if weekend, 0 if weekday  

---

## Project Goals

The main goals of this project are:

1. Understand how study time varies across classes  
2. Analyze differences between weekdays and weekends  
3. Explore relationships between number of classes and total workload  
4. Predict whether a study session is a high-study session  

---

## Machine Learning Task

The classification target is:

- `HighStudy = 1` → studied 2 or more hours  
- `HighStudy = 0` → studied less than 2 hours  

Models used:
- k-Nearest Neighbors (kNN)  
- Decision Tree  
