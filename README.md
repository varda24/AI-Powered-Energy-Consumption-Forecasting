# ⚡ AI-Powered Energy Consumption Forecasting System

## 📌 Overview

This project predicts future energy consumption using machine learning and time-series analysis. It uses historical electricity usage data to forecast upcoming energy demand, helping in better planning and optimization.

---

## 🎯 Problem Statement

Energy consumption is difficult to predict due to varying usage patterns. Poor forecasting leads to:

* Energy wastage
* Increased operational costs
* Load imbalance

---

## 💡 Solution

This system uses:

* Historical energy data
* Feature engineering (lag + rolling statistics)
* Machine learning (Random Forest)

to forecast energy consumption and simulate real-world decision-making.

---

## 🏭 Industry Relevance

This solution can be applied in:

* Smart Cities
* Electricity Boards
* Manufacturing Plants
* Data Centers
* Renewable Energy Systems

---

## ⚙️ Tech Stack

* Python
* Pandas
* NumPy
* Matplotlib
* Scikit-learn

---

## 📂 Project Structure

AI-Energy-Forecasting/
│
├── data/               # dataset placeholder
├── outputs/            # generated graphs
├── images/             # screenshots for README
├── main.py             # main pipeline
├── requirements.txt
├── README.md
└── .gitignore

---

## 📊 Features

* Data preprocessing & cleaning
* Time-series resampling (minute → hourly)
* Feature engineering:

  * Lag features
  * Rolling mean & standard deviation
* Model training (Random Forest)
* Performance evaluation (RMSE, R²)
* Visualization (Actual vs Predicted)
* Future forecasting (next 24 hours)

---

## 📈 Results

### Model Performance

* RMSE: ~0.31
* R² Score: ~0.93

### Output Graph

![Result](images/result_graph.png)

### Future Forecast

![Future](images/future_forecast.png)

---

## 📂 Dataset

The dataset is not included due to size limitations.

Download from:
👉 https://archive.ics.uci.edu/ml/machine-learning-databases/00235/

### Setup Steps:

1. Download:
   household_power_consumption.txt

2. Rename:
   energy.txt

3. Place in:
   data/energy.txt

---

## 🚀 How to Run

### 1. Clone Repository

git clone https://github.com/varda24/AI-Energy-Consumption-Forecasting-System.git
cd AI-Energy-Consumption-Forecasting-System

### 2. Create Virtual Environment

python -m venv venv
venv\Scripts\activate   (Windows)

### 3. Install Requirements

pip install -r requirements.txt

### 4. Run Project

python main.py

---

## 📸 Outputs Generated

* outputs/result.png → Actual vs Predicted
* outputs/future.png → Next 24-hour forecast

---

## 🧠 Key Learnings

* Time-series data handling
* Feature engineering for forecasting
* Machine learning model building
* Model evaluation techniques
* Real-world energy analytics simulation

---

## 🔮 Future Improvements

* Deep learning models (LSTM)
* Real-time prediction system
* Streamlit dashboard
* API integration

---

## 👤 Author

Varda Kunde

---

## ⭐ If you like this project, give it a star!
