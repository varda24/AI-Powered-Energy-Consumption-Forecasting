# ⚡ AI-Powered Energy Consumption Forecasting System

> 🚀 Interactive ML system for real-time energy forecasting with dashboard visualization

![Python](https://img.shields.io/badge/Python-3.10-blue)
![Machine Learning](https://img.shields.io/badge/ML-RandomForest-green)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen)
![License](https://img.shields.io/badge/License-MIT-orange)

---

## 📌 Overview

An **AI-powered system** that forecasts future energy consumption using historical electricity usage data.
This project simulates real-world energy analytics used in industries for **cost optimization and demand planning**.

---

## 🎯 Problem Statement

Energy consumption patterns are unpredictable, leading to:

* ⚠️ Energy wastage
* 💸 Increased operational costs
* ⚡ Load imbalance

---

## 💡 Solution

This system applies:

* 📊 Time-series analysis
* ⚙️ Feature engineering (lag + rolling statistics)
* 🤖 Machine Learning (Random Forest)

to generate accurate energy forecasts and support decision-making.

---

## 🏭 Industry Applications

* 🌆 Smart Cities
* ⚡ Electricity Boards
* 🏭 Manufacturing Plants
* 🖥️ Data Centers
* 🌱 Renewable Energy Systems

---

## ⚙️ Tech Stack

| Category        | Tools Used                   |
| --------------- | ---------------------------- |
| Language        | Python                       |
| Data Processing | Pandas, NumPy                |
| Visualization   | Matplotlib                   |
| ML Model        | Random Forest (Scikit-learn) |

---

## 🧠 System Architecture

```
Raw Data → Cleaning → Feature Engineering → Model Training → Prediction → Visualization
```

---

## 📂 Project Structure

```
AI-Energy-Forecasting/
│
├── data/               # dataset placeholder
├── outputs/            # generated graphs
├── images/             # screenshots for README
├── main.py             # main pipeline
├── requirements.txt
├── README.md
└── .gitignore
```

---

## 🚀 Features

✔ Data preprocessing & cleaning
✔ Time-series resampling (minute → hourly)
✔ Lag & rolling statistical features
✔ Random Forest regression model
✔ Model evaluation (RMSE, R²)
✔ Actual vs Predicted visualization
✔ Future forecasting (next 24 hours)

---

## 📈 Results

### 📊 Model Performance

* **RMSE:** ~0.31
* **R² Score:** ~0.93

### 📉 Actual vs Predicted

![Result](images/result_graph.png)

### 🔮 Future Forecast (Next 24 Hours)

![Future](images/future_forecast.png)

---

## 📂 Dataset

⚠️ Dataset not included due to size limitations

Download from:
👉 https://archive.ics.uci.edu/ml/machine-learning-databases/00235/

### Setup:

1. Download: `household_power_consumption.txt`
2. Rename: `energy.txt`
3. Place in: `data/energy.txt`

---

## 🛠️ Installation & Setup

### 1️⃣ Clone Repository

```
git clone https://github.com/varda24/AI-Energy-Consumption-Forecasting-System.git
cd AI-Energy-Consumption-Forecasting-System
```

### 2️⃣ Create Virtual Environment

```
python -m venv venv
venv\Scripts\activate   # Windows
```

### 3️⃣ Install Dependencies

```
pip install -r requirements.txt
```

### 4️⃣ Run Project

```
python main.py
```

---

## 📸 Outputs

| Output     | Description               |
| ---------- | ------------------------- |
| result.png | Actual vs Predicted graph |
| future.png | Next 24-hour forecast     |

---
## 🌐 Streamlit Dashboard

Interactive dashboard with:
- Data upload
- Model training
- Performance metrics
- Future forecasting
- Downloadable results

Run using:
streamlit run app.py

## 🎥 Demo

![Dashboard](images/streamlit_dashboard.png)

## 🧠 Key Learnings

* Time-series data handling
* Feature engineering techniques
* Machine learning model development
* Model evaluation metrics
* Real-world energy forecasting simulation

---

## 🔮 Future Enhancements

* 🔥 LSTM / Deep Learning models
* 📊 Interactive dashboard (Streamlit)
* 🌐 API integration
* ⚡ Real-time prediction system

---

## 👤 Author

**Varda Kunde**

---

## ⭐ Support

If you found this project useful, consider giving it a ⭐ on GitHub!
