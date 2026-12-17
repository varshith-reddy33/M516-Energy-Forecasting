# AI-Based Energy Consumption Forecasting for Sustainable Industrial Operations

## Project Overview

This project was developed as part of the M516 – Business Project in Big Data & AI module at GISMA University of Applied Sciences.

The aim is to forecast hourly energy consumption in the steel industry for the next 24 hours using historical consumption data. The forecasts can help identify high-demand periods and support industrial energy planning.

A Streamlit application is included to explore historical energy consumption, compare model performance and generate day-ahead forecasts interactively.

## Dataset

The Steel Industry Energy Consumption dataset was obtained from the UCI Machine Learning Repository. It contains 35,040 observations recorded at 15-minute intervals throughout 2018. The data was aggregated into 8,760 hourly observations for forecasting.

Dataset: https://archive.ics.uci.edu/dataset/851/steel+industry+energy+consumption

## Methodology

- Data preprocessing and exploratory data analysis
- Chronological train, validation and test splitting
- Feature engineering using calendar features, historical lags and rolling statistics
- Model training and hyperparameter tuning
- Model evaluation and 24-hour energy forecasting
- Development of an interactive Streamlit application

Random Forest and Histogram-Based Gradient Boosting were compared against a weekly Seasonal Naive baseline. Ten model configurations were evaluated, and Random Forest was selected based on validation MAE.

## Results

| Model | MAE (kWh) | RMSE (kWh) | R² |
|---|---:|---:|---:|
| Seasonal Naive | 47.60 | 89.04 | 0.4275 |
| Random Forest | 43.50 | 69.35 | 0.6527 |

The selected model reduced test MAE by 8.60% compared to the baseline. It was then retrained on the complete dataset to generate a 24-hour forecast for 1 January 2019.

The final forecast is a demonstration, as actual consumption data for this date is unavailable.

## Repository Structure

```
├── data/           # Original and processed datasets
├── notebooks/      # Data preparation and modelling
├── models/         # Saved model and metadata
├── results/        # Figures and evaluation results
├── app.py          # Streamlit application
├── requirements.txt
├── .gitignore
└── README.md
```

## How to Run

Python version: 3.9.13

Install the required libraries:

```bash
pip install -r requirements.txt
```

Open Jupyter Notebook and run the notebooks in the following order:

1. `01_Data_Preparation_and_EDA.ipynb`
2. `02_Energy_Forecasting_and_Modelling.ipynb`

The processed data, trained model, figures and results are saved automatically.

### Run the Streamlit Application

To launch the application, run the following command from the project directory:

```bash
python -m streamlit run app.py
```

The application provides four pages:

- Project Overview
- Historical Energy Analysis
- Model Performance
- 24-Hour Energy Forecasting

The application uses the saved Random Forest model to generate predictions without retraining.

---
