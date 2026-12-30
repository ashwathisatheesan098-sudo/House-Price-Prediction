# 🏠 House Price Prediction Using Machine Learning

## Project Overview

House Price Prediction is a Machine Learning project that estimates the selling price of residential properties based on different property characteristics.

The project uses Python and regression algorithms to analyze historical housing data and predict house prices.

A Streamlit web application allows users to enter property details and receive estimated house prices.

## Objectives

- Analyze housing data using Exploratory Data Analysis.
- Perform data cleaning and preprocessing.
- Implement multiple regression algorithms.
- Compare model performance using evaluation metrics.
- Develop an interactive house price prediction application.

## Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit
- Joblib

## Machine Learning Algorithms

1. Linear Regression
2. Decision Tree Regressor
3. Random Forest Regressor

The best-performing model is selected based on validation RMSE.

## Dataset

Dataset: [House Prices - Advanced Regression Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data)

Source: Kaggle

The dataset contains housing information from Ames, Iowa, USA.

Download the dataset from Kaggle and place `train.csv` inside the `dataset/` folder before running the project.

## Project Workflow

1. Dataset Collection
2. Exploratory Data Analysis
3. Data Preprocessing
4. Feature Selection
5. Model Training
6. Model Evaluation
7. House Price Prediction

## Model Evaluation

The models are evaluated using:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R² Score

Actual evaluation results are available in `models/model_comparison.csv`.

## How to Run the Project

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to the project folder

```bash
cd House-Price-Prediction
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the environment

Windows:

```powershell
.\venv\Scripts\Activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the application

```bash
streamlit run app.py
```

## Application Features

- User-friendly interface.
- Property detail input form.
- Machine learning-based price prediction.
- Estimated house selling price.

## Future Enhancements

- Add location-based house price prediction.
- Include more housing features.
- Improve model performance through hyperparameter tuning.
- Deploy the application online.

## Author

Ashwathi K

## Disclaimer

The predicted house prices are estimates based on historical housing data and should not be considered guaranteed market values.
