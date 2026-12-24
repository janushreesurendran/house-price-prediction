# House Price Prediction

An end-to-end Machine Learning project that predicts house prices using Linear Regression. The project includes data preprocessing, model training, evaluation, a FastAPI prediction API, and Docker containerization.

## Project Overview

This project uses housing data to predict property prices based on features such as bedrooms, bathrooms, living area, lot size, condition, year built, and location.

## Technologies Used

- Python 3.11
- Pandas and NumPy
- Scikit-learn
- Matplotlib and Seaborn
- FastAPI
- Pydantic
- Joblib
- Docker

## Project Structure

```text
house_price_prediction/
├── backend/
│   └── app/
│       ├── __init__.py
│       └── main.py
├── data/
│   └── house_price_data.csv
├── models/
│   └── house_price_model.joblib
├── notebooks/
│   └── eda.ipynb
├── .dockerignore
├── .gitignore
├── Dockerfile
├── README.md
├── requirements.txt
└── train.py
```

## Machine Learning Workflow

1. Data loading and understanding
2. Exploratory Data Analysis (EDA)
3. Feature selection
4. Train-test splitting
5. Numerical scaling using StandardScaler
6. Categorical encoding using OneHotEncoder
7. ColumnTransformer and Pipeline
8. Linear Regression model training
9. Model evaluation
10. Model serialization using Joblib

## Model Performance

The dataset was split into 80% training and 20% testing data.

| Metric | Result |
|---|---:|
| MAE | 121,226.54 |
| RMSE | 213,365.51 |
| R² Score | 0.6940 |

## Running Locally

Install dependencies:

```bash
pip install -r requirements.txt
```

Train the model:

```bash
python train.py
```

Start the FastAPI application from the project root:

```bash
uvicorn backend.app.main:app --reload
```

Open API documentation:

http://127.0.0.1:8000/docs

## Running with Docker

Build the Docker image:

```bash
docker build -t house-price-api .
```

Run the container:

```bash
docker run -d -p 8000:8000 --name house-price-container house-price-api
```

Check running containers:

```bash
docker ps
```

Stop the container:

```bash
docker stop house-price-container
```

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API health check |
| POST | `/predict` | Predict house price |

## Sample Prediction

Input:

```json
{
  "bedrooms": 3,
  "bathrooms": 2,
  "sqft_living": 1800,
  "sqft_lot": 5000,
  "floors": 1,
  "waterfront": 0,
  "view": 0,
  "condition": 3,
  "yr_built": 1995,
  "yr_renovated": 0,
  "city": "Seattle",
  "statezip": "WA 98103"
}
```

Example output:

```json
{
  "predicted_price": 581996.34
}
```

## Future Improvements

- Experiment with additional regression algorithms.
- Improve model performance through feature engineering.
- Add automated testing.
- Implement model monitoring and deployment improvements.