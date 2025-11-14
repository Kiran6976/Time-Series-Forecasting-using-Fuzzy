# Stock Price Forecasting using Fuzzy Logic

A time series forecasting project that uses two fuzzy logic approaches to predict stock prices:
- **Rough Set Fuzzy Logic**
- **Intuitionistic Fuzzy Logic**

## Features

- Upload CSV files with stock data
- Train models on the last 3 months of data
- Predict the next month's prices
- Compare predictions with actual data
- Automatically select the most accurate model
- Interactive web interface using Streamlit

## Installation

All required packages are already installed:
- pandas
- numpy
- scikit-fuzzy
- streamlit
- matplotlib
- scikit-learn

## Usage

1. The application is already running at the provided URL
2. Upload your stock data CSV file
3. Select the date and price columns
4. Configure training months and lookback days
5. Click "Train & Predict" to run both models
6. View comparison results and download predictions

## CSV Format

Your CSV file should have columns like:
- Date (e.g., 2024-09-01)
- Open, High, Low, Close (stock prices)
- Volume (optional)

Example:
```csv
Date,Open,High,Low,Close,Volume
2024-09-01,150.2,152.5,149.8,151.3,1000000
2024-09-02,151.5,153.2,150.9,152.1,1050000
```

## Sample Data

A sample stock data file `sample_stock_data.csv` is included for testing.

## Models

### Rough Set Fuzzy Logic
- Combines rough set theory with fuzzy logic
- Uses lower and upper approximations
- Good for handling uncertainty in boundaries

### Intuitionistic Fuzzy Logic
- Uses membership, non-membership, and hesitation degrees
- Better captures indeterminacy in data
- Three-way decision making

## Project Structure

```
.
├── main.py                          # Streamlit application
├── src/
│   ├── models/
│   │   ├── rough_set_fuzzy.py      # Rough set fuzzy logic model
│   │   └── intuitionistic_fuzzy.py  # Intuitionistic fuzzy logic model
│   └── utils/
│       └── data_preprocessing.py    # Data loading and preprocessing
├── sample_stock_data.csv            # Sample data for testing
└── README.md                        # This file
```

## How It Works

1. **Data Upload**: Upload a CSV file with stock prices
2. **Training**: The system uses the last N months (default: 3) for training
3. **Prediction**: Both models predict the next month's prices
4. **Comparison**: Performance metrics (RMSE, MAE, MAPE) are calculated
5. **Best Model Selection**: The model with lower RMSE is selected as the winner
6. **Results**: View predictions, charts, and download results

## Metrics

- **RMSE (Root Mean Square Error)**: Measures average prediction error
- **MAE (Mean Absolute Error)**: Average absolute difference
- **MAPE (Mean Absolute Percentage Error)**: Percentage error
- **MSE (Mean Square Error)**: Square of average error

## License

MIT License
