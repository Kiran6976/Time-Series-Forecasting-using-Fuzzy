import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from src.utils.data_preprocessing import (
    load_stock_data, prepare_training_data, create_sequences,
    normalize_data, denormalize_data, calculate_metrics
)
from src.models.rough_set_fuzzy import RoughSetFuzzyPredictor
from src.models.intuitionistic_fuzzy import IntuitionisticFuzzyPredictor

st.set_page_config(page_title="Stock Price Forecasting with Fuzzy Logic", layout="wide")

st.title("📈 Time Series Stock Forecasting using Fuzzy Logic")
st.markdown("### Compare Rough Set Fuzzy vs Intuitionistic Fuzzy approaches")

st.sidebar.header("Configuration")

uploaded_file = st.sidebar.file_uploader("Upload Stock Data CSV", type=['csv'])

if uploaded_file is not None:
    st.sidebar.success("File uploaded successfully!")
    
    df = pd.read_csv(uploaded_file)
    
    st.subheader("📊 Data Preview")
    st.dataframe(df.head(10))
    
    st.sidebar.subheader("Column Selection")
    date_column = st.sidebar.selectbox("Select Date Column", df.columns, index=0)
    price_column = st.sidebar.selectbox("Select Price Column (to predict)", 
                                       [col for col in df.columns if col != date_column],
                                       index=0)
    
    training_months = st.sidebar.slider("Number of Training Months", 1, 12, 3)
    lookback_days = st.sidebar.slider("Lookback Days", 3, 30, 5)
    
    if st.sidebar.button("🚀 Train & Predict", type="primary"):
        with st.spinner("Processing data and training models..."):
            try:
                train_df, test_df = prepare_training_data(
                    df, date_column=date_column, 
                    price_column=price_column, 
                    months=training_months
                )
                
                st.info(f"Training data: {len(train_df)} rows | Test data: {len(test_df)} rows")
                
                if len(train_df) < lookback_days + 10:
                    st.error(f"Not enough training data! Need at least {lookback_days + 10} rows.")
                else:
                    train_prices = train_df[price_column].values
                    test_prices = test_df[price_column].values
                    
                    train_norm, min_val, max_val = normalize_data(train_prices)
                    
                    X_train, y_train = create_sequences(train_prices, lookback=lookback_days)
                    X_test_from_train = train_prices[-lookback_days:]
                    
                    st.success("✅ Data preprocessed successfully!")
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.subheader("🔴 Rough Set Fuzzy Logic")
                        with st.spinner("Training Rough Set Fuzzy model..."):
                            rough_model = RoughSetFuzzyPredictor(lookback=lookback_days)
                            rough_model.train(X_train, y_train)
                            
                            rough_predictions = []
                            current_sequence = X_test_from_train.copy()
                            
                            for i in range(len(test_prices)):
                                pred = rough_model.predict(current_sequence.reshape(1, -1))
                                rough_predictions.append(pred[0])
                                current_sequence = np.append(current_sequence[1:], pred[0])
                            
                            rough_predictions = np.array(rough_predictions)
                            rough_metrics = calculate_metrics(test_prices, rough_predictions)
                            
                            st.write("**Performance Metrics:**")
                            st.metric("RMSE", f"{rough_metrics['RMSE']:.4f}")
                            st.metric("MAE", f"{rough_metrics['MAE']:.4f}")
                            st.metric("MAPE", f"{rough_metrics['MAPE']:.2f}%")
                    
                    with col2:
                        st.subheader("🔵 Intuitionistic Fuzzy Logic")
                        with st.spinner("Training Intuitionistic Fuzzy model..."):
                            intuitionistic_model = IntuitionisticFuzzyPredictor(lookback=lookback_days)
                            intuitionistic_model.train(X_train, y_train)
                            
                            intuitionistic_predictions = []
                            current_sequence = X_test_from_train.copy()
                            
                            for i in range(len(test_prices)):
                                pred = intuitionistic_model.predict(current_sequence.reshape(1, -1))
                                intuitionistic_predictions.append(pred[0])
                                current_sequence = np.append(current_sequence[1:], pred[0])
                            
                            intuitionistic_predictions = np.array(intuitionistic_predictions)
                            intuitionistic_metrics = calculate_metrics(test_prices, intuitionistic_predictions)
                            
                            st.write("**Performance Metrics:**")
                            st.metric("RMSE", f"{intuitionistic_metrics['RMSE']:.4f}")
                            st.metric("MAE", f"{intuitionistic_metrics['MAE']:.4f}")
                            st.metric("MAPE", f"{intuitionistic_metrics['MAPE']:.2f}%")
                    
                    st.subheader("📊 Prediction Comparison")
                    
                    fig, ax = plt.subplots(figsize=(14, 6))
                    
                    test_dates = test_df[date_column].values if date_column in test_df.columns else range(len(test_prices))
                    
                    ax.plot(test_dates, test_prices, label='Actual Prices', 
                           color='green', linewidth=2, marker='o')
                    ax.plot(test_dates, rough_predictions, label='Rough Set Fuzzy', 
                           color='red', linewidth=2, marker='s', linestyle='--')
                    ax.plot(test_dates, intuitionistic_predictions, label='Intuitionistic Fuzzy', 
                           color='blue', linewidth=2, marker='^', linestyle='--')
                    
                    ax.set_xlabel('Date/Time Period', fontsize=12)
                    ax.set_ylabel('Stock Price', fontsize=12)
                    ax.set_title('Stock Price Prediction Comparison', fontsize=14, fontweight='bold')
                    ax.legend(fontsize=10)
                    ax.grid(True, alpha=0.3)
                    plt.xticks(rotation=45)
                    plt.tight_layout()
                    
                    st.pyplot(fig)
                    
                    st.subheader("🏆 Final Results")
                    
                    if rough_metrics['RMSE'] < intuitionistic_metrics['RMSE']:
                        winner = "Rough Set Fuzzy Logic"
                        winner_predictions = rough_predictions
                        winner_metrics = rough_metrics
                        color = "red"
                    else:
                        winner = "Intuitionistic Fuzzy Logic"
                        winner_predictions = intuitionistic_predictions
                        winner_metrics = intuitionistic_metrics
                        color = "blue"
                    
                    st.success(f"🎯 **Best Model: {winner}**")
                    
                    col1, col2, col3, col4 = st.columns(4)
                    col1.metric("RMSE", f"{winner_metrics['RMSE']:.4f}")
                    col2.metric("MAE", f"{winner_metrics['MAE']:.4f}")
                    col3.metric("MAPE", f"{winner_metrics['MAPE']:.2f}%")
                    col4.metric("MSE", f"{winner_metrics['MSE']:.4f}")
                    
                    rough_error_pct = ((rough_predictions - test_prices) / test_prices) * 100
                    intuitionistic_error_pct = ((intuitionistic_predictions - test_prices) / test_prices) * 100
                    best_error_pct = ((winner_predictions - test_prices) / test_prices) * 100
                    
                    results_df = pd.DataFrame({
                        'Date': test_dates,
                        'Actual Price': test_prices,
                        'Rough Set Fuzzy': rough_predictions,
                        'Rough Set Error %': rough_error_pct,
                        'Intuitionistic Fuzzy': intuitionistic_predictions,
                        'Intuitionistic Error %': intuitionistic_error_pct,
                        'Best Prediction': winner_predictions,
                        'Best Error %': best_error_pct
                    })
                    
                    st.subheader("📋 Detailed Results")
                    st.dataframe(results_df)
                    
                    csv = results_df.to_csv(index=False)
                    st.download_button(
                        label="📥 Download Results as CSV",
                        data=csv,
                        file_name='stock_predictions.csv',
                        mime='text/csv'
                    )
                    
            except Exception as e:
                st.error(f"An error occurred: {str(e)}")
                st.exception(e)

else:
    st.info("👈 Please upload a CSV file with stock data to begin")
    
    st.markdown("""
    ### 📖 How to use:
    
    1. **Upload CSV File**: Upload your stock data in CSV format
    2. **Select Columns**: Choose the date and price columns
    3. **Configure Parameters**: Set training months and lookback days
    4. **Train & Predict**: Click the button to train both models and compare results
    
    ### 🔍 About the Models:
    
    **Rough Set Fuzzy Logic:**
    - Combines rough set theory with fuzzy logic
    - Uses lower and upper approximations
    - Good for handling uncertainty in boundaries
    
    **Intuitionistic Fuzzy Logic:**
    - Uses membership, non-membership, and hesitation degrees
    - Better captures indeterminacy in data
    - Three-way decision making
    
    ### 📊 Expected CSV Format:
    
    | Date       | Open  | High  | Low   | Close | Volume   |
    |------------|-------|-------|-------|-------|----------|
    | 2024-09-01 | 150.2 | 152.5 | 149.8 | 151.3 | 1000000  |
    | 2024-09-02 | 151.5 | 153.2 | 150.9 | 152.1 | 1050000  |
    """)
