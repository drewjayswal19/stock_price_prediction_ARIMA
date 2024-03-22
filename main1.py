from flask import Flask, render_template, request, redirect, url_for
import pandas as pd
import numpy as np
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt
from pmdarima.arima import auto_arima
from datetime import datetime
import yfinance as yf
import os
import pickle
from sklearn.ensemble import RandomForestRegressor

app = Flask(__name__)

# Function to save ARIMA model
def save_arima_model(model_fit, filename):
    if os.path.exists(filename):
        os.remove(filename)  # Remove the existing file
    with open(filename, 'wb') as f:
        pickle.dump(model_fit, f)

# Function to load ARIMA model
def load_arima_model(filename):
    with open(filename, 'rb') as f:
        return pickle.load(f)

@app.route('/', methods=['GET', 'POST'])
def home():
    if request.method == 'POST':
        ticker_symbol = request.form['ticker']
        # Redirect to the index URL, passing the ticker symbol as a query parameter
        return redirect(url_for('index', ticker_symbol=ticker_symbol))
    else:
        # Render home.html if the method is GET
        return render_template('home.html')

@app.route('/index', methods=['GET'])
def index():
    ticker_symbol = request.args.get('ticker_symbol', None)
    if ticker_symbol:
        try:
            start = pd.to_datetime('2021-01-01')
            end = pd.to_datetime(datetime.now())
            df = yf.download(ticker_symbol, start=start, end=end)

            dataset_ex_df = df.copy()
            dataset_ex_df = dataset_ex_df.reset_index()
            dataset_ex_df['Date'] = pd.to_datetime(dataset_ex_df['Date'])
            dataset_ex_df.set_index('Date', inplace=True)
            dataset_ex_df = dataset_ex_df[['Close']]  # Selecting only 'Close' column

            X = dataset_ex_df.values
            size = int(len(X) * 0.8)
            train, test = X[0:size], X[size:len(X)]
            
            # ARIMA Model
            predictions_arima = []
            model_filename = f'arima_trained_model_{ticker_symbol}.pkl'
            if not os.path.exists(model_filename):
                model_auto_arima = auto_arima(dataset_ex_df['Close'], seasonal=False, trace=True)
                model = ARIMA(train, order=model_auto_arima.order)
                model_fit = model.fit()
                save_arima_model(model_fit, model_filename)
                print("ARIMA model trained and saved.")
            else:
                model_fit = load_arima_model(model_filename)
                print("ARIMA model loaded.")

            next_day_forecast_arima = model_fit.forecast(steps=1)[0]

            # Random Forest Model
            rf_model_filename = f'rf_trained_model_{ticker_symbol}.pkl'
            if not os.path.exists(rf_model_filename):
                rf_model = RandomForestRegressor()
                rf_model.fit(train, np.ravel(train))  # Convert train to 1D array
                with open(rf_model_filename, 'wb') as f:
                    pickle.dump(rf_model, f)
                print("Random Forest model trained and saved.")
            else:
                with open(rf_model_filename, 'rb') as f:
                    rf_model = pickle.load(f)
                print("Random Forest model loaded.")
            
            next_day_forecast_rf = rf_model.predict(test)[0]
            print("Next day forecast (Random Forest):", next_day_forecast_rf)

            return render_template('index.html', ticker_symbol=ticker_symbol, next_day_forecast_arima=next_day_forecast_arima, next_day_forecast_rf=next_day_forecast_rf)

        except Exception as e:
            print(f"An error occurred: {e}")
            error_message = f"Please provide a valid ticker symbol from Yahoo Finance."
            return render_template('index.html', error_message=error_message)
        
    else:
        return redirect(url_for('home'))

if __name__ == '__main__':
    app.run(debug=True)







# @app.route('/index', methods=['GET'])
# def index():
#     ticker_symbol = request.args.get('ticker_symbol', None)
#     if ticker_symbol:
#         try:
#             df = yf.download(ticker_symbol)  # Download all available data for the ticker

#             if not df.empty:
#                 dataset_ex_df = df.copy()
#                 dataset_ex_df = dataset_ex_df.reset_index()
#                 dataset_ex_df['Date'] = pd.to_datetime(dataset_ex_df['Date'])
#                 dataset_ex_df.set_index('Date', inplace=True)
#                 dataset_ex_df = dataset_ex_df['Close'].to_frame()

#                 starting_date = dataset_ex_df.index.min().strftime('%Y-%m-%d')
#                 ending_date = dataset_ex_df.index.max().strftime('%Y-%m-%d')

#                 model_filename = f'arima_trained_model_{ticker_symbol}.pkl'
                
#                 # Load the trained model if it exists, skip training
#                 if os.path.exists(model_filename):
#                     model_fit = load_arima_model(model_filename)
#                     print(f"Loaded model for {ticker_symbol} from {model_filename}")
#                 else:
#                     # Handle the case where the model file does not exist
#                     error_message = f"No pre-trained model available for {ticker_symbol}. Please train the model first."
#                     return render_template('index.html', error_message=error_message)

#                 # Assuming you've implemented functionality to make predictions and evaluate the model as before

#                 # Your existing code for plotting, calculating MSE/RMSE, etc., assuming a loaded model is used...

#             else:
#                 error_message = "No data found for the specified ticker symbol."
#                 return render_template('index.html', error_message=error_message)

#         except Exception as e:
#             print(f"An error occurred: {e}")
#             error_message = "An unexpected error occurred. Please try again."
#             return render_template('index.html', error_message=error_message)

#     else:
#         return redirect(url_for('home'))