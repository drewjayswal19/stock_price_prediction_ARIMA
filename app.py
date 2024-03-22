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

from flask import Flask, render_template, request

app = Flask(__name__)

# Function to save ARIMA model
def save_arima_model(model_fit, filename):
    with open(filename, 'wb') as f:
        pickle.dump(model_fit, f)

# Function to load ARIMA model
def load_arima_model(filename):
    with open(filename, 'rb') as f:
        return pickle.load(f)

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        ticker_symbol = request.form['ticker']
    else:
        ticker_symbol = 'AAPL'

    start = pd.to_datetime('2021-01-01')
    end = pd.to_datetime(datetime.now())
    df = yf.download(ticker_symbol, start=start, end=end)

    dataset_ex_df = df.copy()
    dataset_ex_df = dataset_ex_df.reset_index()
    dataset_ex_df['Date'] = pd.to_datetime(dataset_ex_df['Date'])
    dataset_ex_df.set_index('Date', inplace=True)
    dataset_ex_df = dataset_ex_df['Close'].to_frame()

    X = dataset_ex_df.values
    size = int(len(X) * 0.8)
    train, test = X[0:size], X[size:len(X)]
    
    predictions = []  # Initialize predictions here

    model_filename = f'arima_trained_model_{ticker_symbol}.pkl'
    full_period_plot_filename = f'static/ARIMA_1_Day_Prediction_{ticker_symbol}.png'
    last_5_days_plot_filename = f'static/last_5_days_prediction_{ticker_symbol}.png'

    if not os.path.exists(model_filename):
        model_auto_arima = auto_arima(dataset_ex_df['Close'], seasonal=False, trace=True)
        print(model_auto_arima.summary())
        
        def arima_forecast(history, order):
            model = ARIMA(history, order=order)
            model_fit = model.fit()
            output = model_fit.forecast()
            yhat = output[0]
            return yhat
        
        history = [x for x in train.flatten()]
        for t in range(len(test)):
            try:
                yhat = arima_forecast(history, model_auto_arima.order)
            except np.linalg.LinAlgError:
                print(f"LinAlgError at step {t}, using fallback prediction")
                yhat = history[-1] if history else np.nan
            finally:
                predictions.append(yhat)
                history.append(test[t][0])

        # Generate the predictions if needed before plotting
        # ... additional code for prediction ...

        # Visualization for full period
        plt.figure(figsize=(10, 5), dpi=100)
        plt.plot(dataset_ex_df.iloc[size:, :].index, test.flatten(), label='Actual', linewidth=3)
        plt.plot(dataset_ex_df.iloc[size:, :].index, predictions, color='red', label='Predicted', linewidth=1)
        plt.title(f'ARIMA Model Predictions vs Actual Values for {ticker_symbol}')
        plt.xlabel('Date')
        plt.ylabel('Stock Price')
        plt.legend()
        plt.savefig(full_period_plot_filename)
        plt.close()

        # Prepare the data for last 7 days plot
        last_5_preds = predictions[-5:]
        last_5_days = dataset_ex_df['Close'].tail(5).to_frame()
        last_5_days['Predicted_Close'] = last_5_preds

        # Visualization for last 7 days
        plt.figure(figsize=(10, 5))
        # plt.plot(last_5_days.index, last_5_days['Close'], label='Historical Daily Close')
        plt.plot(last_5_days.index, last_5_days['Predicted_Close'], color='red', marker='o', linestyle='dashed', label='Predicted Close')
        plt.plot(last_5_days.index, last_5_days['Close'], color='green', marker='D', label='Actual Close')
        plt.xlabel('Date')
        plt.ylabel('Price')
        plt.title(f'ARIMA Model Predictions vs Actual Values for {ticker_symbol} in last 5 Days')
        plt.legend()
        plt.tight_layout()
        plt.savefig(last_5_days_plot_filename)
        plt.close()

        model = ARIMA(history, order=model_auto_arima.order)
        model_fit = model.fit()
        save_arima_model(model_fit, model_filename)

    else:
        model_fit = load_arima_model(model_filename)

    mse = mean_squared_error(test, predictions)
    rmse = np.sqrt(mse)
    next_day_forecast = model_fit.forecast(steps=1)[0]

    data = [(date.strftime('%Y-%m-%d'), actual[0], predicted) for date, actual, predicted in zip(dataset_ex_df.iloc[size:].index, test, predictions)]

    return render_template('index.html', ticker_symbol=ticker_symbol, plot_filename=full_period_plot_filename, last_5_days_plot_filename=last_5_days_plot_filename, data=data, mse=mse, rmse=rmse, next_day_forecast=next_day_forecast)

if __name__ == '__main__':
    app.run(debug=True)


