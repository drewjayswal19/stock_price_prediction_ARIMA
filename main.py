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
from requests.exceptions import ConnectionError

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
            start = pd.to_datetime('2019-01-01')
            end = pd.to_datetime(datetime.now())
            df = yf.download(ticker_symbol, start=start, end=end)
            # df = yf.download(ticker_symbol)

            dataset_ex_df = df.copy()
            dataset_ex_df = dataset_ex_df.reset_index()
            dataset_ex_df['Date'] = pd.to_datetime(dataset_ex_df['Date'])
            dataset_ex_df.set_index('Date', inplace=True)
            dataset_ex_df = dataset_ex_df['Close'].to_frame()

            # Capture starting and ending dates from the DataFrame
            starting_date = dataset_ex_df.index.min().strftime('%Y-%m-%d')
            ending_date = dataset_ex_df.index.max().strftime('%Y-%m-%d')

            X = dataset_ex_df.values
            size = int(len(X) * 0.8)
            train, test = X[0:size], X[size:len(X)]
            
            predictions = []  # Initialize predictions here

            predictions = []

            model_filename = f'arima_trained_model_{ticker_symbol}.pkl'
            full_period_plot_filename = f'static/ARIMA_1_Day_Prediction_{ticker_symbol}.png'
            last_5_days_plot_filename = f'static/last_5_days_prediction_{ticker_symbol}.png'

            if not os.path.exists(model_filename):
                model_auto_arima = auto_arima(dataset_ex_df['Close'], seasonal=False, trace=True)
                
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

                plt.figure(figsize=(10, 5), dpi=100)
                plt.plot(dataset_ex_df.iloc[size:].index, test.flatten(), label='Actual', linewidth=3)
                plt.plot(dataset_ex_df.iloc[size:].index, predictions, color='red', label='Predicted', linewidth=1)
                plt.title(f'ARIMA Model Predictions vs Actual Values for {ticker_symbol}')
                plt.xlabel('Date')
                plt.ylabel('Stock Price')
                plt.legend()
                plt.savefig(full_period_plot_filename)
                plt.close()

                last_5_preds = predictions[-5:]
                last_5_days = dataset_ex_df['Close'].tail(5).to_frame()
                last_5_days['Predicted_Close'] = last_5_preds

                plt.figure(figsize=(10, 5))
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

            return render_template('index.html', ticker_symbol=ticker_symbol, plot_filename=full_period_plot_filename, last_5_days_plot_filename=last_5_days_plot_filename, 
                                   data=data, mse=mse, rmse=rmse, next_day_forecast=next_day_forecast, starting_date=starting_date, ending_date=ending_date)

        # except Exception as e:
        #     print(f"An error occurred: {e}")
        #     error_message = f"Please provide a valid ticker symbol from Yahoo Finance."
        #     return render_template('index.html', error_message=error_message)

        except ValueError as e:
            # This can catch errors such as invalid ticker symbols that result in empty datasets
            error_message = f"Could not retrieve data for '{ticker_symbol}'. Please check the ticker symbol and try again."
            return render_template('index.html', error_message=error_message)
        except ConnectionError:
            # This catches errors related to network problems or API accessibility
            error_message = "Failed to connect to Yahoo Finance. Please check your internet connection or try again later."
            return render_template('index.html', error_message=error_message)
        except Exception as e:
            # Fallback for unhandled exceptions
            print(f"An error occurred: {e}")  # For debugging purposes
            error_message = "An unexpected error occurred. Please try again later."
            return render_template('index.html', error_message=error_message)
        
    else:
        return redirect(url_for('home'))

if __name__ == '__main__':
    app.run(debug=True)













