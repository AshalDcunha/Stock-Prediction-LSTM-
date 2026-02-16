import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import yfinance as yf
from keras.models import load_model
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dropout, Dense
from plotly.subplots import make_subplots
import plotly.graph_objects as go
import plotly.io as pi
import plotly.express as px
import datetime
from datetime import timedelta
import streamlit as st


# Function to create sample data when yfinance fails
def create_sample_data(ticker, start, end):
    """Create realistic sample data for testing when yfinance is blocked"""
    dates = pd.date_range(start=start, end=end, freq='B')
    np.random.seed(hash(ticker) % 2**32)
    
    base_prices = {'AAPL': 150, 'GOOGL': 100, 'MSFT': 250, 'TSLA': 200, 'AMZN': 120}
    base_price = base_prices.get(ticker, 100)
    
    returns = np.random.randn(len(dates)) * 0.02
    price_multiplier = np.exp(returns.cumsum())
    close_prices = base_price * price_multiplier
    
    trend = np.linspace(0, len(dates) * 0.001, len(dates))
    close_prices = close_prices * (1 + trend)
    
    stock_data = pd.DataFrame({
        'Open': close_prices + np.random.randn(len(dates)) * 2,
        'High': close_prices + np.abs(np.random.randn(len(dates))) * 3,
        'Low': close_prices - np.abs(np.random.randn(len(dates))) * 3,
        'Close': close_prices,
        'Volume': np.random.randint(50000000, 150000000, len(dates))
    }, index=dates)
    
    stock_data['High'] = stock_data[['Open', 'High', 'Close']].max(axis=1)
    stock_data['Low'] = stock_data[['Open', 'Low', 'Close']].min(axis=1)
    
    return stock_data


# Streamlit App
st.title('Stock Trend Prediction')

user_input = st.text_input('Enter Stock Ticker', 'AAPL')
ticker_symbol = user_input

user_date_input_start = st.text_input('Enter start_date', "2010-01-01")
user_date_input_end = st.text_input('Enter end_date', "2024-06-07")

start_date = user_date_input_start
end_date = user_date_input_end
ticker_symbol = user_input

# Fetch the historical data with error handling
try:
    st.write(f"Fetching data for {ticker_symbol}...")
    stock_data = yf.download(ticker_symbol, start=start_date, end=end_date, progress=False)
    
    # Check if data is empty
    if stock_data.empty:
        st.warning("⚠️ yfinance is blocked or returned no data. Using sample data for demonstration.")
        stock_data = create_sample_data(ticker_symbol, start_date, end_date)
    else:
        st.success("✅ Real data fetched successfully!")
        
except Exception as e:
    st.warning(f"⚠️ yfinance error: {str(e)}. Using sample data for demonstration.")
    stock_data = create_sample_data(ticker_symbol, start_date, end_date)

# Handle multi-level columns from yfinance
if isinstance(stock_data.columns, pd.MultiIndex):
    stock_data.columns = stock_data.columns.get_level_values(0)

stock_data = stock_data.reset_index()

# Rename index to Date if needed
if 'Date' not in stock_data.columns and 'index' in stock_data.columns:
    stock_data.rename(columns={'index': 'Date'}, inplace=True)

stock_data.head()

# Display the first few rows of the data
st.write(stock_data.head())

# Describing data
st.write(stock_data.describe())

# Plotting Daily volume trade
st.subheader('Daily Volume Trade')
fig1 = px.line(stock_data, x='Date', y='Volume')
fig1.update_xaxes(title='Date')
fig1.update_yaxes(title='Volume')
fig1.update_layout(template='plotly_dark')
st.plotly_chart(fig1)

# Closing Prices Over Time
st.subheader('Closing Prices Over Time')
fig = px.line(stock_data, x='Date', y='Close')
fig.update_xaxes(title='Date')
fig.update_yaxes(title='Closing Price')
fig.update_layout(template='plotly_dark')
st.plotly_chart(fig)

# Visualizations
st.subheader('100 Days Moving Average')
ma100 = stock_data.Close.rolling(100).mean()
fig = px.line(x=stock_data['Date'], y=ma100)
fig.update_xaxes(title='Date')
fig.update_yaxes(title='Closing Price')
fig.update_layout(template='plotly_dark')
st.plotly_chart(fig)

st.subheader('Closing Price vs Time chart with 100MA & 200MA')
# Calculate the moving averages
ma100 = stock_data['Close'].rolling(100).mean()
ma200 = stock_data['Close'].rolling(200).mean()

# Create a figure
fig = go.Figure()

# Add the original closing prices
fig.add_trace(go.Scatter(x=stock_data['Date'], y=stock_data['Close'], mode='lines', name='Close'))

# Add the 100-day MA
fig.add_trace(go.Scatter(x=stock_data['Date'], y=ma100, mode='lines', name='100MA', line=dict(color='red')))

# Add the 200-day MA
fig.add_trace(go.Scatter(x=stock_data['Date'], y=ma200, mode='lines', name='200MA', line=dict(color='green')))

# Update layout
fig.update_layout(
    xaxis_title='Date',
    yaxis_title='Price',
    template='plotly_dark'
)

st.plotly_chart(fig)

# Prepare data for model
stock_data['Date'] = pd.to_datetime(stock_data['Date'])
stock_data = stock_data.sort_values('Date')
stock = stock_data[['Date', 'Close', 'High', 'Low', 'Open', 'Volume']]
scaler = MinMaxScaler()

stock = stock.dropna()  

normalized_data = stock[['Open', 'High', 'Low', 'Volume', 'Close']].copy()
normalized_data = scaler.fit_transform(normalized_data)

# Splitting data into training and testing
train_data, test_data = train_test_split(normalized_data, test_size=0.2, shuffle=False)
train_df = pd.DataFrame(train_data, columns=['Open', 'High', 'Low', 'Volume', 'Close'])
test_df = pd.DataFrame(test_data, columns=['Open', 'High', 'Low', 'Volume', 'Close'])

def generate_sequences(df, seq_length=50):
    X = df[['Open', 'High', 'Low', 'Volume', 'Close']].reset_index(drop=True)
    y = df[['Open', 'High', 'Low', 'Volume', 'Close']].reset_index(drop=True)

    sequences = []
    labels = []

    for index in range(len(X) - seq_length + 1):
        sequences.append(X.iloc[index : index + seq_length].values)
        labels.append(y.iloc[index + seq_length - 1].values)

    sequences = np.array(sequences)
    labels = np.array(labels)

    return sequences, labels

train_sequences, train_labels = generate_sequences(train_df)
test_sequences, test_labels = generate_sequences(test_df)

# Load my model
try:
    model = load_model('keras_model.keras')
    st.success("✅ Model loaded successfully!")
except Exception as e:
    st.error(f"❌ Model file not found!")
    st.write("**You need to train the model first:**")
    st.code("python train_model.py", language="bash")
    st.write("This will create the 'keras_model.keras' file needed for predictions.")
    st.stop()

# Testing Part
train_predictions = model.predict(train_sequences, verbose=0)
test_predictions = model.predict(test_sequences, verbose=0)

fig = make_subplots(rows=1, cols=1, subplot_titles=('Close Predictions'))

# FIX: Close price is at index -1 (last column), not index 0
train_close_pred = train_predictions[:, -1]
train_close_actual = train_labels[:, -1]

st.subheader('Close Price Predictions on Training Data')

fig.add_trace(go.Scatter(x=np.arange(len(train_close_actual)), y=train_close_actual, mode='lines', name='Actual', opacity=0.9))
fig.add_trace(go.Scatter(x=np.arange(len(train_close_pred)), y=train_close_pred, mode='lines', name='Predicted', opacity=0.6))

fig.update_layout(template='plotly_dark')
st.plotly_chart(fig)

fig = make_subplots(rows=1, cols=1, subplot_titles=('Close Predictions'))

# FIX: Get all test predictions, not just first row
test_close_pred = test_predictions[:, -1]
test_close_actual = test_labels[:, -1]

st.subheader('Close Price Predictions on Test Data')

fig.add_trace(go.Scatter(x=np.arange(len(test_close_actual)), y=test_close_actual, mode='lines', name='Actual', opacity=0.9))
fig.add_trace(go.Scatter(x=np.arange(len(test_close_pred)), y=test_close_pred, mode='lines', name='Predicted', opacity=0.6))

fig.update_layout(template='plotly_dark')
st.plotly_chart(fig)

# Next 10 days prediction
latest_prediction = []
last_seq = train_sequences[-1]

for _ in range(10):
    prediction = model.predict(last_seq.reshape(1, last_seq.shape[0], last_seq.shape[1]), verbose=0)
    latest_prediction.append(prediction)
    last_seq = np.vstack((last_seq[1:], prediction))

# Prepare data for the final prediction
predicted_data_next = np.array(latest_prediction).squeeze()

# Get min and max for denormalization
min_close = stock_data['Close'].min()
max_close = stock_data['Close'].max()

# Denormalize using MinMaxScaler formula
denormalized_predicted_prices = predicted_data_next[:, -1] * (max_close - min_close) + min_close

# Generate dates for the next 10 business days
last_date = stock_data['Date'].max()

dates = []
i = 1
while len(dates) < 10:
    next_date = last_date + timedelta(days=i)
    if next_date.weekday() < 5:  # 0 = Monday, 1 = Tuesday, ..., 4 = Friday
        dates.append(next_date)
    i += 1

# Plotting the denormalized predicted values
st.subheader('Predicted Close Prices for the Next 10 Days')

fig = go.Figure()

# Add the predicted data
fig.add_trace(go.Scatter(x=dates, y=denormalized_predicted_prices, mode='lines+markers', line=dict(color='blue')))

# Update layout
fig.update_layout(
    xaxis_title='Date',
    yaxis_title='Predicted Price',
)
fig.update_xaxes(showline=True)
fig.update_yaxes(tickformat=".2f", showline=True)

# Display the plot in Streamlit
st.plotly_chart(fig)

# Display prediction table
st.write("### Predicted Prices Table")
prediction_df = pd.DataFrame({
    'Date': [d.strftime('%Y-%m-%d') for d in dates],
    'Day': [d.strftime('%A') for d in dates],
    'Predicted Close Price': [f"${price:.2f}" for price in denormalized_predicted_prices]
})
st.dataframe(prediction_df, use_container_width=True, hide_index=True)

# Add download button
csv = prediction_df.to_csv(index=False)
st.download_button(
    label="📥 Download Predictions as CSV",
    data=csv,
    file_name=f"{ticker_symbol}_predictions.csv",
    mime="text/csv"
)

st.write("---")
st.info("💡 **Note:** This model uses LSTM neural networks. Past performance does not guarantee future results. This is for educational purposes only.")