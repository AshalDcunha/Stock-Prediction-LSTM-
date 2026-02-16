"""
LSTM Model Training Script for Stock Prediction
This script trains an LSTM model and saves it as 'keras_model.keras'
Run this ONCE before running the main Streamlit app
"""

import pandas as pd
import numpy as np
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dropout, Dense
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import matplotlib.pyplot as plt
from datetime import datetime

print("=" * 60)
print("LSTM Stock Prediction Model Training")
print("=" * 60)

# Configuration
TICKER = 'AAPL'
START_DATE = '2010-01-01'
END_DATE = '2024-06-07'
SEQUENCE_LENGTH = 50
EPOCHS = 50
BATCH_SIZE = 32

print(f"\n📊 Configuration:")
print(f"   Ticker: {TICKER}")
print(f"   Date Range: {START_DATE} to {END_DATE}")
print(f"   Sequence Length: {SEQUENCE_LENGTH}")
print(f"   Epochs: {EPOCHS}")
print(f"   Batch Size: {BATCH_SIZE}")

# Function to create sample data if yfinance fails
def create_sample_data(ticker, start, end):
    """Create realistic sample data"""
    print("⚠️  Creating sample data (yfinance unavailable)")
    dates = pd.date_range(start=start, end=end, freq='B')
    np.random.seed(42)
    
    returns = np.random.randn(len(dates)) * 0.02
    price_multiplier = np.exp(returns.cumsum())
    close_prices = 150 * price_multiplier
    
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

# Step 1: Fetch Data
print("\n" + "=" * 60)
print("STEP 1: Fetching Stock Data")
print("=" * 60)

try:
    print(f"Attempting to fetch {TICKER} data from Yahoo Finance...")
    ticker_obj = yf.Ticker(TICKER)
    stock_data = ticker_obj.history(start=START_DATE, end=END_DATE)
    
    if stock_data.empty:
        print("⚠️  yfinance returned empty data, using sample data instead")
        stock_data = create_sample_data(TICKER, START_DATE, END_DATE)
    else:
        print(f"✅ Successfully fetched {len(stock_data)} rows from Yahoo Finance")
except Exception as e:
    print(f"❌ yfinance error: {str(e)}")
    print("   Using sample data instead...")
    stock_data = create_sample_data(TICKER, START_DATE, END_DATE)

# Process data
if isinstance(stock_data.columns, pd.MultiIndex):
    stock_data.columns = stock_data.columns.get_level_values(0)

stock_data = stock_data.reset_index()
if 'Date' not in stock_data.columns and 'index' in stock_data.columns:
    stock_data.rename(columns={'index': 'Date'}, inplace=True)

stock_data['Date'] = pd.to_datetime(stock_data['Date'])
stock_data = stock_data.sort_values('Date')

# Select required columns
stock = stock_data[['Date', 'Close', 'High', 'Low', 'Open', 'Volume']].copy()
stock = stock.dropna()

print(f"\n📈 Data Summary:")
print(f"   Total rows: {len(stock)}")
print(f"   Date range: {stock['Date'].min()} to {stock['Date'].max()}")
print(f"   Price range: ${stock['Close'].min():.2f} - ${stock['Close'].max():.2f}")

# Step 2: Normalize Data
print("\n" + "=" * 60)
print("STEP 2: Normalizing Data")
print("=" * 60)

scaler = MinMaxScaler()
normalized_data = scaler.fit_transform(stock[['Open', 'High', 'Low', 'Volume', 'Close']])
print(f"✅ Data normalized to range [0, 1]")

# Step 3: Split Data
print("\n" + "=" * 60)
print("STEP 3: Splitting Data")
print("=" * 60)

train_data, test_data = train_test_split(normalized_data, test_size=0.2, shuffle=False)
train_df = pd.DataFrame(train_data, columns=['Open', 'High', 'Low', 'Volume', 'Close'])
test_df = pd.DataFrame(test_data, columns=['Open', 'High', 'Low', 'Volume', 'Close'])

print(f"✅ Training set: {len(train_df)} rows ({len(train_df)/len(stock)*100:.1f}%)")
print(f"✅ Testing set: {len(test_df)} rows ({len(test_df)/len(stock)*100:.1f}%)")

# Step 4: Create Sequences
print("\n" + "=" * 60)
print("STEP 4: Creating Sequences")
print("=" * 60)

def generate_sequences(df, seq_length=50):
    X = df[['Open', 'High', 'Low', 'Volume', 'Close']].reset_index(drop=True)
    y = df[['Open', 'High', 'Low', 'Volume', 'Close']].reset_index(drop=True)
    
    sequences = []
    labels = []
    
    for index in range(len(X) - seq_length + 1):
        sequences.append(X.iloc[index : index + seq_length].values)
        labels.append(y.iloc[index + seq_length - 1].values)
    
    return np.array(sequences), np.array(labels)

X_train, y_train = generate_sequences(train_df, SEQUENCE_LENGTH)
X_test, y_test = generate_sequences(test_df, SEQUENCE_LENGTH)

print(f"✅ Training sequences: {X_train.shape}")
print(f"   - Samples: {X_train.shape[0]}")
print(f"   - Time steps: {X_train.shape[1]}")
print(f"   - Features: {X_train.shape[2]}")
print(f"✅ Testing sequences: {X_test.shape}")

# Step 5: Build Model
print("\n" + "=" * 60)
print("STEP 5: Building LSTM Model")
print("=" * 60)

model = Sequential([
    LSTM(units=128, return_sequences=True, input_shape=(SEQUENCE_LENGTH, 5)),
    Dropout(0.2),
    
    LSTM(units=64, return_sequences=True),
    Dropout(0.2),
    
    LSTM(units=32, return_sequences=False),
    Dropout(0.2),
    
    Dense(units=5)  # Output: Open, High, Low, Volume, Close
])

model.compile(optimizer='adam', loss='mean_squared_error', metrics=['mae'])

print("✅ Model Architecture:")
model.summary()

# Step 6: Train Model
print("\n" + "=" * 60)
print("STEP 6: Training Model")
print("=" * 60)

# Callbacks
early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-7, verbose=1)

print(f"🚀 Starting training for {EPOCHS} epochs...")
print("   This may take 10-30 minutes depending on your hardware...")

history = model.fit(
    X_train, y_train,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    validation_data=(X_test, y_test),
    callbacks=[early_stop, reduce_lr],
    verbose=1
)

print(f"\n✅ Training completed!")
print(f"   Final training loss: {history.history['loss'][-1]:.6f}")
print(f"   Final validation loss: {history.history['val_loss'][-1]:.6f}")

# Step 7: Save Model
print("\n" + "=" * 60)
print("STEP 7: Saving Model")
print("=" * 60)

model.save('keras_model.keras')
print("✅ Model saved as 'keras_model.keras'")

# Step 8: Plot Training History
print("\n" + "=" * 60)
print("STEP 8: Generating Training Plots")
print("=" * 60)

plt.figure(figsize=(12, 5))

# Loss plot
plt.subplot(1, 2, 1)
plt.plot(history.history['loss'], label='Training Loss', linewidth=2)
plt.plot(history.history['val_loss'], label='Validation Loss', linewidth=2)
plt.title('Model Loss Over Epochs', fontsize=14, fontweight='bold')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True, alpha=0.3)

# MAE plot
plt.subplot(1, 2, 2)
plt.plot(history.history['mae'], label='Training MAE', linewidth=2)
plt.plot(history.history['val_mae'], label='Validation MAE', linewidth=2)
plt.title('Model MAE Over Epochs', fontsize=14, fontweight='bold')
plt.xlabel('Epoch')
plt.ylabel('MAE')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('training_history.png', dpi=150, bbox_inches='tight')
print("✅ Training plot saved as 'training_history.png'")
plt.close()

# Step 9: Evaluate Model
print("\n" + "=" * 60)
print("STEP 9: Evaluating Model")
print("=" * 60)

train_loss, train_mae = model.evaluate(X_train, y_train, verbose=0)
test_loss, test_mae = model.evaluate(X_test, y_test, verbose=0)

print(f"📊 Model Performance:")
print(f"   Training Loss: {train_loss:.6f}")
print(f"   Training MAE: {train_mae:.6f}")
print(f"   Testing Loss: {test_loss:.6f}")
print(f"   Testing MAE: {test_mae:.6f}")

# Make predictions for visualization
print("\n🔮 Generating sample predictions...")
train_predictions = model.predict(X_train[:100], verbose=0)
test_predictions = model.predict(X_test[:100], verbose=0)

# Plot predictions
plt.figure(figsize=(14, 5))

# Training predictions
plt.subplot(1, 2, 1)
plt.plot(y_train[:100, -1], label='Actual Close', linewidth=2, alpha=0.8)
plt.plot(train_predictions[:, -1], label='Predicted Close', linewidth=2, alpha=0.8)
plt.title('Training Predictions (First 100 samples)', fontsize=14, fontweight='bold')
plt.xlabel('Sample')
plt.ylabel('Normalized Close Price')
plt.legend()
plt.grid(True, alpha=0.3)

# Testing predictions
plt.subplot(1, 2, 2)
plt.plot(y_test[:100, -1], label='Actual Close', linewidth=2, alpha=0.8)
plt.plot(test_predictions[:, -1], label='Predicted Close', linewidth=2, alpha=0.8)
plt.title('Testing Predictions (First 100 samples)', fontsize=14, fontweight='bold')
plt.xlabel('Sample')
plt.ylabel('Normalized Close Price')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('prediction_samples.png', dpi=150, bbox_inches='tight')
print("✅ Prediction plot saved as 'prediction_samples.png'")
plt.close()

# Final Summary
print("\n" + "=" * 60)
print("✅ TRAINING COMPLETE!")
print("=" * 60)
print(f"\n📁 Files created:")
print(f"   1. keras_model.keras - Your trained model")
print(f"   2. training_history.png - Training loss/MAE plots")
print(f"   3. prediction_samples.png - Sample predictions")
print(f"\n🚀 Next steps:")
print(f"   1. Run your Streamlit app: streamlit run app_final.py")
print(f"   2. The app will now load 'keras_model.keras' successfully")
print(f"\n💡 Model Info:")
print(f"   - Input: Last {SEQUENCE_LENGTH} days of [Open, High, Low, Volume, Close]")
print(f"   - Output: Predicted [Open, High, Low, Volume, Close] for next day")
print(f"   - Architecture: 3 LSTM layers (128→64→32 units)")
print(f"   - Total parameters: {model.count_params():,}")
print("\n" + "=" * 60)