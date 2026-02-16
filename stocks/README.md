# Stock Price Prediction using LSTM

A powerful stock market prediction application built with LSTM (Long Short-Term Memory) neural networks and Streamlit. This project predicts stock prices for the next 10 business days using historical data and deep learning.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.0+-orange.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.0+-red.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

## Features

- **Real-time Stock Data**: Fetches live stock data from Yahoo Finance
- **LSTM Neural Network**: 3-layer LSTM architecture for accurate predictions
- **Interactive Visualizations**: Beautiful charts using Plotly
- **Technical Indicators**: 100-day and 200-day moving averages
- **10-Day Forecast**: Predicts closing prices for the next 10 business days
- **Fallback Mode**: Uses sample data when yfinance is blocked
- **Export Predictions**: Download predictions as CSV

## Demo

The application provides:
- Historical stock price visualization
- Daily trading volume analysis
- Moving average trends (100MA & 200MA)
- Model performance on training and test data
- Future price predictions with downloadable results

## Technologies Used

- **Python 3.8+**
- **TensorFlow/Keras** - Deep learning framework
- **Streamlit** - Web application framework
- **yfinance** - Stock data fetching
- **Plotly** - Interactive visualizations
- **Pandas & NumPy** - Data manipulation
- **Scikit-learn** - Data preprocessing

##  Prerequisites

```bash
Python 3.8 or higher
pip (Python package manager)
```

##  Installation

1. **Clone the repository**
```bash
git clone https://github.com/yourusername/stock-prediction-lstm.git
cd stock-prediction-lstm
```

2. **Install required packages**
```bash
pip install -r requirements.txt
```

3. **Train the model** (First time only - takes 10-30 minutes)
```bash
python train_model.py
```
This will create `keras_model.keras` file needed for predictions.

4. **Run the application**
```bash
streamlit run lstm_fixed.py
```

5. **Open your browser**
Navigate to `http://localhost:8501`

##  Project Structure

```
stock-prediction-lstm/
│
├── lstm_fixed.py           # Main Streamlit application
├── train_model.py          # Model training script
├── keras_model.keras       # Trained LSTM model (generated)
├── requirements.txt        # Python dependencies
├── README.md              # Project documentation
│
├── training_history.png    # Training loss plot (generated)
└── prediction_samples.png  # Sample predictions (generated)
```

##  Usage

1. **Enter Stock Ticker**: Type any valid stock symbol (e.g., AAPL, GOOGL, MSFT)
2. **Set Date Range**: Choose your historical data range
3. **Click Fetch Data**: Application will load the stock data
4. **View Analysis**: Explore interactive charts and technical indicators
5. **See Predictions**: Scroll down to view 10-day price forecast
6. **Download Results**: Export predictions as CSV file

##  Model Architecture

```
Input Layer: (50 time steps, 5 features)
    ↓
LSTM Layer 1: 128 units + Dropout(0.2)
    ↓
LSTM Layer 2: 64 units + Dropout(0.2)
    ↓
LSTM Layer 3: 32 units + Dropout(0.2)
    ↓
Dense Output: 5 values (Open, High, Low, Volume, Close)
```

**Features Used:**
- Opening Price
- High Price
- Low Price
- Trading Volume
- Closing Price

**Training Configuration:**
- Sequence Length: 50 days
- Epochs: 50 (with early stopping)
- Batch Size: 32
- Optimizer: Adam
- Loss Function: Mean Squared Error

##  Model Performance

The model is trained on historical data with:
- 80% training data
- 20% testing data
- Early stopping to prevent overfitting
- Learning rate reduction on plateau

Performance metrics are displayed during training and saved as visualizations.

##  Predictions

The application predicts:
- **Next 10 business days** closing prices
- Excludes weekends (Saturday & Sunday)
- Shows predictions in both chart and table format
- Allows CSV export for further analysis

##  Important Notes

- **Educational Purpose**: This project is for learning and demonstration purposes only
- **Not Financial Advice**: Do not use these predictions for actual trading decisions
- **Past Performance**: Historical data does not guarantee future results
- **Market Volatility**: Stock markets are influenced by many unpredictable factors

##  Configuration

You can modify the following parameters in `train_model.py`:

```python
TICKER = 'AAPL'              # Stock symbol
START_DATE = '2010-01-01'    # Start date for training data
END_DATE = '2024-06-07'      # End date for training data
SEQUENCE_LENGTH = 50         # Days to look back
EPOCHS = 50                  # Training epochs
BATCH_SIZE = 32              # Batch size for training
```

##  Troubleshooting

**Issue: yfinance not fetching data**
- Solution: App automatically uses sample data for demonstration
- Alternative: Use Alpha Vantage API (requires free API key)

**Issue: Model file not found**
- Solution: Run `python train_model.py` to create the model

**Issue: Low prediction accuracy**
- Solution: Train with more epochs or more historical data
- Note: Stock prices are inherently difficult to predict

##  Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the project
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

##  License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

##  Author

**Your Name**
- GitHub: [@yourusername](https://github.com/yourusername)
- LinkedIn: [Your LinkedIn](https://linkedin.com/in/yourprofile)

##  Acknowledgments

- Stock data provided by [Yahoo Finance](https://finance.yahoo.com/)
- Built with [Streamlit](https://streamlit.io/)
- Deep learning with [TensorFlow](https://www.tensorflow.org/)
- Inspired by financial market analysis techniques

##  Learn More

- [LSTM Networks Explained](https://colah.github.io/posts/2015-08-Understanding-LSTMs/)
- [Streamlit Documentation](https://docs.streamlit.io/)
- [TensorFlow Tutorials](https://www.tensorflow.org/tutorials)

---


**Disclaimer**: This software is provided for educational purposes only. It is not intended as financial advice. Always do your own research before making investment decisions.
