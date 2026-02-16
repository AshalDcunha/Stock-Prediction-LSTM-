# Stock Price Prediction using LSTM Neural Networks

## 📝 Short Description

An intelligent stock market prediction application that leverages LSTM (Long Short-Term Memory) deep learning to forecast stock prices for the next 10 business days. Built with Python, TensorFlow, and Streamlit, this tool analyzes historical stock data to provide actionable insights through beautiful, interactive visualizations.

## 🎯 Key Highlights

- **AI-Powered Predictions**: Uses a 3-layer LSTM neural network trained on historical market data
- **Real-Time Data**: Integrates with Yahoo Finance API for live stock information
- **Interactive Dashboard**: Built with Streamlit for seamless user experience
- **Technical Analysis**: Includes moving averages (100MA & 200MA) and volume analysis
- **10-Day Forecast**: Predicts future closing prices with visual charts
- **Export Functionality**: Download predictions as CSV for further analysis

## 🔬 Technical Stack

**Machine Learning**: TensorFlow/Keras LSTM Architecture  
**Data Processing**: Pandas, NumPy, Scikit-learn  
**Visualization**: Plotly, Matplotlib  
**Web Framework**: Streamlit  
**Data Source**: Yahoo Finance (yfinance)

## 💡 Use Cases

- Educational tool for learning deep learning and financial analysis
- Understanding LSTM applications in time-series forecasting
- Exploring stock market trends and patterns
- Building a foundation for quantitative trading strategies

## ⚡ Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Train the model
python train_model.py

# Run the app
streamlit run lstm_fixed.py
```

## 📊 What Makes It Special

Unlike simple moving average predictions, this project uses recurrent neural networks that can:
- Learn complex temporal patterns in stock data
- Remember long-term dependencies (50-day sequences)
- Adapt to different market conditions
- Process multiple features simultaneously (OHLCV data)

## 🎓 Perfect For

- Data Science students learning deep learning
- Financial analysts exploring ML applications
- Developers building fintech projects
- Anyone interested in stock market prediction

## ⚠️ Disclaimer

This project is strictly for **educational and demonstration purposes**. Stock market predictions are inherently uncertain, and this tool should **NOT** be used for actual trading decisions. Always consult financial professionals and conduct thorough research before making investment choices.

## 🌟 Features at a Glance

✅ Supports any stock ticker (AAPL, GOOGL, TSLA, etc.)  
✅ Customizable date ranges for analysis  
✅ Automatic fallback to sample data if API blocked  
✅ Real-time prediction visualization  
✅ Model performance metrics  
✅ Professional UI with dark mode charts  
✅ CSV export for predictions  
✅ Comprehensive error handling  

---

**Built with ❤️ for the data science and finance community**
