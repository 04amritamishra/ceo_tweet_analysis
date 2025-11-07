#!/bin/bash

# CEO Sentiment Analysis Dashboard Launcher

echo "🚀 Starting CEO Sentiment Analysis Dashboard..."
echo ""

# Check if streamlit is installed
if ! command -v streamlit &> /dev/null; then
    echo "❌ Streamlit not found. Installing dependencies..."
    pip install -r requirements.txt
fi

# Run the Streamlit app
echo "📊 Launching dashboard..."
streamlit run ceo_sentiment_dashboard.py

echo ""
echo "✅ Dashboard closed."