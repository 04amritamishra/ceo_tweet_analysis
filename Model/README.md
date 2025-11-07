# CEO Sentiment Analysis Dashboard

A comprehensive Streamlit-based web application for analyzing CEO social media posts using advanced NLP models and AI-powered insights.

## Features

- 📊 **Complete Sentiment Analysis Pipeline**: Automated sentiment, emotion, and tone classification
- 📝 **Single Post Analysis**: Test individual posts without uploading full datasets
- 🤖 **AI-Powered Post Analysis**: Individual post analysis using DeepSeek via OpenRouter
- 📈 **Interactive Visualizations**: Charts and graphs for sentiment distribution, correlations, and stock performance
- 💰 **Stock Performance Correlation**: Multi-day stock change analysis by sentiment, emotion, and tone
- 📥 **Data Export**: Download analyzed results as CSV
- 🎯 **Real-time Analysis**: Run the complete pipeline with one click

## Quick Start

1. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the dashboard**:
   ```bash
   ./run_dashboard.sh
   ```
   Or manually:
   ```bash
   streamlit run ceo_sentiment_dashboard.py
   ```

3. **Open your browser** to the displayed URL (usually http://localhost:8501)

## Usage Guide

### For Dataset Analysis:
1. Upload your CEO sentiment CSV file
2. Click "🚀 Run Complete Analysis"
3. Explore visualizations and correlations
4. Use AI analysis for detailed insights

### For Single Post Testing:
1. Scroll to "📝 Single Post Analysis" in the sidebar
2. Paste any CEO post text
3. Click "🔍 Analyze Single Post"
4. View instant sentiment, emotion, and tone analysis
5. Optionally get AI-powered insights

## Pipeline Overview

The app implements a complete NLP pipeline:

1. **Sentiment Analysis**: FinBERT model for financial sentiment classification
2. **Emotion Detection**: RoBERTa GoEmotions model + NRC Lexicon
3. **Tone Classification**: Zero-shot BART for tone identification
4. **Stock Correlation**: Multi-day performance analysis
5. **AI Insights**: DeepSeek analysis for individual posts

## Data Format

Expected CSV columns:
- `Cleaned_Text`: Preprocessed post text
- `CEO_Name`: CEO identifier
- `Company`: Company name
- `Pct_Change_T1/T3/T5/T7`: Stock percentage changes
- `Engagement_Rate`: Post engagement metrics

## API Costs

- AI analysis uses OpenRouter's DeepSeek model
- Monitor usage on your OpenRouter dashboard
- The app limits batch analysis to control costs

## Requirements

- Python 3.8+
- CUDA-compatible GPU (optional, for faster inference)
- OpenRouter API key (for AI features)

## Deployment on Render

### 1. Prepare for Deployment

1. **Set Environment Variable**: In Render dashboard, add environment variable:
   - Name: `OPENROUTER_API_KEY`
   - Value: Your OpenRouter API key (starts with `sk-or-v1-`)

2. **Update requirements.txt**: Ensure all dependencies are listed (see current file)

### 2. Deploy on Render

1. Connect your GitHub repository to Render
2. Create a new Web Service
3. Configure build settings:
   - **Build Command**: `pip install -r requirements.txt`
   - **Start Command**: `streamlit run ceo_sentiment_dashboard.py --server.port $PORT --server.headless true --server.runOnSave false`
4. Add environment variable `OPENROUTER_API_KEY`
5. Deploy!

### 3. Post-Deployment

- The app will automatically use the API key from environment variables
- No manual API key entry needed for users
- All features work the same as local development

## Local Development vs Production

- **Local**: API key entered manually in sidebar
- **Production**: API key loaded from `OPENROUTER_API_KEY` environment variable
- **Fallback**: If no environment variable, shows input field for manual entry