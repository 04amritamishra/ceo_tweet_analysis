import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import torch
from transformers import pipeline
from nrclex import NRCLex
from openai import OpenAI
import os
import time

# GPU Detection and Setup
def setup_gpu():
    """Setup GPU for faster inference"""
    if torch.cuda.is_available():
        device_count = torch.cuda.device_count()
        device_name = torch.cuda.get_device_name(0)
        # Clear any existing GPU cache
        torch.cuda.empty_cache()
        st.sidebar.info(f"🎮 GPU Available: {device_name} ({device_count} device(s))")
        return 0  # Use GPU device 0
    else:
        st.sidebar.warning("⚠️ No GPU detected. Using CPU (slower inference)")
        return -1  # Use CPU

# Initialize GPU device
GPU_DEVICE = setup_gpu()

# Suppress warnings
import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="transformers")
warnings.filterwarnings("ignore", category=RuntimeWarning, module="seaborn")

# Set page config
st.set_page_config(
    page_title="CEO Sentiment Analysis Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .section-header {
        font-size: 1.8rem;
        font-weight: bold;
        color: #2c3e50;
        margin-top: 2rem;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
        margin-bottom: 1rem;
    }
    .analysis-result {
        background-color: #e8f4f8;
        padding: 1rem;
        border-radius: 0.5rem;
        margin-bottom: 1rem;
        border-left: 4px solid #17a2b8;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'df' not in st.session_state:
    st.session_state.df = None
if 'selected_df' not in st.session_state:
    st.session_state.selected_df = None
if 'analysis_done' not in st.session_state:
    st.session_state.analysis_done = False
if 'ai_client' not in st.session_state:
    st.session_state.ai_client = None

# Helper functions
def load_data(file_path):
    """Load the CEO sentiment dataset"""
    try:
        df = pd.read_csv(file_path)
        return df
    except Exception as e:
        st.error(f"Error loading data: {str(e)}")
        return None

def safe_text(x, max_chars=1000):
    """Return string limited to max_chars"""
    if pd.isna(x):
        return ""
    s = str(x)
    return s if len(s) <= max_chars else s[:max_chars]

def predict_emotion_batch(texts, batch_size=32):
    """Batch emotion prediction"""
    emotion_pipe = pipeline("text-classification",
                          model="SamLowe/roberta-base-go_emotions",
                          top_k=None,  # Updated from deprecated return_all_scores
                          device=GPU_DEVICE)

    labels = []
    scores = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        res_batch = emotion_pipe(batch)
        for res in res_batch:
            top = max(res, key=lambda x: x['score'])
            labels.append(top['label'].lower())
            scores.append(float(top['score']))
    return labels, scores

def predict_tone_batch(texts, batch_size=16):
    """Batch tone prediction using zero-shot"""
    zs_pipe = pipeline("zero-shot-classification",
                      model="facebook/bart-large-mnli",
                      device=GPU_DEVICE)

    candidate_tones = ['confident', 'cautious', 'defensive', 'visionary', 'optimistic', 'pessimistic']
    labels = []
    scores = []

    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        res_batch = zs_pipe(batch, candidate_tones)
        for res in res_batch:
            labels.append(res['labels'][0])
            scores.append(float(res['scores'][0]))
    return labels, scores

def analyze_single_post_with_ai(post_text, client):
    """Analyze single post text with DeepSeek AI - text only, no additional data"""

    prompt = f"""
You are an expert communication analyst and psychologist. Analyze this social media post and provide insights about its communication style, emotional tone, and potential impact.

Post Text:
"{post_text}"

Please provide:
1. Analysis of the communication style and tone
2. Key emotional elements and their potential effects
3. Overall assessment of the post's likely reception
4. Any notable rhetorical techniques or patterns

Keep your response professional, concise, and focused on the text itself. Do not reference any external data, stock performance, or contextual information beyond what's in the text.
"""

    try:
        completion = client.chat.completions.create(
            extra_headers={
                "HTTP-Referer": "https://vscode.dev",
                "X-Title": "CEO Sentiment Analysis",
            },
            model="deepseek/deepseek-chat-v3.1:free",
            messages=[{"role": "user", "content": prompt}]
        )
        return completion.choices[0].message.content
    except Exception as e:
        return f"Error in AI analysis: {str(e)}"

def analyze_post_with_ai(post_data, client):
    """Analyze individual post with DeepSeek AI"""
    text = post_data.get('Cleaned_Text', '')
    sentiment = post_data.get('HF_Sentiment_Label', 'N/A')
    emotion = post_data.get('Emotion_Dominant_Combined', 'N/A')
    tone = post_data.get('Tone_Label_ZS', 'N/A')
    pct_t1 = post_data.get('Pct_Change_T1', 'N/A')
    pct_t3 = post_data.get('Pct_Change_T3', 'N/A')
    pct_t5 = post_data.get('Pct_Change_T5', 'N/A')
    pct_t7 = post_data.get('Pct_Change_T7', 'N/A')

    prompt = f"""
You are an expert financial analyst and psychologist. Analyze this CEO social media post and provide a concise but insightful interpretation of its implications and market impacts.

Post Details:
- Text: {text}
- Sentiment: {sentiment}
- Emotion: {emotion}
- Tone: {tone}
- Stock Changes: 1-day: {pct_t1}%, 3-day: {pct_t3}%, 5-day: {pct_t5}%, 7-day: {pct_t7}%

Please provide:
1. Brief analysis of the communication style
2. Potential implications for investor psychology
3. Expected market impact based on the data
4. Key takeaways for stakeholders

Keep your response professional, concise, and focused on actionable insights.
"""

    try:
        completion = client.chat.completions.create(
            extra_headers={
                "HTTP-Referer": "https://vscode.dev",
                "X-Title": "CEO Sentiment Analysis",
            },
            model="deepseek/deepseek-chat-v3.1:free",
            messages=[{"role": "user", "content": prompt}]
        )
        return completion.choices[0].message.content
    except Exception as e:
        return f"Error in AI analysis: {str(e)}"

# Main app
def main():
    st.markdown('<div class="main-header">📊 CEO Sentiment Analysis Dashboard</div>', unsafe_allow_html=True)

    # Sidebar
    st.sidebar.title("🔧 Controls")

    # Data Loading Section - Auto-load existing dataset
    st.sidebar.header("📁 Dataset")
    dataset_path = "final_CEO_sentiment_dataset.csv"

    if st.sidebar.button("🔄 Load Dataset"):
        df = load_data(dataset_path)
        if df is not None:
            st.session_state.df = df
            st.sidebar.success(f"✅ Loaded {len(df)} posts from {dataset_path}")
        else:
            st.sidebar.error("❌ Failed to load dataset")

    # Show current dataset status
    if st.session_state.df is not None:
        st.sidebar.info(f"📊 {len(st.session_state.df)} posts loaded")
    else:
        st.sidebar.info("💡 Click 'Load Dataset' to start")

    # Post Selection Section
    st.sidebar.header("📝 Post Selection")
    if st.session_state.df is not None:
        df = st.session_state.df

        # Create post options for selection
        post_options = []
        for idx, row in df.iterrows():
            ceo = row.get('CEO_Name', 'Unknown')
            company = row.get('Company', 'Unknown')
            date = row.get('Post_Date', 'Unknown')
            headline = row.get('Post_Headline', 'No headline')[:50]
            post_options.append(f"{idx+1}. {ceo} ({company}) - {date}: {headline}...")

        selected_posts_indices = st.sidebar.multiselect(
            "Select posts to analyze:",
            options=list(range(len(df))),
            format_func=lambda x: post_options[x],
            default=[],
            help="Choose one or more posts from the dataset to run analysis on"
        )

        if selected_posts_indices:
            st.sidebar.success(f"📋 Selected {len(selected_posts_indices)} post(s)")
        else:
            st.sidebar.info("📋 No posts selected yet")
    else:
        selected_posts_indices = []
        st.sidebar.info("Load dataset first to select posts")

    # Analysis Configuration
    st.sidebar.header("⚙️ Analysis Configuration")
    run_analysis = st.sidebar.button("🚀 Run Analysis on Selected Posts", type="primary",
                                   disabled=len(selected_posts_indices) == 0)

    # AI Analysis Settings
    st.sidebar.header("🤖 AI Analysis")

    # Check for environment variable first (for production deployment)
    env_api_key = os.getenv(''
    '')

    if env_api_key:
        st.sidebar.info("✅ API key loaded from environment variable")
        openrouter_api_key = env_api_key
        api_key_source = "environment"
    else:
        st.sidebar.warning("⚠️ No API key found in environment. Please enter it below for local development.")
        openrouter_api_key = st.sidebar.text_input("OpenRouter API Key", type="password",
                                                 placeholder="sk-or-v1-...",
                                                 value="")  # No default key, user must provide
        api_key_source = "manual"

    enable_ai_analysis = st.sidebar.checkbox("Enable DeepSeek AI Analysis", value=True)  # Default enabled
    num_ai_posts = st.sidebar.slider("Number of posts for AI analysis", 1, 20, 5)

    if openrouter_api_key:
        try:
            client = OpenAI(
                base_url="https://openrouter.ai/api/v1",
                api_key=openrouter_api_key,
            )
            st.session_state.ai_client = client
            if api_key_source == "environment":
                st.sidebar.success("✅ AI client initialized (from environment)")
            else:
                st.sidebar.success("✅ AI client initialized")
        except Exception as e:
            st.sidebar.error(f"❌ AI client error: {str(e)}")
    else:
        st.sidebar.info("💡 Enter your OpenRouter API key to enable AI analysis")

    # Single Post Analysis Section
    st.sidebar.header("📝 Single Post Analysis")
    single_post_text = st.sidebar.text_area("Enter CEO post text:", height=100,
                                          placeholder="Paste or type a CEO social media post here...")

    analyze_single = st.sidebar.button("🔍 Analyze Single Post", type="secondary")

    # Single Post Analysis
    if analyze_single and single_post_text.strip():
        with st.spinner("🔄 Analyzing single post..."):
            st.markdown('<div class="section-header">📝 Single Post Analysis</div>', unsafe_allow_html=True)

            # Run technical analysis on single post
            sent_pipe = pipeline("text-classification",
                               model="yiyanghkust/finbert-tone",
                               device=GPU_DEVICE)

            sent_result = sent_pipe([single_post_text])[0]
            sentiment = sent_result['label'].lower()
            sentiment_score = sent_result['score']

            # Emotion analysis
            emotion_labels, emotion_scores = predict_emotion_batch([single_post_text])
            emotion = emotion_labels[0]
            emotion_score = emotion_scores[0]

            # NRC Emotions
            tx = NRCLex(single_post_text)
            raw = tx.raw_emotion_scores
            wcount = max(1, len(single_post_text.split()))
            nrc_emotions = {k: raw.get(k, 0) / wcount for k in ['anger','anticipation','disgust','fear','joy','sadness','surprise','trust']}

            # Tone analysis
            tone_labels, tone_scores = predict_tone_batch([single_post_text])
            tone = tone_labels[0]
            tone_score = tone_scores[0]

            # Display results
            col1, col2, col3 = st.columns(3)

            with col1:
                st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                st.subheader("📊 Sentiment")
                st.write(f"**{sentiment.title()}**")
                st.write(f"Confidence: {sentiment_score:.3f}")
                st.markdown('</div>', unsafe_allow_html=True)

            with col2:
                st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                st.subheader("😊 Emotion")
                st.write(f"**{emotion.title()}**")
                st.write(f"Confidence: {emotion_score:.3f}")
                st.markdown('</div>', unsafe_allow_html=True)

            with col3:
                st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                st.subheader("🎭 Tone")
                st.write(f"**{tone.title()}**")
                st.write(f"Confidence: {tone_score:.3f}")
                st.markdown('</div>', unsafe_allow_html=True)

            # AI Analysis for single post
            if enable_ai_analysis and st.session_state.ai_client:
                st.markdown('<div class="section-header">🤖 AI Analysis</div>', unsafe_allow_html=True)
                with st.spinner("🤖 Generating AI analysis..."):
                    try:
                        ai_analysis = analyze_single_post_with_ai(single_post_text, st.session_state.ai_client)
                    except Exception as e:
                        ai_analysis = f"Error in AI analysis: {str(e)}"
                    st.markdown('<div class="analysis-result">', unsafe_allow_html=True)
                    st.markdown("**DeepSeek AI Analysis:**")
                    st.write(ai_analysis)
                    st.markdown('</div>', unsafe_allow_html=True)
            elif enable_ai_analysis and not st.session_state.ai_client:
                st.warning("🤖 AI analysis enabled but no valid API key provided. Please enter your OpenRouter API key in the sidebar.")

    # Main content
    if st.session_state.df is None:
        st.info("👆 Please load the dataset using the sidebar to get started")
        return

    df = st.session_state.df

    # Dataset Overview
    st.markdown('<div class="section-header">📋 Dataset Overview</div>', unsafe_allow_html=True)

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Posts", len(df))
    with col2:
        st.metric("Unique CEOs", df['CEO_Name'].nunique() if 'CEO_Name' in df.columns else "N/A")
    with col3:
        st.metric("Companies", df['Company'].nunique() if 'Company' in df.columns else "N/A")
    with col4:
        avg_engagement = df['Engagement_Rate'].mean() if 'Engagement_Rate' in df.columns else 0
        st.metric("Avg Engagement", f"{avg_engagement:.1f}")

    # Data preview
    with st.expander("🔍 Data Preview", expanded=False):
        st.dataframe(df.head(10), width='stretch')

    # Selected Posts Overview
    if selected_posts_indices:
        st.markdown('<div class="section-header">📋 Selected Posts</div>', unsafe_allow_html=True)

        selected_df = df.iloc[selected_posts_indices].copy()

        col1, col2 = st.columns(2)
        with col1:
            st.metric("Selected Posts", len(selected_df))
        with col2:
            selected_ceos = selected_df['CEO_Name'].nunique() if 'CEO_Name' in selected_df.columns else 0
            st.metric("CEOs in Selection", selected_ceos)

        # Show selected posts
        with st.expander("📝 Selected Posts Details", expanded=False):
            for idx in selected_posts_indices:
                row = df.iloc[idx]
                st.markdown(f"**Post {idx+1}: {row.get('CEO_Name', 'Unknown')} ({row.get('Company', 'Unknown')})**")
                st.write(f"Date: {row.get('Post_Date', 'Unknown')}")
                st.write(f"Text: {row.get('Cleaned_Text', 'No text')[:200]}...")
                st.markdown("---")
    else:
        st.info("👆 Please select posts from the sidebar to run analysis")

    # Run Analysis
    if run_analysis and selected_posts_indices:
        with st.spinner("🔄 Running sentiment analysis pipeline on selected posts..."):
            progress_bar = st.progress(0)

            # Filter to selected posts
            selected_df = df.iloc[selected_posts_indices].copy()

            # Step 1: Sentiment Analysis
            progress_bar.progress(10)
            st.markdown('<div class="section-header">📊 Sentiment Analysis</div>', unsafe_allow_html=True)

            if 'HF_Sentiment_Label' not in selected_df.columns:
                st.info("Running sentiment analysis...")
                sent_pipe = pipeline("text-classification",
                                   model="yiyanghkust/finbert-tone",
                                   device=GPU_DEVICE)

                texts = selected_df['Cleaned_Text'].fillna("").astype(str).apply(lambda x: safe_text(x)).tolist()
                sent_results = sent_pipe(texts)

                selected_df['HF_Sentiment_Label'] = [r['label'].lower() for r in sent_results]
                selected_df['HF_Sentiment_Score'] = [r['score'] for r in sent_results]
                selected_df['HF_Sentiment_Num'] = selected_df['HF_Sentiment_Label'].map({'neutral': 0, 'positive': 1, 'negative': -1})

            # Step 2: Emotion Analysis
            progress_bar.progress(30)
            st.markdown('<div class="section-header">😊 Emotion Analysis</div>', unsafe_allow_html=True)

            if 'Emotion_Dominant_Combined' not in selected_df.columns:
                st.info("Running emotion analysis...")
                texts = selected_df['Cleaned_Text'].fillna("").astype(str).apply(lambda x: safe_text(x)).tolist()

                # HF Emotions
                emotion_labels, emotion_scores = predict_emotion_batch(texts)
                selected_df['Emotion_Label_HF'] = emotion_labels
                selected_df['Emotion_Score_HF'] = emotion_scores

                # NRC Emotions
                nrc_results = []
                for text in texts:
                    tx = NRCLex(str(text))
                    raw = tx.raw_emotion_scores
                    wcount = max(1, len(str(text).split()))
                    nrc_results.append({k: raw.get(k, 0) / wcount for k in ['anger','anticipation','disgust','fear','joy','sadness','surprise','trust']})

                nrc_df = pd.DataFrame(nrc_results)
                nrc_df.columns = ["NRC_"+c for c in nrc_df.columns]
                selected_df = pd.concat([selected_df.reset_index(drop=True), nrc_df], axis=1)

                # Combined emotions
                emotion_to_polarity = {
                    'joy':'positive', 'optimism':'positive', 'excitement':'positive', 'gratitude':'positive',
                    'admiration':'positive', 'amusement':'positive', 'love':'positive', 'pride':'positive',
                    'relief':'positive', 'approval':'positive', 'caring':'positive',
                    'surprise':'neutral', 'neutral':'neutral', 'confusion':'neutral', 'curiosity':'neutral',
                    'realization':'neutral', 'nervousness':'neutral',
                    'sadness':'negative', 'anger':'negative', 'fear':'negative', 'disgust':'negative',
                    'annoyance':'negative', 'disappointment':'negative', 'disapproval':'negative',
                    'embarrassment':'negative', 'grief':'negative', 'remorse':'negative'
                }

                selected_df['Emotion_Polarity_HF'] = selected_df['Emotion_Label_HF'].map(lambda x: emotion_to_polarity.get(x, 'neutral'))

                nrc_cols = [c for c in selected_df.columns if c.startswith("NRC_")]
                def dominant_nrc_emotion(row):
                    if not nrc_cols:
                        return None
                    vals = row[nrc_cols].astype(float)
                    emo = vals.idxmax()
                    return emo.replace("NRC_","")

                selected_df['Emotion_Dominant_NRC'] = selected_df.apply(dominant_nrc_emotion, axis=1)

                def combined_dominant_emotion(row):
                    hf = row.get('Emotion_Label_HF','')
                    nrc = row.get('Emotion_Dominant_NRC','')
                    if hf and hf != 'neutral':
                        return hf
                    return nrc if nrc else hf

                selected_df['Emotion_Dominant_Combined'] = selected_df.apply(combined_dominant_emotion, axis=1)
                selected_df['Emotion_Polarity_Combined_Num'] = selected_df['Emotion_Dominant_Combined'].map(lambda x: emotion_to_polarity.get(x, 'neutral')).map({'positive':1,'neutral':0,'negative':-1})

            # Step 3: Tone Analysis
            progress_bar.progress(60)
            st.markdown('<div class="section-header">🎭 Tone Analysis</div>', unsafe_allow_html=True)

            if 'Tone_Label_ZS' not in selected_df.columns:
                st.info("Running tone analysis...")
                texts = selected_df['Cleaned_Text'].fillna("").astype(str).apply(lambda x: safe_text(x)).tolist()
                tone_labels, tone_scores = predict_tone_batch(texts)
                selected_df['Tone_Label_ZS'] = tone_labels
                selected_df['Tone_Score_ZS'] = tone_scores

            # Update session state with analyzed selected posts
            st.session_state.selected_df = selected_df
            st.session_state.analysis_done = True
            progress_bar.progress(100)
            st.success("✅ Analysis completed on selected posts!")

            # AI Analysis if enabled
            if enable_ai_analysis and st.session_state.ai_client:
                progress_bar.progress(0)
                st.markdown('<div class="section-header">🤖 AI-Powered Analysis</div>', unsafe_allow_html=True)
                st.info("🤖 Running AI analysis on selected posts...")

                ai_analyses = []
                for i, (idx, post_data) in enumerate(selected_df.iterrows()):
                    original_idx = selected_posts_indices[i]
                    row = df.iloc[original_idx]
                    ceo = row.get('CEO_Name', 'Unknown')
                    headline = row.get('Post_Headline', 'No headline')[:50]

                    try:
                        analysis = analyze_post_with_ai(post_data, st.session_state.ai_client)
                    except Exception as e:
                        analysis = f"Error in AI analysis: {str(e)}"
                    ai_analyses.append(analysis)

                    progress_bar.progress((i+1)/len(selected_df))

                selected_df['AI_Analysis'] = ai_analyses
                st.session_state.selected_df = selected_df
                st.success("✅ AI analysis completed!")

    # Display Results
    if st.session_state.analysis_done and 'selected_df' in st.session_state:
        selected_df = st.session_state.selected_df

        # Summary Metrics
        st.markdown('<div class="section-header">📈 Analysis Summary</div>', unsafe_allow_html=True)

        col1, col2, col3 = st.columns(3)

        with col1:
            sentiment_counts = selected_df['HF_Sentiment_Label'].value_counts()
            st.subheader("Sentiment Distribution")
            for sent, count in sentiment_counts.items():
                st.write(f"{sent.title()}: {count} ({count/len(selected_df)*100:.1f}%)")

        with col2:
            emotion_counts = selected_df['Emotion_Dominant_Combined'].value_counts().head(5)
            st.subheader("Top Emotions")
            for emo, count in emotion_counts.items():
                st.write(f"{emo.title()}: {count}")

        with col3:
            tone_counts = selected_df['Tone_Label_ZS'].value_counts().head(5)
            st.subheader("Top Tones")
            for tone, count in tone_counts.items():
                st.write(f"{tone.title()}: {count}")

        # Visualizations
        st.markdown('<div class="section-header">📊 Visualizations</div>', unsafe_allow_html=True)

        tab1, tab2, tab3, tab4 = st.tabs(["Sentiment", "Emotions", "Tones", "Correlations"])

        with tab1:
            fig, ax = plt.subplots(figsize=(8, 5))
            sns.countplot(x='HF_Sentiment_Label', data=selected_df, ax=ax, order=['negative','neutral','positive'])
            ax.set_title("Sentiment Distribution (Selected Posts)")
            st.pyplot(fig)

        with tab2:
            fig, ax = plt.subplots(figsize=(10, 6))
            emotion_counts = selected_df['Emotion_Dominant_Combined'].value_counts().head(10)
            sns.barplot(x=emotion_counts.values, y=emotion_counts.index, ax=ax)
            ax.set_title("Top Emotions Distribution (Selected Posts)")
            st.pyplot(fig)

        with tab3:
            fig, ax = plt.subplots(figsize=(10, 6))
            tone_counts = selected_df['Tone_Label_ZS'].value_counts()
            sns.barplot(x=tone_counts.values, y=tone_counts.index, ax=ax)
            ax.set_title("Tone Distribution (Selected Posts)")
            st.pyplot(fig)

        with tab4:
            corr_cols = ['HF_Sentiment_Num', 'Emotion_Polarity_Combined_Num']
            horizons = ['Pct_Change_T1', 'Pct_Change_T3', 'Pct_Change_T5', 'Pct_Change_T7']
            corr_cols.extend([h for h in horizons if h in selected_df.columns])

            if len(corr_cols) > 1:
                corr_df = selected_df[corr_cols].apply(pd.to_numeric, errors='coerce')
                fig, ax = plt.subplots(figsize=(10, 8))
                sns.heatmap(corr_df.corr(), annot=True, cmap='coolwarm', center=0, fmt=".2f", ax=ax)
                ax.set_title("Correlation Matrix (Selected Posts)")
                st.pyplot(fig)

        # Stock Performance Analysis
        st.markdown('<div class="section-header">💰 Stock Performance Analysis</div>', unsafe_allow_html=True)

        horizons = ['Pct_Change_T1', 'Pct_Change_T3', 'Pct_Change_T5', 'Pct_Change_T7']
        available_horizons = [h for h in horizons if h in selected_df.columns]

        if available_horizons:
            col1, col2 = st.columns(2)

            with col1:
                st.subheader("Average Returns by Sentiment")
                sentiment_perf = selected_df.groupby('HF_Sentiment_Label')[available_horizons].mean()
                st.dataframe(sentiment_perf.style.format("{:.2f}%"))

            with col2:
                st.subheader("Average Returns by Tone")
                tone_perf = selected_df.groupby('Tone_Label_ZS')[available_horizons].mean()
                st.dataframe(tone_perf.style.format("{:.2f}%"))

        # Detailed Results Table
        st.markdown('<div class="section-header">📋 Detailed Results</div>', unsafe_allow_html=True)

        # Show results for each selected post
        for i, (idx, row) in enumerate(selected_df.iterrows()):
            original_idx = selected_posts_indices[i]
            with st.expander(f"📝 Post {original_idx+1}: {row.get('CEO_Name', 'Unknown')} - {row.get('Post_Date', 'Unknown')}", expanded=False):
                col1, col2, col3 = st.columns(3)

                with col1:
                    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                    st.subheader("📊 Sentiment")
                    sentiment = row.get('HF_Sentiment_Label', 'N/A')
                    score = row.get('HF_Sentiment_Score', 0)
                    st.write(f"**{sentiment.title()}**")
                    st.write(f"Confidence: {score:.3f}")
                    st.markdown('</div>', unsafe_allow_html=True)

                with col2:
                    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                    st.subheader("😊 Emotion")
                    emotion = row.get('Emotion_Dominant_Combined', 'N/A')
                    emo_score = row.get('Emotion_Score_HF', 0)
                    st.write(f"**{emotion.title()}**")
                    st.write(f"Confidence: {emo_score:.3f}")
                    st.markdown('</div>', unsafe_allow_html=True)

                with col3:
                    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                    st.subheader("🎭 Tone")
                    tone = row.get('Tone_Label_ZS', 'N/A')
                    tone_score = row.get('Tone_Score_ZS', 0)
                    st.write(f"**{tone.title()}**")
                    st.write(f"Confidence: {tone_score:.3f}")
                    st.markdown('</div>', unsafe_allow_html=True)

                # Show text and stock changes
                st.subheader("Post Text")
                st.write(row.get('Cleaned_Text', 'No text available'))

                if any(h in row.index for h in horizons):
                    st.subheader("Stock Performance")
                    stock_cols = [h for h in horizons if h in row.index]
                    stock_data = {h: row.get(h, 'N/A') for h in stock_cols}
                    st.json(stock_data)

                # AI Analysis if available
                if 'AI_Analysis' in row.index and pd.notna(row.get('AI_Analysis')):
                    st.subheader("🤖 AI Analysis")
                    st.markdown('<div class="analysis-result">', unsafe_allow_html=True)
                    st.write(row['AI_Analysis'])
                    st.markdown('</div>', unsafe_allow_html=True)

        # Export Results
        st.markdown('<div class="section-header">💾 Export Results</div>', unsafe_allow_html=True)

        if st.button("📥 Download Analyzed Selected Posts"):
            csv = selected_df.to_csv(index=False)
            st.download_button(
                label="Download CSV",
                data=csv,
                file_name="ceo_sentiment_analysis_selected_posts.csv",
                mime="text/csv"
            )

if __name__ == "__main__":
    main()