import os
import streamlit as st

# Page configuration MUST be the first Streamlit command
st.set_page_config(
    page_title="Analytics Dashboard - AI Deepfake & Fake News System",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go



# Inject custom CSS stylesheet
if os.path.exists("assets/styles.css"):
    with open("assets/styles.css") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# Title Block
st.markdown('<h1 class="gradient-text">📊 System Analytics & Insights</h1>', unsafe_allow_html=True)
st.markdown("<p style='color:#94a3b8; font-size:16px;'>Explore real-time data insights, historical authenticity distributions, scan averages, and verification type shares.</p>", unsafe_allow_html=True)

# Helper function to generate mock historical data if history is empty
def initialize_mock_history():
    dates = pd.date_range(end=pd.Timestamp.now(), periods=12, freq='D')
    
    mock_scans = [
        {"type": "News", "title": "Interest rate hike by central bank", "prediction": "Real News", "score": 95, "date": dates[0].strftime("%Y-%m-%d %H:%M")},
        {"type": "Image", "title": "politician_handshake.jpg", "prediction": "Likely Deepfake / Manipulated", "score": 18, "date": dates[1].strftime("%Y-%m-%d %H:%M")},
        {"type": "News", "title": "Secret base under desert discovery", "prediction": "Likely Fake News", "score": 24, "date": dates[2].strftime("%Y-%m-%d %H:%M")},
        {"type": "Video", "title": "tech_ceo_interview.mp4", "prediction": "Likely Real Video", "score": 88, "date": dates[3].strftime("%Y-%m-%d %H:%M")},
        {"type": "Image", "title": "space_station_leak.png", "prediction": "Likely Original", "score": 92, "date": dates[4].strftime("%Y-%m-%d %H:%M")},
        {"type": "News", "title": "10 tricks to melt fat overnight", "prediction": "Clickbait", "score": 45, "date": dates[5].strftime("%Y-%m-%d %H:%M")},
        {"type": "Video", "title": "celebrity_deepfake_ad.mov", "prediction": "Likely Deepfake / Manipulated", "score": 12, "date": dates[6].strftime("%Y-%m-%d %H:%M")},
        {"type": "News", "title": "Introverts hold text conference", "prediction": "Satire", "score": 62, "date": dates[7].strftime("%Y-%m-%d %H:%M")},
        {"type": "Image", "title": "viral_meme_leak.jpg", "prediction": "Likely Original", "score": 85, "date": dates[8].strftime("%Y-%m-%d %H:%M")},
        {"type": "Video", "title": "news_anchor_bulletin.mp4", "prediction": "Likely Real Video", "score": 94, "date": dates[9].strftime("%Y-%m-%d %H:%M")},
        {"type": "News", "title": "New deep-sea earthquake sensors", "prediction": "Real News", "score": 97, "date": dates[10].strftime("%Y-%m-%d %H:%M")},
        {"type": "Image", "title": "ufo_over_city.png", "prediction": "Likely Deepfake / Manipulated", "score": 21, "date": dates[11].strftime("%Y-%m-%d %H:%M")}
    ]
    return mock_scans

# Initialize session history
if 'global_history' not in st.session_state or not st.session_state['global_history']:
    st.session_state['global_history'] = initialize_mock_history()

# Combine local session checks from other tabs
# (Add current news/image/video updates to global log if they aren't there)
current_local_scans = []
if 'news_history' in st.session_state:
    for scan in st.session_state['news_history']:
        # Avoid double-adding
        if not any(s['title'] == scan['headline'] for s in st.session_state['global_history']):
            current_local_scans.append({
                "type": "News",
                "title": scan['headline'],
                "prediction": scan['prediction'],
                "score": int(scan['confidence'] * 100) if "Real" in scan['prediction'] else int((1.0 - scan['confidence']) * 100),
                "date": scan['timestamp']
            })
            
if 'image_history' in st.session_state:
    for scan in st.session_state['image_history']:
        if not any(s['title'] == scan['filename'] for s in st.session_state['global_history']):
            current_local_scans.append({
                "type": "Image",
                "title": scan['filename'],
                "prediction": scan['prediction'],
                "score": int(scan['confidence'] * 100) if "Original" in scan['prediction'] else int((1.0 - scan['confidence']) * 100),
                "date": scan['timestamp']
            })

if 'video_history' in st.session_state:
    for scan in st.session_state['video_history']:
        if not any(s['title'] == scan['filename'] for s in st.session_state['global_history']):
            current_local_scans.append({
                "type": "Video",
                "title": scan['filename'],
                "prediction": scan['prediction'],
                "score": int(scan['confidence'] * 100) if "Real" in scan['prediction'] else int((1.0 - scan['confidence']) * 100),
                "date": scan['timestamp']
            })
            
if current_local_scans:
    st.session_state['global_history'].extend(current_local_scans)

# Load into dataframe
df = pd.DataFrame(st.session_state['global_history'])

# -----------------
# 1. Metric Row Display
# -----------------
total_scans = len(df)
avg_score = int(df['score'].mean())

# Calculate risk metrics
manipulated_count = len(df[df['prediction'].str.contains("Fake|Manipulated|Clickbait", case=False)])
safety_ratio = int((total_scans - manipulated_count) / total_scans * 100) if total_scans > 0 else 100

st.markdown('<div style="margin-bottom: 20px;">', unsafe_allow_html=True)
col_m1, col_m2, col_m3, col_m4 = st.columns(4)

with col_m1:
    st.markdown(
        f'<div class="glass-card" style="text-align: center; border-bottom: 4px solid #818cf8;">'
        f'<p style="color:#94a3b8; font-size:14px; margin-bottom:4px;">TOTAL ANALYSES</p>'
        f'<h2 style="font-size:36px; font-weight:700; margin:0; color:#f8fafc;">{total_scans}</h2>'
        f'</div>',
        unsafe_allow_html=True
    )
with col_m2:
    st.markdown(
        f'<div class="glass-card" style="text-align: center; border-bottom: 4px solid #10b981;">'
        f'<p style="color:#94a3b8; font-size:14px; margin-bottom:4px;">AVERAGE TRUST SCORE</p>'
        f'<h2 style="font-size:36px; font-weight:700; margin:0; color:#10b981;">{avg_score}/100</h2>'
        f'</div>',
        unsafe_allow_html=True
    )
with col_m3:
    st.markdown(
        f'<div class="glass-card" style="text-align: center; border-bottom: 4px solid #ef4444;">'
        f'<p style="color:#94a3b8; font-size:14px; margin-bottom:4px;">FORGERIES FLAGGED</p>'
        f'<h2 style="font-size:36px; font-weight:700; margin:0; color:#ef4444;">{manipulated_count}</h2>'
        f'</div>',
        unsafe_allow_html=True
    )
with col_m4:
    color_ratio = "#10b981" if safety_ratio > 70 else "#f59e0b" if safety_ratio > 40 else "#ef4444"
    st.markdown(
        f'<div class="glass-card" style="text-align: center; border-bottom: 4px solid {color_ratio};">'
        f'<p style="color:#94a3b8; font-size:14px; margin-bottom:4px;">CONTENT INTEGRITY RATIO</p>'
        f'<h2 style="font-size:36px; font-weight:700; margin:0; color:{color_ratio};">{safety_ratio}% Safe</h2>'
        f'</div>',
        unsafe_allow_html=True
    )
st.markdown('</div>', unsafe_allow_html=True)

# -----------------
# 2. Charts Section
# -----------------
col_c1, col_c2 = st.columns(2)

with col_c1:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.subheader("Verification Scope Ratio")
    st.markdown("<p style='color:#94a3b8;'>Breakdown of analyzed media streams (News vs Image vs Video):</p>", unsafe_allow_html=True)
    
    type_counts = df['type'].value_counts().reset_index()
    type_counts.columns = ['Media Type', 'Scan Count']
    
    pie_fig = px.pie(
        type_counts, 
        names='Media Type', 
        values='Scan Count',
        color='Media Type',
        color_discrete_map={'News': '#818cf8', 'Image': '#c084fc', 'Video': '#f472b6'}
    )
    pie_fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font={'color': "#f8fafc", 'family': "Outfit"},
        margin=dict(l=20, r=20, t=10, b=20),
        height=280
    )
    st.plotly_chart(pie_fig, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

with col_c2:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.subheader("Classification Outcome Statistics")
    st.markdown("<p style='color:#94a3b8;'>Verification verdict categories mapped from history records:</p>", unsafe_allow_html=True)
    
    pred_counts = df['prediction'].value_counts().reset_index()
    pred_counts.columns = ['Verdict', 'Total Detected']
    
    # Map color codes for bars
    bar_fig = px.bar(
        pred_counts, 
        x='Total Detected', 
        y='Verdict', 
        orientation='h',
        color='Verdict',
        color_discrete_map={
            "Real News": "#10b981", 
            "Likely Original": "#059669",
            "Likely Real Video": "#34d399",
            "Likely Fake News": "#ef4444", 
            "Likely Deepfake / Manipulated": "#dc2626", 
            "Satire": "#f59e0b", 
            "Clickbait": "#fbbf24"
        }
    )
    bar_fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font={'color': "#f8fafc", 'family': "Outfit"},
        margin=dict(l=20, r=20, t=10, b=20),
        height=280,
        yaxis={'title': None},
        xaxis={'title': "Frequency Count"},
        showlegend=False
    )
    st.plotly_chart(bar_fig, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

# Historical score trend line chart
st.markdown('<div class="glass-card">', unsafe_allow_html=True)
st.subheader("📈 Trust Score Verification Trend")
st.markdown("<p style='color:#94a3b8;'>Daily average trust scores tracking temporal fluctuation profiles over time.</p>", unsafe_allow_html=True)

# Parse date sorting
df['date_parsed'] = pd.to_datetime(df['date'])
df_sorted = df.sort_values(by='date_parsed')
df_grouped = df_sorted.groupby(df_sorted['date_parsed'].dt.date)['score'].mean().reset_index()
df_grouped.columns = ['Date', 'Average Trust Score']

line_fig = px.line(
    df_grouped, 
    x='Date', 
    y='Average Trust Score',
    markers=True,
    color_discrete_sequence=['#818cf8']
)
line_fig.update_layout(
    paper_bgcolor='rgba(0,0,0,0)',
    plot_bgcolor='rgba(0,0,0,0)',
    font={'color': "#f8fafc", 'family': "Outfit"},
    height=250,
    yaxis={'range': [0, 100]},
    margin=dict(l=20, r=20, t=10, b=20)
)
st.plotly_chart(line_fig, use_container_width=True)
st.markdown('</div>', unsafe_allow_html=True)

# Historical Verification Log Dataframe
st.markdown('<div class="glass-card">', unsafe_allow_html=True)
st.subheader("📋 Comprehensive Forensic Audit Database")
st.dataframe(
    df[['date', 'type', 'title', 'prediction', 'score']].sort_values(by='date', ascending=False),
    use_container_width=True
)
st.markdown('</div>', unsafe_allow_html=True)
