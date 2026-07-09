import os
import streamlit as st

# Page configuration MUST be the first Streamlit command
st.set_page_config(
    page_title="Video Verification - AI Deepfake & Fake News System",
    page_icon="🎥",
    layout="wide",
    initial_sidebar_state="expanded"
)

import pandas as pd
import tempfile
import plotly.graph_objects as go
import plotly.express as px
from utils.video_utils import predict_video_authenticity



# Inject custom CSS stylesheet
if os.path.exists("assets/styles.css"):
    with open("assets/styles.css") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# Helper function to create gauge charts
def create_confidence_gauge(val, title, color):
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=val * 100,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': title, 'font': {'size': 18, 'color': '#f8fafc'}},
        number={'font': {'size': 40, 'color': '#f8fafc'}, 'suffix': '%'},
        gauge={
            'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "#475569"},
            'bar': {'color': color},
            'bgcolor': "rgba(255,255,255,0.05)",
            'borderwidth': 2,
            'bordercolor': "rgba(255,255,255,0.1)",
            'steps': [
                {'range': [0, 40], 'color': 'rgba(16, 185, 129, 0.1)'},
                {'range': [40, 70], 'color': 'rgba(245, 158, 11, 0.1)'},
                {'range': [70, 100], 'color': 'rgba(239, 68, 68, 0.1)'}
            ]
        }
    ))
    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font={'color': "#f8fafc", 'family': "Outfit"},
        width=300,
        height=220,
        margin=dict(l=20, r=20, t=40, b=20)
    )
    return fig

# Title Block
st.markdown('<h1 class="gradient-text">🎥 Video Deepfake & Integrity Verification</h1>', unsafe_allow_html=True)
st.markdown("<p style='color:#94a3b8; font-size:16px;'>Analyze video tracks for face swaps, compression manipulation, spatial inconsistencies, and temporal jitter patterns.</p>", unsafe_allow_html=True)

# Initialize session history
if 'video_history' not in st.session_state:
    st.session_state['video_history'] = []

# Upload Area
st.markdown('<div class="glass-card">', unsafe_allow_html=True)
uploaded_video = st.file_uploader("Upload Video File (MP4, AVI, MOV)", type=["mp4", "avi", "mov"])
st.markdown('</div>', unsafe_allow_html=True)

# Analysis execution
if uploaded_video is not None:
    # Save uploaded file to temp path for opencv stream reading
    temp_dir = tempfile.gettempdir()
    temp_video_path = os.path.join(temp_dir, uploaded_video.name)
    
    with open(temp_video_path, "wb") as f:
        f.write(uploaded_video.read())
        
    with st.spinner("Extracting timeline frames and verifying facial kinetics..."):
        results = predict_video_authenticity(temp_video_path)
        
        is_fake = "Deepfake" in results["prediction"]
        verdict_color = "#ef4444" if is_fake else "#10b981"
        verdict_risk = "High Risk" if is_fake else "Low Risk"
        
        # Save to history log
        analysis_record = {
            "filename": uploaded_video.name,
            "prediction": results["prediction"],
            "confidence": results["confidence"],
            "risk_level": verdict_risk,
            "timestamp": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        st.session_state['video_history'].append(analysis_record)
        
        # Save cache for PDF report
        st.session_state['last_analysis_type'] = "Video"
        st.session_state['last_video_result'] = {
            "filename": uploaded_video.name,
            "prediction": results["prediction"],
            "confidence": results["confidence"],
            "risk_level": verdict_risk,
            "color": verdict_color,
            "reasons": results["reasons"],
            "metrics": results["metrics"],
            "timeline": results["timeline"]
        }

    # Presentation Layout
    col_play, col_gauge = st.columns([1, 1])
    
    with col_play:
        st.markdown('<div class="glass-card" style="height: 380px; display: flex; flex-direction: column; justify-content: center;">', unsafe_allow_html=True)
        st.write("**Video Player**")
        st.video(temp_video_path)
        st.markdown('</div>', unsafe_allow_html=True)
        
    with col_gauge:
        st.markdown('<div class="glass-card" style="height: 380px;">', unsafe_allow_html=True)
        st.write("**Authenticity Verdict**")
        
        col_g1, col_g2 = st.columns([1.2, 1])
        with col_g1:
            gauge_fig = create_confidence_gauge(results["confidence"], "Analysis Match", verdict_color)
            st.plotly_chart(gauge_fig, use_container_width=True)
        with col_g2:
            st.markdown(f"<h3 style='margin-top:20px;'>Verdict:<br><span style='color:{verdict_color};'>{results['prediction']}</span></h3>", unsafe_allow_html=True)
            st.markdown(f"<h5>Risk Level: <span class='badge-{'safe' if verdict_risk=='Low Risk' else 'danger'}'>{verdict_risk}</span></h5>", unsafe_allow_html=True)
            st.write(f"Temporal classification shows a **{results['confidence']*100:.1f}%** alignment with simulated **{results['prediction'].lower()}** markers.")
            
        st.markdown('</div>', unsafe_allow_html=True)
        
    # Temporal Timeline Plotly Chart
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.subheader("📈 Temporal Jitter Timeline & Anomaly Flags")
    st.markdown("<p style='color:#94a3b8;'>Graph representing frame-to-frame pixel correlation values. Significant spikes correspond to transition anomalies, copy-paste stitching, or face rendering drops.</p>", unsafe_allow_html=True)
    
    df_timeline = pd.DataFrame(results["timeline"])
    
    line_fig = px.line(
        df_timeline, 
        x='timestamp_sec', 
        y='anomaly_metric', 
        labels={'timestamp_sec': 'Timestamp (seconds)', 'anomaly_metric': 'Temporal Jitter Value'},
        color_discrete_sequence=['#818cf8']
    )
    # Add markers for suspicious timestamps
    df_suspicious = df_timeline[df_timeline['suspicious'] == True]
    if not df_suspicious.empty:
        line_fig.add_trace(go.Scatter(
            x=df_suspicious['timestamp_sec'],
            y=df_suspicious['anomaly_metric'],
            mode='markers',
            name='Suspicious Anomaly',
            marker=dict(color='#ef4444', size=10, symbol='x')
        ))
        
    line_fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font={'color': "#f8fafc", 'family': "Outfit"},
        height=250,
        margin=dict(l=20, r=20, t=10, b=10)
    )
    st.plotly_chart(line_fig, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)
    
    # Frame Thumbnails Timeline
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.subheader("🖼️ Frame-by-Frame Timeline Previews")
    st.markdown("<p style='color:#94a3b8;'>Extracted frame snapshots. Frames with red boxes indicates identified facial tracking boundaries or compression spikes.</p>", unsafe_allow_html=True)
    
    # Create columns to display frames horizontally
    n_frames = len(results["frames"])
    if n_frames > 0:
        # Show in rows of 5
        cols_per_row = 5
        for row_idx in range(0, n_frames, cols_per_row):
            subset_frames = results["frames"][row_idx : row_idx + cols_per_row]
            subset_times = results["timestamps"][row_idx : row_idx + cols_per_row]
            subset_timeline = results["timeline"][row_idx : row_idx + cols_per_row]
            
            cols = st.columns(cols_per_row)
            for idx, (frame, time, info) in enumerate(zip(subset_frames, subset_times, subset_timeline)):
                with cols[idx]:
                    border_style = "border: 2px solid #ef4444; padding:2px; border-radius:4px;" if info["suspicious"] else "border:1px solid rgba(255,255,255,0.1);"
                    st.markdown(f'<div style="{border_style}">', unsafe_allow_html=True)
                    st.image(frame, use_container_width=True)
                    st.markdown('</div>', unsafe_allow_html=True)
                    st.markdown(f"<p style='text-align:center; font-size:12px; margin-top:2px;'>{time:.2f}s {'🔴' if info['suspicious'] else '🟢'}</p>", unsafe_allow_html=True)
    else:
        st.write("No frames extracted.")
        
    st.markdown('</div>', unsafe_allow_html=True)
    
    # Diagnostics & Explainable AI
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.subheader("🔍 Diagnostics & Explainable AI (XAI)")
    
    col_x1, col_x2 = st.columns(2)
    with col_x1:
        st.markdown("#### Analysis Reasoning Details")
        for reason in results["reasons"]:
            st.markdown(f"- 🔴 {reason}")
            
    with col_x2:
        st.markdown("#### Biometric Metrics")
        metrics = results["metrics"]
        st.write(f"- Total Frames Analyzed: `{metrics['total_frames_checked']}`")
        st.write(f"- Faces Tracked in Clip: `{metrics['faces_detected_in_sequence']}`")
        st.write(f"- Simulated Eye Blink Rate: `{metrics['blink_frequency']}`")
        st.write(f"- Average Temporal Jitter: `{metrics['temporal_jitter_mean']:.4f}`")
        
    # Anomaly Log Table
    with st.expander("View Full Anomaly Timeline Log"):
        df_log = pd.DataFrame(results["timeline"])
        df_log.columns = ["Timestamp (Sec)", "Suspicious Action", "Anomaly Jitter Value", "Details"]
        st.dataframe(df_log, use_container_width=True)
        
    st.markdown('</div>', unsafe_allow_html=True)
    
    # Clean up temp file
    try:
        os.remove(temp_video_path)
    except Exception:
        pass
        
    # Quick link to report generation
    st.markdown(
        '<div style="text-align: center; margin-top:20px;">'
        '<a href="/Verification_Report" target="_self"><button style="background: linear-gradient(135deg, #c084fc 0%, #6366f1 100%); color:white; border:none; padding:10px 20px; border-radius:8px; font-weight:600; cursor:pointer;">Generate Verification Report 📄</button></a>'
        '</div>', 
        unsafe_allow_html=True
    )
