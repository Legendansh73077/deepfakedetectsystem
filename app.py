import os
import sys
import streamlit as st
import psutil
import pandas as pd

# Page Configuration
st.set_page_config(
    page_title="AI Fake News & Deepfake Verification Portal",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Inject custom CSS styles
if os.path.exists("assets/styles.css"):
    with open("assets/styles.css") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# -----------------
# 1. First-Run Auto-Training Pipeline (Runs Silently)
# -----------------
def auto_compile_models():
    model_paths = [
        "models/news_model.pkl",
        "models/image_model.pth",
        "models/video_model.pth"
    ]
    missing = any(not os.path.exists(p) for p in model_paths)
    if missing:
        try:
            sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), 'models')))
            import train_models
            train_models.run_all_training()
        except Exception:
            pass

auto_compile_models()

# -----------------
# 2. Portal Landing Page
# -----------------
st.markdown('<div style="display: flex; align-items: center; gap: 12px; margin-bottom:10px;">', unsafe_allow_html=True)
st.markdown('<h1 class="gradient-text" style="margin:0;">🛡️ Forensic Verification Center</h1>', unsafe_allow_html=True)
st.markdown('<span class="pulse-dot"></span> <span style="font-size:14px; color:#10b981; font-weight:500;">System Active</span>', unsafe_allow_html=True)
st.markdown('</div>', unsafe_allow_html=True)

st.markdown("<p style='color:#94a3b8; font-size:16px;'>Welcome to the unified forensic analysis portal. Select an analysis scope below to begin verifying content integrity.</p>", unsafe_allow_html=True)

# Display Portal Preview Image
if os.path.exists("assets/dashboard_preview.png"):
    st.image("assets/dashboard_preview.png", use_container_width=True)

# Main Navigation Columns (CTA Cards)
col_nav1, col_nav2, col_nav3 = st.columns(3)

with col_nav1:
    st.markdown('<div class="glass-card" style="height:320px; display:flex; flex-direction:column; justify-content:space-between;">', unsafe_allow_html=True)
    st.markdown("<h3>📰 News & NLP Check</h3>", unsafe_allow_html=True)
    st.write("Extract texts from TXT, PDF, or Word files. Run Named Entity Recognition, check sentiment subjectivity, and detect clickbait or fake news styles.")
    st.markdown(
        '<div style="text-align: center; margin-top:10px;">'
        '<a href="/News_Verification" target="_self"><button style="background: linear-gradient(135deg, #6366f1 0%, #4f46e5 100%); color:white; border:none; padding:10px 20px; border-radius:8px; font-weight:600; cursor:pointer; width:100%;">Open NLP Scope</button></a>'
        '</div>', 
        unsafe_allow_html=True
    )
    st.markdown('</div>', unsafe_allow_html=True)

with col_nav2:
    st.markdown('<div class="glass-card" style="height:320px; display:flex; flex-direction:column; justify-content:space-between;">', unsafe_allow_html=True)
    st.markdown("<h3>🖼️ Image Forensics</h3>", unsafe_allow_html=True)
    st.write("Upload PNG/JPEG images. Compute Error Level Analysis (ELA) heatmaps to isolate copy-paste forgery, extract camera EXIF metadata, and perform CNN checks.")
    st.markdown(
        '<div style="text-align: center; margin-top:10px;">'
        '<a href="/Image_Verification" target="_self"><button style="background: linear-gradient(135deg, #a855f7 0%, #7c3aed 100%); color:white; border:none; padding:10px 20px; border-radius:8px; font-weight:600; cursor:pointer; width:100%;">Open Image Scope</button></a>'
        '</div>', 
        unsafe_allow_html=True
    )
    st.markdown('</div>', unsafe_allow_html=True)

with col_nav3:
    st.markdown('<div class="glass-card" style="height:320px; display:flex; flex-direction:column; justify-content:space-between;">', unsafe_allow_html=True)
    st.markdown("<h3>🎥 Video Forensics</h3>", unsafe_allow_html=True)
    st.write("Upload video clips. Slice frame timelines automatically to detect facial landmark alignments, eye-blink frequencies, and temporal jitter inconsistency maps.")
    st.markdown(
        '<div style="text-align: center; margin-top:10px;">'
        '<a href="/Video_Verification" target="_self"><button style="background: linear-gradient(135deg, #ec4899 0%, #db2777 100%); color:white; border:none; padding:10px 20px; border-radius:8px; font-weight:600; cursor:pointer; width:100%;">Open Video Scope</button></a>'
        '</div>', 
        unsafe_allow_html=True
    )
    st.markdown('</div>', unsafe_allow_html=True)

# System Diagnostics section
st.markdown("### ⚙️ Server Diagnostics & Integrity Logs")
col_s1, col_s2 = st.columns([2, 1])

with col_s1:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.subheader("Hardware & Process Statistics")
    
    cpu_percent = psutil.cpu_percent()
    mem = psutil.virtual_memory()
    mem_percent = mem.percent
    
    col_stat1, col_stat2 = st.columns(2)
    with col_stat1:
        st.write("CPU Core Utilization")
        st.progress(float(cpu_percent / 100))
        st.write(f"Active Load: **{cpu_percent}%**")
    with col_stat2:
        st.write("RAM Memory Allocation")
        st.progress(float(mem_percent / 100))
        st.write(f"RAM Occupied: **{mem_percent}%** ({mem.used // (1024**2)} MB / {mem.total // (1024**3)} GB)")
        
    st.markdown('</div>', unsafe_allow_html=True)

with col_s2:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.subheader("Platform Config")
    st.write("• **OS Kernel**: `" + sys.platform + "`")
    st.write("• **Python Compiler**: `" + sys.version.split()[0] + "`")
    st.write("• **Platform Mode**: `" + ("Heuristics Only" if "torch" not in sys.modules else "Neural Active") + "`")
    st.markdown('</div>', unsafe_allow_html=True)

