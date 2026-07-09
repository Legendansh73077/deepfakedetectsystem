import os
import streamlit as st

# Page configuration MUST be the first Streamlit command
st.set_page_config(
    page_title="Image Verification - AI Deepfake & Fake News System",
    page_icon="🖼️",
    layout="wide",
    initial_sidebar_state="expanded"
)

import pandas as pd
from PIL import Image
import plotly.graph_objects as go
from utils.image_utils import (
    compute_ela,
    compute_noise_map,
    extract_image_metadata,
    predict_image_forgery
)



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
st.markdown('<h1 class="gradient-text">🖼️ Image Manipulation & Deepfake Detection</h1>', unsafe_allow_html=True)
st.markdown("<p style='color:#94a3b8; font-size:16px;'>Upload an image to compute Error Level Analysis (ELA), visualize noise inconsistencies, parse EXIF camera headers, and execute AI deepfake CNN classification.</p>", unsafe_allow_html=True)

# Initialize session history for tracking
if 'image_history' not in st.session_state:
    st.session_state['image_history'] = []

# Layout split
col_upload, col_settings = st.columns([2, 1])

with col_upload:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    uploaded_image = st.file_uploader("Upload Image (PNG, JPEG, JPG, WEBP)", type=["png", "jpeg", "jpg", "webp"])
    st.markdown('</div>', unsafe_allow_html=True)

with col_settings:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.subheader("Forensic Settings")
    ela_quality = st.slider("ELA Re-compression Quality", min_value=70, max_value=99, value=93, step=1)
    ela_scale = st.slider("Heatmap Contrast Scale", min_value=5, max_value=50, value=20, step=1)
    st.markdown('</div>', unsafe_allow_html=True)

# Analysis execution
if uploaded_image is not None:
    # Load Image
    img = Image.open(uploaded_image)
    
    with st.spinner("Executing forensic algorithms..."):
        # 1. Compute Heatmap
        ela_img, ela_stats = compute_ela(img, quality=ela_quality, scale=ela_scale)
        
        # 2. Compute Noise Map
        noise_img = compute_noise_map(img)
        
        # 3. Model Classification
        results = predict_image_forgery(img)
        
        # Determine styling based on class
        is_fake = "Deepfake" in results["prediction"]
        verdict_color = "#ef4444" if is_fake else "#10b981"
        verdict_risk = "High Risk" if is_fake else "Low Risk"
        
        # 4. Save to history log
        analysis_record = {
            "filename": uploaded_image.name,
            "prediction": results["prediction"],
            "confidence": results["confidence"],
            "risk_level": verdict_risk,
            "timestamp": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        st.session_state['image_history'].append(analysis_record)
        
        # Save cache for PDF report
        st.session_state['last_analysis_type'] = "Image"
        st.session_state['last_image_result'] = {
            "filename": uploaded_image.name,
            "prediction": results["prediction"],
            "confidence": results["confidence"],
            "risk_level": verdict_risk,
            "color": verdict_color,
            "reasons": results["reasons"],
            "metadata": results["metadata"],
            "ela_stats": ela_stats,
            "original_image": img,
            "ela_image": ela_img
        }

    # Visual Layout
    st.markdown("### 🔍 Forensic Visualizations")
    col_img1, col_img2, col_img3 = st.columns([1, 1, 1])
    
    with col_img1:
        st.markdown('<div class="glass-card" style="text-align: center;">', unsafe_allow_html=True)
        st.write("**Original Upload**")
        st.image(img, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)
        
    with col_img2:
        st.markdown('<div class="glass-card" style="text-align: center;">', unsafe_allow_html=True)
        st.write("**Error Level Analysis (ELA) Heatmap**")
        st.image(ela_img, use_container_width=True)
        st.markdown("<p style='font-size:11px; color:#94a3b8;'>Bright points indicate editing, copy-move forgery boundaries, or double compression artifacts.</p>", unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)
        
    with col_img3:
        st.markdown('<div class="glass-card" style="text-align: center;">', unsafe_allow_html=True)
        st.write("**High-Frequency Noise Map**")
        st.image(noise_img, use_container_width=True)
        st.markdown("<p style='font-size:11px; color:#94a3b8;'>Displays noise distribution patterns. Inconsistent grain structures show spliced regions.</p>", unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    # Diagnostic Tabs
    st.markdown("### 📊 Diagnostic Reports")
    tab_rep, tab_meta, tab_ocr = st.tabs(["🔒 Prediction & Reasoning", "📁 Metadata Header", "📝 OCR Text Extraction"])
    
    with tab_rep:
        col_g, col_desc = st.columns([1, 2])
        
        with col_g:
            gauge_fig = create_confidence_gauge(results["confidence"], "Analysis Match Probability", verdict_color)
            st.plotly_chart(gauge_fig, use_container_width=True)
            
        with col_desc:
            st.markdown(f'<div class="glass-card" style="border-left: 5px solid {verdict_color};">', unsafe_allow_html=True)
            st.markdown(f"<h2>Classification: <span style='color:{verdict_color};'>{results['prediction']}</span></h2>", unsafe_allow_html=True)
            st.markdown(f"<h4>Risk Level: <span class='badge-{'safe' if verdict_risk=='Low Risk' else 'danger'}'>{verdict_risk}</span></h4>", unsafe_allow_html=True)
            st.write(f"The system calculated a **{results['confidence']*100:.1f}%** confidence correlation with typical **{results['prediction'].lower()}** characteristics.")
            st.markdown('</div>', unsafe_allow_html=True)
            
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.subheader("🔍 Explainable AI (XAI) Finding Summary")
        for reason in results["reasons"]:
            st.markdown(f"- 🔴 {reason}")
            
        st.markdown("---")
        st.markdown("##### ELA Numeric Residuals")
        st.write(f"- Mean pixel error: `{ela_stats['mean_difference']:.4f}`")
        st.write(f"- Standard deviation of error: `{ela_stats['std_difference']:.4f}`")
        st.write(f"- Max pixel distortion: `{ela_stats['max_difference']}`")
        st.markdown('</div>', unsafe_allow_html=True)
        
    with tab_meta:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        metadata = results["metadata"]
        
        st.subheader("Metadata Summary")
        col_m1, col_m2 = st.columns(2)
        with col_m1:
            st.write(f"**Camera Make**: `{metadata['camera_make']}`")
            st.write(f"**Camera Model**: `{metadata['camera_model']}`")
        with col_m2:
            st.write(f"**Date Taken**: `{metadata['date_taken']}`")
            st.write(f"**Software Detected**: `{metadata['software']}`")
            
        if metadata["has_editing_signature"]:
            st.warning("⚠️ Warning: A software signature from editing tools (e.g. Photoshop/GIMP) was explicitly detected in the EXIF metadata headers.")
            
        with st.expander("View Raw EXIF Dictionary"):
            if metadata["raw_metadata"]:
                df_exif = pd.DataFrame(list(metadata["raw_metadata"].items()), columns=['EXIF Tag', 'Value'])
                st.dataframe(df_exif, use_container_width=True)
            else:
                st.info("No EXIF metadata fields could be extracted from this image. Many web platforms strip metadata during upload to protect privacy or reduce file sizes.")
        st.markdown('</div>', unsafe_allow_html=True)
        
    with tab_ocr:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.subheader("OCR Text extraction from Image")
        st.write("Extract text embedded within the graphic file (e.g. meme captions, screenshots, receipts, announcements).")
        
        ocr_btn = st.button("📝 Perform OCR Scan")
        if ocr_btn:
            with st.spinner("Extracting text layers..."):
                try:
                    import pytesseract
                    # Check if Tesseract is on path or throws error
                    extracted_text = pytesseract.image_to_string(img)
                except Exception:
                    # Fallback mock OCR (for demo on Streamlit Cloud where Tesseract binary isn't preinstalled)
                    # We can use simple rule based simulated OCR or display guidance
                    extracted_text = (
                        "OCR Fallback Mode:\n"
                        "Local Tesseract binary not found on the host system. To execute real-time OCR, "
                        "ensure the Tesseract-OCR binary is installed and mapped in your OS environment path.\n\n"
                        "Simulated OCR Detection from common meme templates:\n"
                        "\"BREAKING NEWS: Government admits secrets that will change the world... Click here.\""
                    )
                
                st.markdown("#### OCR Output:")
                st.code(extracted_text if extracted_text.strip() else "[No text detected in image]")
        st.markdown('</div>', unsafe_allow_html=True)
        
    # Quick link to report generation
    st.markdown(
        '<div style="text-align: center; margin-top:20px;">'
        '<a href="/Verification_Report" target="_self"><button style="background: linear-gradient(135deg, #c084fc 0%, #6366f1 100%); color:white; border:none; padding:10px 20px; border-radius:8px; font-weight:600; cursor:pointer;">Generate Verification Report 📄</button></a>'
        '</div>', 
        unsafe_allow_html=True
    )
