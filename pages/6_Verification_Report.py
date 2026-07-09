import os
import streamlit as st

# Page configuration MUST be the first Streamlit command
st.set_page_config(
    page_title="Forensic Report - AI Deepfake & Fake News System",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded"
)

import pandas as pd
import plotly.graph_objects as go
from utils.trust_score import calculate_overall_trust_score
from utils.report_generator import (
    generate_pdf_report,
    generate_csv_report,
    generate_json_report
)



# Inject custom CSS stylesheet
if os.path.exists("assets/styles.css"):
    with open("assets/styles.css") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# Title Block
st.markdown('<h1 class="gradient-text">📄 Forensic Verification Report</h1>', unsafe_allow_html=True)
st.markdown("<p style='color:#94a3b8; font-size:16px;'>Compile, visualize, and export official fact-checking verification reports of your news, image, or video forensic scans.</p>", unsafe_allow_html=True)

# Helper function to create circular gauge chart
def draw_overall_gauge(val, level, color):
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=val,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': f"Overall Trust Rating: {level}", 'font': {'size': 20, 'color': '#f8fafc', 'family': 'Outfit'}},
        number={'font': {'size': 54, 'color': '#f8fafc', 'family': 'Space Grotesk'}, 'suffix': '/100'},
        gauge={
            'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "#475569"},
            'bar': {'color': color},
            'bgcolor': "rgba(255,255,255,0.03)",
            'borderwidth': 2,
            'bordercolor': "rgba(255,255,255,0.1)",
            'steps': [
                {'range': [0, 50], 'color': 'rgba(239, 68, 68, 0.1)'},
                {'range': [50, 80], 'color': 'rgba(245, 158, 11, 0.1)'},
                {'range': [80, 100], 'color': 'rgba(16, 185, 129, 0.1)'}
            ]
        }
    ))
    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font={'color': "#f8fafc", 'family': "Outfit"},
        width=450,
        height=320,
        margin=dict(l=30, r=30, t=50, b=30)
    )
    return fig

# Check if any analysis is cached in session state
has_cache = 'last_analysis_type' in st.session_state

if not has_cache:
    st.markdown('<div class="glass-card" style="text-align: center; padding: 40px 20px;">', unsafe_allow_html=True)
    st.markdown("### 🔍 No Verification Session Detected")
    st.write("You have not analyzed any content in this browser session yet. Run an verification scan first to compile a report:")
    
    col_l1, col_l2, col_l3 = st.columns(3)
    with col_l1:
        st.markdown(
            '<div style="text-align: center; margin-top:20px;">'
            '<a href="/News_Verification" target="_self"><button style="background: linear-gradient(135deg, #818cf8 0%, #6366f1 100%); color:white; border:none; padding:10px 20px; border-radius:8px; font-weight:600; cursor:pointer; width:100%;">Verify News Article 📰</button></a>'
            '</div>', 
            unsafe_allow_html=True
        )
    with col_l2:
        st.markdown(
            '<div style="text-align: center; margin-top:20px;">'
            '<a href="/Image_Verification" target="_self"><button style="background: linear-gradient(135deg, #c084fc 0%, #a855f7 100%); color:white; border:none; padding:10px 20px; border-radius:8px; font-weight:600; cursor:pointer; width:100%;">Verify Image 🖼️</button></a>'
            '</div>', 
            unsafe_allow_html=True
        )
    with col_l3:
        st.markdown(
            '<div style="text-align: center; margin-top:20px;">'
            '<a href="/Video_Verification" target="_self"><button style="background: linear-gradient(135deg, #f472b6 0%, #ec4899 100%); color:white; border:none; padding:10px 20px; border-radius:8px; font-weight:600; cursor:pointer; width:100%;">Verify Video 🎥</button></a>'
            '</div>', 
            unsafe_allow_html=True
        )
    st.markdown('</div>', unsafe_allow_html=True)
else:
    # 1. Retrieve cached analysis
    analysis_type = st.session_state['last_analysis_type']
    
    news_res = None
    image_res = None
    video_res = None
    target_name = ""
    
    if analysis_type == "News":
        news_res = st.session_state['last_news_result']
        result_payload = news_res
        target_name = news_res.get("headline") or "Pasted News Article Text"
    elif analysis_type == "Image":
        image_res = st.session_state['last_image_result']
        result_payload = image_res
        target_name = image_res.get("filename")
    elif analysis_type == "Video":
        video_res = st.session_state['last_video_result']
        result_payload = video_res
        target_name = video_res.get("filename")
        
    # Calculate unified trust score
    trust_score_res = calculate_overall_trust_score(
        news_res=news_res,
        image_res=image_res,
        video_res=video_res
    )
    
    # Render layout
    col_left, col_right = st.columns([1.1, 1])
    
    with col_left:
        st.markdown('<div class="glass-card" style="height: 480px; display: flex; flex-direction: column; justify-content: center; align-items: center;">', unsafe_allow_html=True)
        gauge_fig = draw_overall_gauge(
            trust_score_res["score"], 
            trust_score_res["level"], 
            trust_score_res["color"]
        )
        st.plotly_chart(gauge_fig, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)
        
    with col_right:
        st.markdown('<div class="glass-card" style="height: 480px; overflow-y: auto;">', unsafe_allow_html=True)
        st.subheader("Verification Audit Log")
        
        st.write(f"**Target Analyzed**: `{target_name}`")
        st.write(f"**Verification Scope**: `{analysis_type} Inspection`")
        st.write(f"**Confidence Level**: `{result_payload.get('confidence', 0.0) * 100:.1f}%` Alignment")
        
        st.markdown("---")
        st.markdown("#### Score Component Contributions")
        
        for name, score in trust_score_res["breakdown"].items():
            col_b1, col_b2 = st.columns([3, 1])
            with col_b1:
                st.write(name)
                # Display custom colored progress bar
                st.progress(int(score))
            with col_b2:
                st.write(f"**{int(score)}/100**")
                
        st.markdown('</div>', unsafe_allow_html=True)
        
    # Detailed explanations & download triggers
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.subheader("📋 Compilation Details & Exporter")
    st.markdown("<p style='color:#94a3b8;'>Compile the reports into standard formats for print, spreadsheets, or database logging.</p>", unsafe_allow_html=True)
    
    col_d1, col_d2, col_d3 = st.columns(3)
    
    # Pre-build files to avoid double compute during button click
    with st.spinner("Compiling export formats..."):
        pdf_bytes = generate_pdf_report(analysis_type, result_payload, trust_score_res)
        csv_bytes = generate_csv_report(analysis_type, result_payload, trust_score_res)
        json_bytes = generate_json_report(analysis_type, result_payload, trust_score_res)
        
    with col_d1:
        st.markdown('<div style="text-align: center; border: 1px solid rgba(255,255,255,0.05); padding: 16px; border-radius: 8px; background: rgba(255,255,255,0.01);">', unsafe_allow_html=True)
        st.write("#### PDF Exporter")
        st.write("Highly styled formal document containing ELA heatmaps, audit timestamps, and disclaimers.")
        if pdf_bytes:
            st.download_button(
                label="Download PDF Report 📄",
                data=pdf_bytes,
                file_name=f"Forensic_Report_{analysis_type}.pdf",
                mime="application/pdf",
                use_container_width=True
            )
        else:
            st.warning("⚠️ Install 'reportlab' to unlock PDF downloads.")
        st.markdown('</div>', unsafe_allow_html=True)
        
    with col_d2:
        st.markdown('<div style="text-align: center; border: 1px solid rgba(255,255,255,0.05); padding: 16px; border-radius: 8px; background: rgba(255,255,255,0.01);">', unsafe_allow_html=True)
        st.write("#### CSV Exporter")
        st.write("Spreadsheet compatible list containing numerical integrity keys and category classifications.")
        st.download_button(
            label="Download CSV Spreadsheet 📊",
            data=csv_bytes,
            file_name=f"Forensic_Report_{analysis_type}.csv",
            mime="text/csv",
            use_container_width=True
        )
        st.markdown('</div>', unsafe_allow_html=True)
        
    with col_d3:
        st.markdown('<div style="text-align: center; border: 1px solid rgba(255,255,255,0.05); padding: 16px; border-radius: 8px; background: rgba(255,255,255,0.01);">', unsafe_allow_html=True)
        st.write("#### JSON Exporter")
        st.write("Raw data JSON output suitable for API database ingestion, security logs, or research archives.")
        st.download_button(
            label="Download JSON Payload 💻",
            data=json_bytes,
            file_name=f"Forensic_Report_{analysis_type}.json",
            mime="application/json",
            use_container_width=True
        )
        st.markdown('</div>', unsafe_allow_html=True)
        
    st.markdown("---")
    st.subheader("Audit Log Explanations")
    for reason in result_payload.get("reasons", []):
        st.markdown(f"- 🔴 {reason}")
        
    st.markdown('</div>', unsafe_allow_html=True)
