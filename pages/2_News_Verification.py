import os
import streamlit as st

# Page configuration MUST be the first Streamlit command
st.set_page_config(
    page_title="News Verification - AI Deepfake & Fake News System",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="expanded"
)

import pandas as pd
import plotly.graph_objects as go
import plotly.express as px

from utils.news_utils import (
    extract_text_from_file,
    preprocess_text,
    analyze_sentiment,
    extract_entities_regex,
    predict_news_authenticity,
    analyze_headline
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
                {'range': [0, 40], 'color': 'rgba(239, 68, 68, 0.1)'},
                {'range': [40, 70], 'color': 'rgba(245, 158, 11, 0.1)'},
                {'range': [70, 100], 'color': 'rgba(16, 185, 129, 0.1)'}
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
st.markdown('<h1 class="gradient-text">📰 News Authenticity Verification</h1>', unsafe_allow_html=True)
st.markdown("<p style='color:#94a3b8; font-size:16px;'>Analyze news articles for clickbait headlines, emotional bias, source credibility, and general authenticity classification.</p>", unsafe_allow_html=True)

# Initialize Session State for history tracking
if 'news_history' not in st.session_state:
    st.session_state['news_history'] = []

# Layout split
col_input, col_info = st.columns([2, 1])

with col_input:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.subheader("Input News Content")
    
    # Text input for headline
    headline_input = st.text_input("Article Headline / Title (Optional)", placeholder="Enter the headline to check for clickbait...")
    
    # Input tabs: Paste vs Upload
    input_tab1, input_tab2 = st.tabs(["✍️ Paste Text", "📁 Upload Document"])
    
    article_text = ""
    
    with input_tab1:
        text_area_input = st.text_area(
            "Article Body", 
            placeholder="Paste the full text of the news article here (minimum 20 words for reliable results)...",
            height=250
        )
        if text_area_input:
            article_text = text_area_input
            
    with input_tab2:
        uploaded_file = st.file_uploader("Upload Article Document", type=["txt", "pdf", "docx"])
        if uploaded_file is not None:
            with st.spinner("Extracting text from document..."):
                article_text = extract_text_from_file(uploaded_file)
                st.success("Text successfully extracted!")
                with st.expander("View Extracted Text"):
                    st.text(article_text[:1000] + ("..." if len(article_text) > 1000 else ""))
                    
    analyze_btn = st.button("🔍 Verify Authenticity")
    st.markdown('</div>', unsafe_allow_html=True)

with col_info:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.subheader("Source & Author Metadata")
    source_url = st.text_input("Publisher Domain / URL (Optional)", placeholder="e.g. standardnews.com")
    author_name = st.text_input("Author Name (Optional)", placeholder="e.g. John Smith")
    
    st.markdown("---")
    st.markdown("#### How NLP Credibility Check Works")
    st.markdown("""
    - **Linguistic Metrics**: Checks semantic biases and emotional loading.
    - **Stylistic Signatures**: Analyzes punctuation rates and capitalization rules.
    - **Heuristic Patterns**: Cross-references against clickbait and rumor structures.
    """)
    st.markdown('</div>', unsafe_allow_html=True)

# Verification Logic execution
if analyze_btn:
    if not article_text or len(article_text.split()) < 10:
        st.warning("⚠️ Please provide a longer news body (at least 10 words) to perform forensic analysis.")
    else:
        with st.spinner("Running deep natural language analysis..."):
            # 1. Main classification
            results = predict_news_authenticity(article_text, headline_input)
            
            # 2. Text diagnostics
            lemmas = preprocess_text(article_text)
            sentiment_metrics = analyze_sentiment(article_text)
            entities = extract_entities_regex(article_text)
            
            # 3. Save to session state history
            analysis_record = {
                "headline": headline_input or (article_text[:40] + "..."),
                "prediction": results["prediction"],
                "confidence": results["confidence"],
                "risk_level": results["risk_level"],
                "timestamp": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")
            }
            st.session_state['news_history'].append(analysis_record)
            
            # Save for report page share
            st.session_state['last_analysis_type'] = "News"
            st.session_state['last_news_result'] = {
                "headline": headline_input,
                "text": article_text,
                "prediction": results["prediction"],
                "confidence": results["confidence"],
                "risk_level": results["risk_level"],
                "color": results["color"],
                "reasons": results["reasons"],
                "sentiment": sentiment_metrics,
                "entities": entities,
                "source_url": source_url,
                "author": author_name
            }
            
        # Display Results
        st.markdown("### 📊 Verification Analysis Output")
        
        tab_res, tab_diag, tab_fact = st.tabs(["🔒 Prediction & Integrity", "🧪 Linguistic Diagnostics", "🔍 Claim Fact-Checking"])
        
        with tab_res:
            col_gauge, col_pred = st.columns([1, 2])
            
            with col_gauge:
                gauge_fig = create_confidence_gauge(results["confidence"], "Analysis Match Probability", results["color"])
                st.plotly_chart(gauge_fig, use_container_width=True)
                
            with col_pred:
                st.markdown(f'<div class="glass-card" style="border-left: 5px solid {results["color"]};">', unsafe_allow_html=True)
                st.markdown(f"<h2>Classification: <span style='color:{results["color"]};'>{results['prediction']}</span></h2>", unsafe_allow_html=True)
                st.markdown(f"<h4>Risk Level: <span class='badge-{'safe' if results['risk_level']=='Low Risk' else 'warning' if results['risk_level']=='Moderate Risk' else 'danger'}'>{results['risk_level']}</span></h4>", unsafe_allow_html=True)
                st.write(f"The statistical alignment shows a **{results['confidence']*100:.1f}%** association match with typical **{results['prediction'].lower()}** writing traits.")
                st.markdown('</div>', unsafe_allow_html=True)
                
            # Class Probabilities Bar Chart
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            st.subheader("Probability Breakdown")
            df_prob = pd.DataFrame({
                'Category': list(results["probabilities"].keys()),
                'Probability (%)': [val * 100 for val in results["probabilities"].values()]
            })
            bar_fig = px.bar(
                df_prob, 
                x='Probability (%)', 
                y='Category', 
                orientation='h',
                color='Category',
                color_discrete_map={
                    "Real News": "#10b981", 
                    "Likely Fake News": "#ef4444", 
                    "Satire": "#f59e0b", 
                    "Clickbait": "#fbbf24"
                }
            )
            bar_fig.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font={'color': "#f8fafc", 'family': "Outfit"},
                height=220,
                xaxis={'range': [0, 100]},
                yaxis={'title': None},
                margin=dict(l=20, r=20, t=10, b=10),
                showlegend=False
            )
            st.plotly_chart(bar_fig, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)
            
            # Explainable AI Expanders
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            st.subheader("🔍 Explainable AI (XAI) Breakdown")
            st.markdown("<p style='color:#94a3b8;'>Key semantic features, stylistic patterns, and flags extracted by the classifier models:</p>", unsafe_allow_html=True)
            
            for reason in results["reasons"]:
                st.markdown(f"- 🔴 {reason}")
            st.markdown('</div>', unsafe_allow_html=True)

        with tab_diag:
            col_diag1, col_diag2 = st.columns([1, 1])
            
            with col_diag1:
                st.markdown('<div class="glass-card">', unsafe_allow_html=True)
                st.subheader("Sentiment Profiling")
                st.write(f"**Tone Profile**: {sentiment_metrics['label']}")
                st.write(f"**Compound Sentiment Score**: {sentiment_metrics['score']:.2f}")
                
                # Sentiment Breakdown Pie Chart
                sent_breakdown = sentiment_metrics["breakdown"]
                labels_sent = ['Positive', 'Negative', 'Neutral']
                values_sent = [sent_breakdown['pos'], sent_breakdown['neg'], sent_breakdown['neu']]
                
                # Filter out zeroes
                filtered_sent = [(l, v) for l, v in zip(labels_sent, values_sent) if v > 0]
                if filtered_sent:
                    ls, vs = zip(*filtered_sent)
                    pie_fig = px.pie(
                        names=ls, 
                        values=vs, 
                        color=ls,
                        color_discrete_map={'Positive': '#10b981', 'Negative': '#ef4444', 'Neutral': '#64748b'}
                    )
                    pie_fig.update_layout(
                        paper_bgcolor='rgba(0,0,0,0)',
                        plot_bgcolor='rgba(0,0,0,0)',
                        font={'color': "#f8fafc", 'family': "Outfit"},
                        height=200,
                        margin=dict(l=10, r=10, t=10, b=10)
                    )
                    st.plotly_chart(pie_fig, use_container_width=True)
                else:
                    st.write("Neutral bias composition.")
                st.markdown('</div>', unsafe_allow_html=True)
                
            with col_diag2:
                st.markdown('<div class="glass-card">', unsafe_allow_html=True)
                st.subheader("Named Entities Extracted")
                st.write("Entities (Organizations, People, Locations) extracted from text body:")
                if entities:
                    st.markdown(", ".join([f"`{e}`" for e in entities]))
                else:
                    st.write("No distinct organizations or locations extracted.")
                    
                st.markdown("---")
                st.subheader("Keyword Distribution")
                if lemmas:
                    word_counts = Counter(lemmas).most_common(8)
                    df_words = pd.DataFrame(word_counts, columns=['Word', 'Count'])
                    word_fig = px.bar(df_words, x='Count', y='Word', orientation='h', color_discrete_sequence=['#818cf8'])
                    word_fig.update_layout(
                        paper_bgcolor='rgba(0,0,0,0)',
                        plot_bgcolor='rgba(0,0,0,0)',
                        font={'color': "#f8fafc", 'family': "Outfit"},
                        height=200,
                        margin=dict(l=10, r=10, t=10, b=10),
                        yaxis={'categoryorder': 'total ascending', 'title': None}
                    )
                    st.plotly_chart(word_fig, use_container_width=True)
                else:
                    st.write("Insufficient tokens to display keywords.")
                st.markdown('</div>', unsafe_allow_html=True)
                
        with tab_fact:
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            st.subheader("Verified Claims Cross-Referencing")
            
            # Formulate hypothetical claims
            sentences = [s.strip() for s in re.split(r'[\.\?\!]', article_text) if len(s.strip()) > 15]
            extracted_claims = sentences[:3] # Pick top 3 sentences as key claims
            
            st.markdown("<p style='color:#94a3b8;'>Key statement claims extracted automatically from the text:</p>", unsafe_allow_html=True)
            for i, claim in enumerate(extracted_claims):
                st.markdown(f"**Claim {i+1}**: *\"{claim}\"*")
                
            st.markdown("---")
            st.subheader("Verified Facts Knowledge Base Lookup")
            
            # Simple mock database of verified claims
            mock_facts = [
                {"claim_keywords": ["interest rate", "central bank", "inflation"], "status": "Verified / True", "source": "Reuters News Agency", "details": "The Federal Reserve and European Central banks verified rate increases in mid-2026 to curb global inflation rates."},
                {"claim_keywords": ["earthquake", "tectonic", "sea sensor"], "status": "Verified / True", "source": "USGS Geophysics Journal", "details": "Pacific research bodies deployed ocean sensors to measure tectonic movements in Japan trench."},
                {"claim_keywords": ["household chemical", "cure", "viral infection"], "status": "Contradicted / Debunked", "source": "World Health Organization (WHO)", "details": "Health departments warn against drinking chemical sanitizers. No home disinfectant clears viral infections. Consuming them causes organ damage."},
                {"claim_keywords": ["gravity", "turn off", "three seconds"], "status": "Contradicted / Debunked", "source": "NASA Education Division", "details": "Fictional rumors claim orbital gravity shifts. Gravity is constant; physical forces cannot shut down temporal dimensions."}
            ]
            
            matched = False
            for claim in extracted_claims:
                claim_low = claim.lower()
                for fact in mock_facts:
                    match_hits = sum(1 for kw in fact["claim_keywords"] if kw in claim_low)
                    if match_hits >= 2:
                        matched = True
                        st.markdown(f"#### 🔍 Fact Check Result for Claim keywords: {', '.join(fact['claim_keywords'])}")
                        status_color = "#10b981" if "Verified" in fact["status"] else "#ef4444"
                        st.markdown(f"- **Database Status**: <span style='color:{status_color}; font-weight:bold;'>{fact['status']}</span>", unsafe_allow_html=True)
                        st.markdown(f"- **Verifying Source**: *{fact['source']}*")
                        st.markdown(f"- **Evidence Summary**: {fact['details']}")
                        st.markdown("---")
            
            if not matched:
                st.info("ℹ️ No exact matches for these claims in the local fact-check database. You can copy the claim and check it using the **AI Assistant** tab or check the publisher domain credibility score below.")
                
            st.markdown("---")
            st.subheader("Publisher & Domain Credibility Score")
            if source_url:
                # Basic fake domain list
                suspicious_domains = ["bignews7.com", "realtruthleak.ru", "governmentsecret.org", "healthmiraclecure.net", "viralbuzz9.co"]
                trusted_domains = ["reuters.com", "apnews.com", "nytimes.com", "bbc.co.uk", "nature.com", "bloomberg.com"]
                
                domain_clean = source_url.lower().replace("https://", "").replace("http://", "").replace("www.", "").split("/")[0]
                
                st.write(f"Analyzing domain: `{domain_clean}`")
                
                if domain_clean in trusted_domains:
                    st.success("✅ Domain recognized as a **Highly Trusted Global News/Science Publisher**.")
                    st.markdown("- **Domain Reputation Score**: 98/100")
                elif domain_clean in suspicious_domains:
                    st.error("❌ Warning: Domain belongs to a **Known Satire, Misinformation, or Fake News Directory**.")
                    st.markdown("- **Domain Reputation Score**: 12/100")
                else:
                    st.warning("⚠️ Domain reputation is **Unverified or Independent**.")
                    st.markdown("- **Domain Reputation Score**: 50/100 (Unverified Publication History)")
            else:
                st.write("Provide a domain name in the sidebar options to perform publisher database reputation check.")
                
            st.markdown('</div>', unsafe_allow_html=True)
            
        # Quick link to report generation
        st.markdown(
            '<div style="text-align: center; margin-top:20px;">'
            '<a href="/Verification_Report" target="_self"><button style="background: linear-gradient(135deg, #c084fc 0%, #6366f1 100%); color:white; border:none; padding:10px 20px; border-radius:8px; font-weight:600; cursor:pointer;">Generate Verification Report 📄</button></a>'
            '</div>', 
            unsafe_allow_html=True
        )
