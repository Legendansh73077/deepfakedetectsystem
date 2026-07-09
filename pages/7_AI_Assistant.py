import os
import streamlit as st

# Page configuration MUST be the first Streamlit command
st.set_page_config(
    page_title="AI Chatbot Assistant - Deepfake & Fake News System",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

import requests



# Inject custom CSS stylesheet
if os.path.exists("assets/styles.css"):
    with open("assets/styles.css") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# Title Block
st.markdown('<h1 class="gradient-text">🤖 AI Fact-Checking Assistant</h1>', unsafe_allow_html=True)
st.markdown("<p style='color:#94a3b8; font-size:16px;'>Interact with our specialized AI verification expert to investigate suspicious claims, extract key logical fallacies, or get advice on forensic analysis results.</p>", unsafe_allow_html=True)

# Sidebar Gemini Key
st.sidebar.markdown("### 🔑 API Key Integration")
api_key = st.sidebar.text_input(
    "Google Gemini API Key", 
    type="password", 
    placeholder="AIzaSy...", 
    help="Provide your Gemini API key to activate advanced LLM context searching. If empty, the chatbot operates in offline advisory mode."
)

if api_key:
    st.sidebar.success("✅ Gemini API Key detected. Advanced analysis active.")
else:
    st.sidebar.info("ℹ️ Running in Offline Mode. Enter a Gemini Key to unlock online fact-checking capabilities.")

# Chat history initialization
if 'chat_messages' not in st.session_state:
    st.session_state['chat_messages'] = [
        {"role": "assistant", "content": "Hello! I am your AI Forensic Assistant. You can ask me to:\n1. Check a claim's logical fallacies.\n2. Learn how to verify images using ELA.\n3. Learn tips for spotting AI-generated voices/videos.\n4. Analyze an article's emotional patterns."}
    ]

# Display Chat logs
for msg in st.session_state['chat_messages']:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Online API query helper
def query_gemini_api(key, user_text):
    try:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-flash:generateContent?key={key}"
        headers = {"Content-Type": "application/json"}
        
        # System prompt injected to guide fact-checking persona
        system_instruction = (
            "You are Antigravity, a professional fact-checking and forensic analysis chatbot. "
            "Help the user dissect logical fallacies, investigate fake news claims, and advise on visual tampering (ELA heatmaps, temporal flicker, deepfakes). "
            "Be critical, objective, and reference trustworthy entities."
        )
        
        payload = {
            "contents": [{
                "parts": [{"text": f"{system_instruction}\n\nUser Question: {user_text}"}]
            }]
        }
        
        response = requests.post(url, headers=headers, json=payload, timeout=10)
        
        if response.status_code == 200:
            res_json = response.json()
            return res_json["candidates"][0]["content"]["parts"][0]["text"]
            
        else:
            return f"⚠️ Gemini API returned status code {response.status_code}. Detail:\n```json\n{response.text}\n```"
            
    except Exception as e:
        return f"⚠️ Connection error with Gemini endpoint: {str(e)}"

# Offline heuristic response generator
def offline_advisor_response(user_text):
    text = user_text.lower()
    
    # ELA checks
    if "ela" in text or "error level" in text or "heatmap" in text:
        return (
            "### 🔍 Understanding Error Level Analysis (ELA)\n\n"
            "Error Level Analysis works by saving an image at a specific JPEG quality level (e.g. 93%) "
            "and computing the absolute pixel difference between the original and the resaved version.\n\n"
            "- **Authentic Images**: Show a uniform, dark distribution of noise because the whole image has been compressed the same number of times.\n"
            "- **Manipulated Regions**: Show bright, high-frequency outlines or hotspots because those portions were spliced from other files (with different compression histories) and resaved, resulting in different local error rates.\n\n"
            "To view this, head to our **Image Verification** tab and examine the hotspots!"
        )
        
    # Deepfake videos
    elif "video" in text or "deepfake" in text or "blink" in text:
        return (
            "### 🎥 Tips for Spotting AI Video Deepfakes\n\n"
            "Although generative models (GANs, Diffusion) are improving rapidly, they still leave temporal trace artifacts:\n"
            "1. **Blink Rates**: Real humans blink every 2-4 seconds. Many early deepfake generators omit eye closing completely or display asymmetric eye sizing.\n"
            "2. **Lip Synchronization**: Zoom in on the lips. Deepfakes often display blurred boundaries or double lips during quick dental phonetics (e.g. M, B, P sounds).\n"
            "3. **Border Halos**: Look at the jawline, neck, and hair bounds. High-resolution face swaps often display blurry or shifting borders against the background.\n"
            "4. **Temporal Jitter**: Watch for sudden glitches or flickering in skin texture. Check our **Video Verification** temporal graphs to find spikes in frame differences!"
        )
        
    # Fake news detection tips
    elif "news" in text or "claim" in text or "conspiracy" in text:
        return (
            "### 📰 Deconstructing Fake News and Misinformation\n\n"
            "When analyzing textual claims, examine these components:\n"
            "- **Headline Match**: Does the body actually support the title, or is it clickbait ('You won't believe...')?\n"
            "- **Emotional Load**: Are adjectives used to incite anger or panic (e.g., 'shocking secret revealed', 'furious doctors')? Professional reporting is typically neutral.\n"
            "- **Source Citation**: Are there links to official science journals or primary documents, or does it refer to 'insiders' and 'secret documents'?\n\n"
            "Run your text in our **News Verification** page to analyze word distributions and sentiment compound metrics!"
        )
        
    # General fallback
    else:
        return (
            "I'm currently running in **Offline Advisory Mode**. I can give you media literacy guidance on:\n"
            "- How **Error Level Analysis (ELA)** works\n"
            "- How to spot **video deepfakes and eye-blink anomalies**\n"
            "- Linguistic signatures of **fake news and clickbait**\n\n"
            "*To ask custom fact-checking questions or search live events, input a **Google Gemini API Key** in the sidebar.*"
        )

# User Chat Input
user_input = st.chat_input("Ask a verification question...")

if user_input:
    # 1. Display User message
    with st.chat_message("user"):
        st.markdown(user_input)
    st.session_state['chat_messages'].append({"role": "user", "content": user_input})
    
    # 2. Get Response
    with st.chat_message("assistant"):
        with st.spinner("AI is analyzing context..."):
            if api_key:
                response_text = query_gemini_api(api_key, user_input)
            else:
                response_text = offline_advisor_response(user_input)
                
            st.markdown(response_text)
            st.session_state['chat_messages'].append({"role": "assistant", "content": response_text})
