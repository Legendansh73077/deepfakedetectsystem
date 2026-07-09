# AI Fake News & Deepfake Verification System

A production-ready, professional security portal built with Python, NLP, Computer Vision, Deep Learning, and Streamlit. This application allows users to check news credibility, compute visual ELA forensics on edited images, map temporal frame inconsistencies in deepfake videos, and compile downloadable compliance verification reports.

---

## 🚀 Key Features

1. **🔒 Secure Access Panel**: Glassmorphic login card with email sign-in or quick-bypass guest mode.
2. **📰 News Authenticity Analyzer**:
   - Dynamic document extractors (TXT, PDF, Word `.docx`).
   - NLP pre-processing (lemmatization, stopwords filtering).
   - Sentiment intensity metrics & Capitalized entity extraction (NER).
   - TF-IDF + Logistic Regression classification (Real, Fake, Satire, Clickbait).
   - Clickbait headline heuristic checks.
3. **🖼️ Image Forensics Scope**:
   - **Error Level Analysis (ELA)**: Re-saves images at a target quality to highlight localized compression differences and spliced boundaries.
   - **High-Frequency Noise Mapping**: Applies high-pass filters to detect grain inconsistencies.
   - **EXIF Metadata Inspector**: Scans headers for edit tool signatures (Photoshop, Canva) and camera properties.
   - **CNN Classifier**: CNN models trained to identify deepfake facial manipulation.
   - **OCR Membrane Scan**: Extracts embedded text (memes, text screenshots) with dynamic local stubs.
4. **🎥 Video Forensics Scope**:
   - **Frame Sequence Timelines**: Slices frames at uniform rates.
   - **Haar Cascade Face Detection**: Automatically isolates facial regions.
   - **Kinetics Analytics**: Evaluates eye aspect changes (blink rates) and face count tracking.
   - **Temporal Jitter Graphs**: Measures frame-to-frame MSE transitions to map stitching glitches.
5. **📊 Interactive Analytics Dashboard**: Renders system summaries, media ratios, and daily trust index averages using Plotly.
6. **🤖 AI Fact-Checking Assistant**: Integrated chat interface linking to Google Gemini API (via REST endpoints) or local offline advisory databases.
7. **📄 Multi-Format Exporters**: Generates stylized ReportLab PDF compliance summaries (with ELA heatmap attachments), CSV records, and raw JSON payloads.

---

## 📂 Project Structure

```
AI_Fake_News_Verification/
│
├── app.py                      # Core entrypoint, Authentication panel, and Diagnostics
├── requirements.txt            # System dependencies for deployment
├── README.md                   # Setup and usage guide
├── models/
│   ├── train_models.py         # Dynamic model self-compilation script
│   ├── news_model.pkl          # Pickled news TF-IDF & LR weights
│   ├── image_model.pth         # PyTorch Image CNN weights
│   └── video_model.pth         # PyTorch Video LSTM weights
│
├── pages/
│   ├── 2_News_Verification.py  # Article credibility inspection panel
│   ├── 3_Image_Verification.py # Image ELA and forensic widgets
│   ├── 4_Video_Verification.py # Video frame timeline slice & temporal analytics
│   ├── 5_Analytics_Dashboard.py# Data aggregators & Plotly timelines
│   ├── 6_Verification_Report.py# Unified trust rating compile & download panel
│   └── 7_AI_Assistant.py       # Chatbot context interfaces
│
├── utils/
│   ├── news_utils.py           # NLP parsing, VADER sentiment, NLTK downloads
│   ├── image_utils.py          # ELA formulas, noise convolutions, EXIF parser
│   ├── video_utils.py          # OpenCV capture streams, blink count metrics
│   ├── trust_score.py          # Multi-factor trust score engine
│   └── report_generator.py     # PDF builders, CSV, JSON generators
│
└── assets/
    └── styles.css              # Custom styling tokens (dark glassmorphism, buttons)
```

---

## 🛠️ Local Installation & Setup

1. **Clone the repository**:
   ```bash
   git clone <repository-url>
   cd AI_Fake_News_Verification
   ```

2. **Set up a Virtual Environment**:
   ```bash
   python -m venv venv
   # On Windows:
   venv\Scripts\activate
   # On macOS/Linux:
   source venv/bin/activate
   ```

3. **Install Requirements**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the Application**:
   ```bash
   streamlit run app.py
   ```
   *Note: At first-run launch, the system automatically runs `models/train_models.py` in the background to initialize models. If machine learning packages (like `torch`) are not found, the app automatically transitions to Heuristics Offline mode.*

---

## ☁️ Streamlit Community Cloud Deployment

This repository is optimized for **Streamlit Community Cloud** out-of-the-box:
- **No hardcoded paths**: Uses relative paths (`os.path.join`) for cross-platform compliance.
- **Header compliance**: Page configurations (`st.set_page_config`) are called as the absolute first Streamlit commands.
- **Fail-safe Fallbacks**: Automatically uses robust mathematical heuristics (e.g. ELA variances and NLTK dictionary methods) if deep learning weights are missing or large models time out.
- **No external binaries required**: Standardizes OpenCV headless (`opencv-python-headless`) to compile on Linux servers.

### Steps to Deploy:
1. Push your repository to **GitHub**.
2. Connect your account at [Streamlit Share](https://share.streamlit.io/).
3. Click **New App**, select your repository, specify `app.py` as the entrypoint, and hit **Deploy**.
4. To activate advanced chatbot capabilities, add your `Google Gemini API Key` inside the sidebar!

---

## 🧪 Forensic Concepts

### Error Level Analysis (ELA)
Error Level Analysis saves the target graphic at a set compression ratio (e.g., 93%) and subtracts it pixel-by-pixel from the uploaded file:
$$ELA = |Original - Recompressed| \times Scale$$
A JPEG image that is unmodified will show uniform, low-variance pixel error distributions. Areas that were modified (copy-pasted from other images with different compression signatures) will display as high-frequency bright borders or hot zones.

### Temporal Jitter (Temporal Consistency)
Video deepfakes are generated frame-by-frame. When a model stitches a synthetic face onto a target body, frame boundaries experience pixel variance shifts. By computing the Mean Squared Error (MSE) between consecutive frames:
$$MSE = \frac{1}{M \cdot N}\sum_{i=1}^{M}\sum_{j=1}^{N} [f_{t}(i,j) - f_{t-1}(i,j)]^2$$
We can map a temporal line chart. Sharp peaks highlight suspicious transitions, rendering dropout anomalies, or frame-splicing edits.
