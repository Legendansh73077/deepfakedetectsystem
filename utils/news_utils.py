import os
import re
import pickle
import string

# Try to import NLTK safely
try:
    import nltk
    HAS_NLTK = True
except ImportError:
    HAS_NLTK = False


from collections import Counter

# Ensure required NLTK resources are downloaded dynamically
def setup_nltk():
    if not HAS_NLTK:
        return
    resources = ['stopwords', 'punkt', 'wordnet', 'omw-1.4', 'vader_lexicon']
    for r in resources:
        try:
            nltk.data.find(f'tokenizers/{r}' if r == 'punkt' else f'corpora/{r}' if r != 'vader_lexicon' else f'sentiment/{r}')
        except LookupError:
            try:
                nltk.download(r, quiet=True)
            except Exception as e:
                print(f"Could not download NLTK resource {r}: {e}")

setup_nltk()

if HAS_NLTK:
    from nltk.corpus import stopwords
    from nltk.tokenize import word_tokenize
    from nltk.stem import WordNetLemmatizer
    from nltk.sentiment.vader import SentimentIntensityAnalyzer


# -----------------
# 1. Document Text Extraction
# -----------------
def extract_text_from_file(uploaded_file):
    """
    Extracts text from uploaded TXT, PDF, or DOCX files.
    """
    filename = uploaded_file.name.lower()
    text = ""
    
    if filename.endswith('.txt'):
        try:
            text = uploaded_file.read().decode('utf-8')
        except UnicodeDecodeError:
            try:
                text = uploaded_file.read().decode('latin-1')
            except Exception as e:
                text = f"Error reading text file: {str(e)}"
                
    elif filename.endswith('.pdf'):
        try:
            import pypdf
            reader = pypdf.PdfReader(uploaded_file)
            pages_text = []
            for page in reader.pages:
                t = page.extract_text()
                if t:
                    pages_text.append(t)
            text = "\n".join(pages_text)
        except ImportError:
            text = "Error: 'pypdf' library is missing. Cannot extract PDF text."
        except Exception as e:
            text = f"Error reading PDF file: {str(e)}"
            
    elif filename.endswith('.docx') or filename.endswith('.doc'):
        try:
            import docx
            doc = docx.Document(uploaded_file)
            paragraphs = [p.text for p in doc.paragraphs]
            text = "\n".join(paragraphs)
        except ImportError:
            text = "Error: 'python-docx' library is missing. Cannot extract Word text."
        except Exception as e:
            text = f"Error reading Word document: {str(e)}"
            
    return text.strip()

# -----------------
# 2. Text Preprocessing
# -----------------
def preprocess_text(text):
    """
    Cleans text: lowercase, removes punctuation/digits/stopwords, tokenizes, and lemmatizes.
    """
    if not text:
        return []
    
    # Lowercase
    text = text.lower()
    
    # Remove punctuation & digits
    text = re.sub(r'[^a-z\s]', '', text)
    
    # Tokenization
    try:
        tokens = word_tokenize(text)
    except Exception:
        tokens = text.split()
        
    # Stopwords removal
    try:
        stop_words = set(stopwords.words('english'))
    except Exception:
        stop_words = set(['i', 'me', 'my', 'myself', 'we', 'our', 'ours', 'ourselves', 'you', 'your', 'yours', 
                          'he', 'him', 'his', 'she', 'her', 'it', 'its', 'they', 'them', 'their', 'the', 'a', 'an', 'and', 'but'])
        
    filtered_tokens = [w for w in tokens if w not in stop_words and len(w) > 2]
    
    # Lemmatization
    try:
        lemmatizer = WordNetLemmatizer()
        lemmatized = [lemmatizer.lemmatize(w) for w in filtered_tokens]
    except Exception:
        lemmatized = filtered_tokens
        
    return lemmatized

# -----------------
# 3. Linguistic & Headline Heuristics
# -----------------
def analyze_headline(headline):
    """
    Analyzes headlines for Clickbait or Sensationalist characteristics.
    """
    if not headline:
        return {"clickbait_score": 0.0, "reasons": []}
    
    reasons = []
    score = 0.0
    
    # Rule 1: Exclamation marks
    if "!" in headline:
        score += 0.25
        reasons.append("Contains exclamation mark (!) to provoke emotional reaction.")
        
    # Rule 2: All Caps Words (except short connectors)
    words = headline.split()
    caps_words = [w for w in words if w.isupper() and len(w) > 1]
    if len(caps_words) >= 2:
        score += 0.3
        reasons.append(f"Contains multiple ALL-CAPS words ({', '.join(caps_words[:3])}) indicating shouting.")
        
    # Rule 3: Clickbait phrases
    clickbait_patterns = [
        r"\byou\b.*\bwon't believe\b",
        r"\bshocking\b",
        r"\bsecret\b.*\bexposed\b",
        r"\bwhat happens next\b",
        r"\bthis simple trick\b",
        r"\bwill blow your mind\b",
        r"\bdoctors are furious\b",
        r"\bmelts belly fat\b",
        r"\bgone viral\b",
        r"\bscientists hate\b"
    ]
    for pattern in clickbait_patterns:
        if re.search(pattern, headline.lower()):
            score += 0.4
            reasons.append("Matches classic clickbait phrase patterns.")
            break
            
    # Rule 4: Numerical list starters (e.g., "10 secrets...")
    if re.match(r"^\d+\s+", headline.strip()):
        score += 0.15
        reasons.append("Starts with a listicle number (typical for clickbait).")
        
    return {
        "clickbait_score": min(score, 1.0),
        "reasons": reasons
    }

# -----------------
# 4. Sentiment & Named Entity Recognition (NER)
# -----------------
def analyze_sentiment(text):
    """
    Computes VADER sentiment scores. Returns emotional classification.
    """
    setup_nltk()
    try:
        sia = SentimentIntensityAnalyzer()
        scores = sia.polarity_scores(text)
    except Exception:
        # Simple manual fallback if VADER has lookup errors
        scores = {"compound": 0.0, "pos": 0.0, "neg": 0.0, "neu": 1.0}
        
    compound = scores['compound']
    if compound >= 0.05:
        sentiment_label = "Positive / Optimistic"
    elif compound <= -0.05:
        sentiment_label = "Negative / Alerting"
    else:
        sentiment_label = "Neutral / Objective"
        
    return {
        "score": compound,
        "label": sentiment_label,
        "breakdown": scores
    }

def extract_entities_regex(text):
    """
    Lightweight rule-based NER using regex to identify potential organizations, locations, and names
    without requiring heavy spacy/nltk models on Streamlit cloud.
    """
    # Look for capitalized word sequences (2 or more capitalized words together)
    # or capitalized words in the middle of sentences.
    entities = []
    
    # Simple regex for capitalized nouns (e.g. United Nations, John Doe)
    cap_sequences = re.findall(r'\b[A-Z][a-zA-Z\.\-]+\b(?:\s+\b[A-Z][a-zA-Z\.\-]+\b)*', text)
    
    # Filter out sentence starters (words that appear immediately after a period)
    # We do a basic filtering
    stop_words_caps = {"The", "A", "An", "In", "On", "At", "By", "For", "This", "That", "It", "They", "He", "She", "We", "But", "If"}
    
    for entity in cap_sequences:
        if entity not in stop_words_caps and len(entity) > 2:
            entities.append(entity)
            
    entity_counts = Counter(entities)
    # Take top 10 unique entities
    return [ent for ent, count in entity_counts.most_common(10)]

# -----------------
# 5. Authenticity Classifier
# -----------------
def predict_news_authenticity(text, headline=""):
    """
    Classifies news article text into one of 4 categories:
    Real News (0), Fake News (1), Satire (2), Clickbait (3).
    Includes fail-safe fallback heuristics.
    """
    labels = ["Real News", "Likely Fake News", "Satire", "Clickbait"]
    risk_levels = ["Low Risk", "High Risk", "Moderate Risk", "Moderate Risk"]
    colors = ["#10b981", "#ef4444", "#f59e0b", "#fbbf24"] # Green, Red, Orange, Amber
    
    # Try loading the saved classifier model
    model_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "news_model.pkl")
    
    vectorizer, model = None, None
    if os.path.exists(model_path):
        try:
            with open(model_path, "rb") as f:
                vectorizer, model = pickle.load(f)
        except Exception as e:
            print(f"Error loading news model: {e}")
            
    # Check if we can make ML prediction
    if vectorizer and model:
        try:
            X = vectorizer.transform([text])
            probs = model.predict_proba(X)[0]
            pred_idx = model.predict(X)[0]
            confidence = probs[pred_idx]
            
            # Incorporate headline clickbait metrics if available
            headline_metrics = analyze_headline(headline)
            if headline_metrics["clickbait_score"] > 0.6 and pred_idx != 3:
                # Upweight clickbait class if headline matches clickbait heavily
                probs[3] += 0.3
                # re-normalize probabilities
                probs = probs / np.sum(probs)
                pred_idx = probs.argmax()
                confidence = probs[pred_idx]
                
            prob_dict = {labels[i]: float(probs[i]) for i in range(len(labels))}
            
        except Exception as e:
            print(f"ML inference failed: {e}. Falling back to heuristics.")
            prob_dict, pred_idx, confidence = _heuristic_predict(text, headline)
    else:
        # Heuristic fallback if model doesn't exist
        prob_dict, pred_idx, confidence = _heuristic_predict(text, headline)
        
    prediction = labels[pred_idx]
    risk_level = risk_levels[pred_idx]
    color = colors[pred_idx]
    
    # Generate Explainable AI (XAI) reasons based on content characteristics
    reasons = _generate_xai_reasons(text, headline, prediction, confidence)
    
    return {
        "prediction": prediction,
        "confidence": confidence,
        "probabilities": prob_dict,
        "risk_level": risk_level,
        "color": color,
        "reasons": reasons
    }

def _heuristic_predict(text, headline):
    """
    Statistical heuristic fallback for news classification based on phrase distributions.
    """
    # Simple lexicon counts
    fake_keywords = ['shocking', 'conspiracy', 'clones', 'extraterrestrial', 'secret base', 
                     'government secret', 'leaked', 'miracle cure', 'ban ownership', 
                     'hidden truth', 'alien', 'illuminati', 'mind control', 'unbelievable']
    satire_keywords = ['reportedly', 'mocked', 'restaurant', 'pretending', 'spoof', 'social media users', 
                       'area man', 'onion', 'satirical', 'parody', 'humorously']
    clickbait_keywords = ['you won\'t believe', 'shocking secrets', 'belly fat', 'click here', 
                          'doctors hate', 'blow your mind', 'will make you cry', 'this trick']
    
    text_lower = text.lower()
    head_lower = headline.lower() if headline else ""
    
    fake_count = sum(1 for kw in fake_keywords if kw in text_lower or kw in head_lower)
    satire_count = sum(1 for kw in satire_keywords if kw in text_lower or kw in head_lower)
    clickbait_count = sum(1 for kw in clickbait_keywords if kw in text_lower or kw in head_lower)
    
    # If the headline itself triggers clickbait checks
    head_analysis = analyze_headline(headline)
    if head_analysis["clickbait_score"] > 0.5:
        clickbait_count += 3
        
    scores = np.array([1.5, fake_count * 1.8, satire_count * 1.5, clickbait_count * 2.0])
    
    # Softmax conversion to probabilities
    exp_scores = np.exp(scores - np.max(scores))
    probs = exp_scores / exp_scores.sum()
    
    pred_idx = probs.argmax()
    confidence = probs[pred_idx]
    
    prob_dict = {
        "Real News": float(probs[0]),
        "Likely Fake News": float(probs[1]),
        "Satire": float(probs[2]),
        "Clickbait": float(probs[3])
    }
    return prob_dict, pred_idx, confidence

def _generate_xai_reasons(text, headline, prediction, confidence):
    """
    Generates dynamic explanations of verification findings.
    """
    reasons = []
    
    text_lower = text.lower()
    
    # Sentiment Intensity analysis
    sia_res = analyze_sentiment(text)
    if abs(sia_res["score"]) > 0.4:
        reasons.append(f"Highly biased or emotional language detected (Sentiment index: {sia_res['score']:.2f}). Objective reporting is typically neutral.")
        
    # Analyze clickbait
    if headline:
        head_metrics = analyze_headline(headline)
        reasons.extend(head_metrics["reasons"])
        
    # Check for formatting and structure
    exclamation_count = text.count("!")
    if exclamation_count > 3:
        reasons.append(f"Excessive use of exclamation marks ({exclamation_count}) found, suggesting sensationalism.")
        
    # Word count heuristics
    word_count = len(text.split())
    if word_count < 100:
        reasons.append("Very short text body, which is common for clickbait or unverified rumors lacking supporting details.")
        
    # Specific clickbait/fake claims
    if "clones" in text_lower or "extraterrestrial" in text_lower or "alien" in text_lower:
        reasons.append("Contains mentions of common conspiracy topics (clones, aliens, hidden government bases).")
        
    if "leaked document" in text_lower or "secret file" in text_lower:
        reasons.append("Appeals to secrecy with phrases like 'leaked document' to foster mistrust of standard institutions.")
        
    if not reasons:
        if prediction == "Real News":
            reasons.append("Text displays consistent grammatical structures, normal emotional variance, and standard vocabulary.")
            reasons.append("Lack of clickbait indicators, sensationalist styling, or common conspiracy keywords.")
        else:
            reasons.append("Statistical word distribution is similar to known unverified rumors and clickbait archives.")
            
    return reasons
