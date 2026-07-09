import numpy as np

def calculate_overall_trust_score(news_res=None, image_res=None, video_res=None):
    """
    Synthesizes and calculates the multi-factor trust score (0 - 100)
    combining available verification metrics.
    """
    weights = []
    scores = []
    
    # Track breakdown for visualization
    breakdown = {}
    
    # 1. News Authenticity (Weight: 40% if present)
    if news_res:
        # Map class to baseline score (Real: 100, Fake: 10, Satire: 60, Clickbait: 50)
        pred = news_res.get("prediction", "Likely Fake News")
        conf = news_res.get("confidence", 0.5)
        
        if pred == "Real News":
            news_score = 70 + (conf * 30) # 70 - 100
        elif pred == "Satire":
            news_score = 50 + (conf * 15) # 50 - 65 (mostly safe but humorous)
        elif pred == "Clickbait":
            news_score = 40 + ((1.0 - conf) * 20) # 40 - 60 (misleading)
        else: # Fake News
            news_score = (1.0 - conf) * 35 # 0 - 35 (high danger)
            
        # Add sentiment adjustments (highly neutral texts get a small boost)
        sent = news_res.get("sentiment", {}).get("score", 0.0)
        if abs(sent) < 0.15:
            news_score = min(news_score + 5, 100)
        elif abs(sent) > 0.6:
            news_score = max(news_score - 8, 0)
            
        scores.append(news_score)
        weights.append(0.40)
        breakdown["Text Credibility"] = float(news_score)
        
    # 2. Image Authenticity (Weight: 35% if present)
    if image_res:
        pred = image_res.get("prediction", "Likely Deepfake / Manipulated")
        conf = image_res.get("confidence", 0.5)
        
        if "Original" in pred:
            img_score = 65 + (conf * 35) # 65 - 100
        else: # Manipulated/Deepfake
            img_score = (1.0 - conf) * 30 # 0 - 30 (high danger)
            
        # Subtract points for editing software signatures
        has_edit = image_res.get("metadata", {}).get("has_editing_signature", False)
        if has_edit:
            img_score = max(img_score - 25, 0)
            
        scores.append(img_score)
        weights.append(0.35)
        breakdown["Visual Integrity (Image)"] = float(img_score)
        
    # 3. Video Authenticity (Weight: 35% if present)
    if video_res:
        pred = video_res.get("prediction", "Likely Deepfake / Manipulated")
        conf = video_res.get("confidence", 0.5)
        
        if "Real" in pred:
            vid_score = 70 + (conf * 30) # 70 - 100
        else: # Deepfake
            vid_score = (1.0 - conf) * 25 # 0 - 25
            
        # Adjust for frame anomaly count
        timeline = video_res.get("timeline", [])
        sus_count = sum(1 for f in timeline if f.get("suspicious", False))
        if len(timeline) > 0:
            anomaly_ratio = sus_count / len(timeline)
            vid_score = max(vid_score - (anomaly_ratio * 40), 0)
            
        scores.append(vid_score)
        weights.append(0.35)
        breakdown["Visual Integrity (Video)"] = float(vid_score)
        
    # 4. Contextual Reputation / Domain Authority (Weight: 15% if domain entered)
    domain_score = None
    if news_res and news_res.get("source_url"):
        domain = news_res.get("source_url", "").lower()
        trusted_domains = ["reuters.com", "apnews.com", "nytimes.com", "bbc.co.uk", "nature.com"]
        suspicious_domains = ["bignews7.com", "realtruthleak.ru", "governmentsecret.org"]
        
        if any(d in domain for d in trusted_domains):
            domain_score = 95
        elif any(d in domain for d in suspicious_domains):
            domain_score = 15
        else:
            domain_score = 50 # neutral unverified
            
    if domain_score is not None:
        scores.append(domain_score)
        weights.append(0.15)
        breakdown["Source Credibility"] = float(domain_score)
        
    # If nothing was verified, return a default baseline
    if not scores:
        return {
            "score": 0,
            "level": "N/A",
            "color": "#94a3b8",
            "breakdown": {}
        }
        
    # Normalize weights so they sum to 1.0
    weights = np.array(weights)
    weights = weights / weights.sum()
    
    final_score = int(np.dot(scores, weights))
    
    # Classify Risk level based on score
    if final_score >= 80:
        level = "Verified / Safe"
        color = "#10b981" # Green
    elif final_score >= 50:
        level = "Suspicious / Caution"
        color = "#fbbf24" # Yellow/Amber
    else:
        level = "High Risk / Manipulated"
        color = "#ef4444" # Red
        
    return {
        "score": final_score,
        "level": level,
        "color": color,
        "breakdown": breakdown
    }
