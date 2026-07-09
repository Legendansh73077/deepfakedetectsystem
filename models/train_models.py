import os
import pickle
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# -----------------
# 1. Directory Setup
# -----------------
MODELS_DIR = os.path.dirname(os.path.abspath(__file__))
os.makedirs(MODELS_DIR, exist_ok=True)

# -----------------
# 2. News Model Training (TF-IDF + Logistic Regression)
# -----------------
def train_news_model():
    print("Training News Authenticity model...")
    # Synthetic samples representing Real (0), Fake (1), Satire (2), and Clickbait (3)
    train_texts = [
        # Real News
        "The central bank announced a 0.25% interest rate hike to curb rising inflation.",
        "Scientists deploy new deep-sea sensors to track tectonic activity and predict earthquakes.",
        "International climate summit reaches landmark agreement on greenhouse gas reduction targets.",
        "Local government approves funding for public transportation expansion and green infrastructure.",
        "The national research council publishes a report on the economic impacts of clean energy transition.",
        "New studies show vaccine efficacy remains high against emerging viral variants.",
        "President signs bipartisan infrastructure bill into law, aiming to modernize roads and bridges.",
        "The major tech conglomerate reports quarterly revenue increase driven by cloud computing services.",
        # Fake News
        "Shocking revelation: government hiding secret extraterrestrial colony under desert base.",
        "Drinking this common household chemical instantly cures any viral infection, claims viral post.",
        "Secret leaked document proves all global weather patterns are controlled by a single computer.",
        "Famous celebrity replaced by an identical clone after sudden disappearance last month.",
        "Water supply in major cities contains memory-erasing chemicals distributed by billionaire.",
        "Leaked video reveals global elite planning to ban private vehicle ownership by next Tuesday.",
        "Health officials admit that standard vitamins cause people to grow extra limbs, research suggests.",
        "Unbelievable: scientists discover that the Earth's gravity will completely turn off for three seconds.",
        # Satire
        "Report: Nation's introverts successfully hold global summit entirely via text message.",
        "Local man enters 5th hour of pretending to read menu at fancy restaurant to look sophisticated.",
        "New smartphone app warns users when they are about to make an embarrassing social decision.",
        "Study finds 100% of people who exercise regularly eventually die, sparking fitness safety panic.",
        "Area politician promises to only tell the truth on days ending with the word 'tomorrow'.",
        "Archaeologists dig up ancient smartphone containing draft text messages that were never sent.",
        # Clickbait
        "You won't believe what this child star looks like now! Click here to see the shocking photos!",
        "They tried to hide this single food that melts belly fat overnight! Doctors are furious!",
        "This simple 3-minute trick will double your income immediately. Financial advisors hate him!",
        "She looked under her car seat and what she found changed her life forever! Read more!",
        "Is your smart TV spying on you? The 5 terrifying secrets the manufacturers won't tell you!",
        "10 shocking secrets about your favorite movies that will completely ruin your childhood!"
    ]
    
    # 0: Real, 1: Fake, 2: Satire, 3: Clickbait
    train_labels = [0]*8 + [1]*8 + [2]*6 + [3]*6
    
    vectorizer = TfidfVectorizer(stop_words='english', max_features=1000)
    X = vectorizer.fit_transform(train_texts)
    
    model = LogisticRegression(C=1.0, max_iter=200, random_state=42)
    model.fit(X, train_labels)
    
    model_path = os.path.join(MODELS_DIR, "news_model.pkl")
    with open(model_path, "wb") as f:
        pickle.dump((vectorizer, model), f)
    print(f"News model trained and saved to: {model_path}")

# -----------------
# 3. PyTorch Deepfake Image CNN
# -----------------
class SimpleDeepfakeCNN(nn.Module):
    def __init__(self):
        super(SimpleDeepfakeCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2), # 64x64 -> 32x32
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2), # 32x32 -> 16x16
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)) # -> 64 * 4 * 4 = 1024
        )
        self.classifier = nn.Sequential(
            nn.Linear(1024, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, 2) # 0: Real, 1: Deepfake/GAN
        )
        
    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

def train_image_model():
    print("Training Image Deepfake classifier...")
    # Initialize network
    model = SimpleDeepfakeCNN()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.005)
    
    # Generate synthetic images (batch_size=16, channels=3, h=64, w=64)
    # 0: Real, 1: Fake/Deepfake
    X_train = np.random.randn(32, 3, 64, 64).astype(np.float32)
    # Make deepfakes slightly brighter on average to simulate compression/GAN signature
    X_train[16:] = X_train[16:] + 0.15 
    
    y_train = np.array([0]*16 + [1]*16, dtype=np.int64)
    
    # Train for 5 epochs
    model.train()
    for epoch in range(5):
        inputs = torch.from_numpy(X_train)
        labels = torch.from_numpy(y_train)
        
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
    model_path = os.path.join(MODELS_DIR, "image_model.pth")
    torch.save(model.state_dict(), model_path)
    print(f"Image deepfake model saved to: {model_path}")

# -----------------
# 4. PyTorch Deepfake Video Temporal Classifier (LSTM)
# -----------------
class VideoLSTMClassifier(nn.Module):
    def __init__(self, feature_dim=128, hidden_dim=64, num_classes=2):
        super(VideoLSTMClassifier, self).__init__()
        self.lstm = nn.LSTM(feature_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim * 2, 32),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(32, num_classes) # 0: Real Video, 1: Deepfake Video
        )
        
    def forward(self, x):
        # x shape: (batch, seq_len, feature_dim)
        lstm_out, _ = self.lstm(x)
        # Take the mean of LSTM outputs across time (temporal pooling)
        out = torch.mean(lstm_out, dim=1)
        out = self.fc(out)
        return out

def train_video_model():
    print("Training Video Deepfake LSTM classifier...")
    # Initialize network
    model = VideoLSTMClassifier(feature_dim=128, hidden_dim=64)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.005)
    
    # Generate synthetic video features (batch_size=32, seq_len=10, feature_dim=128)
    X_train = np.random.randn(32, 10, 128).astype(np.float32)
    # Add high temporal inconsistency variance for deepfakes
    X_train[16:] = X_train[16:] + 0.25
    
    y_train = np.array([0]*16 + [1]*16, dtype=np.int64)
    
    model.train()
    for epoch in range(5):
        inputs = torch.from_numpy(X_train)
        labels = torch.from_numpy(y_train)
        
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
    model_path = os.path.join(MODELS_DIR, "video_model.pth")
    torch.save(model.state_dict(), model_path)
    print(f"Video temporal deepfake model saved to: {model_path}")

def run_all_training():
    train_news_model()
    train_image_model()
    train_video_model()
    print("All models trained and generated successfully!")

if __name__ == "__main__":
    run_all_training()
