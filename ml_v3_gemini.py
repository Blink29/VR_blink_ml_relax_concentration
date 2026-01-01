import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib
from scipy.signal import welch
from scipy.integrate import trapezoid

# ========= CONFIGURE ==========
csv_path = "data_robust_final.csv"
window_seconds = 4           # 4 seconds window
fs = 256                     # Sampling rate
window_size = fs * window_seconds 
overlap = 0.75                # 75% overlap for data augmentation

relax_id = 33041             # Label 0
focus_id = 33042             # Label 1
ignore_id = 33024            
# ==============================

def clean_event_id(event):
    if isinstance(event, str):
        event = event.split(":")[0]
    try:
        return int(event)
    except:
        return np.nan

print("Loading data...")
dtype_map = {"TP9": float, "AF7": float, "AF8": float, "TP10": float, "Event Id": str}
df = pd.read_csv(csv_path, dtype=dtype_map, low_memory=False)

# 1. Clean Labels
df["Event Id"] = df["Event Id"].apply(clean_event_id)
df.loc[df["Event Id"] == ignore_id, "Event Id"] = np.nan
df["Event Id"] = df["Event Id"].ffill().fillna(0).astype(int)

# 2. Define Features Function (UPGRADED)
def extract_features(data, fs):
    # Get Power Spectral Density
    freqs, psd = welch(data, fs, nperseg=fs*2)
    
    # Define Bands
    delta_band = (1, 4)
    theta_band = (4, 8)
    alpha_band = (8, 12)
    beta_band  = (13, 30)

    # Calculate Absolute Power
    delta = trapezoid(psd[(freqs >= delta_band[0]) & (freqs <= delta_band[1])])
    theta = trapezoid(psd[(freqs >= theta_band[0]) & (freqs <= theta_band[1])])
    alpha = trapezoid(psd[(freqs >= alpha_band[0]) & (freqs <= alpha_band[1])])
    beta  = trapezoid(psd[(freqs >= beta_band[0]) & (freqs <= beta_band[1])])
    
    total_power = delta + theta + alpha + beta + 1e-6 # Avoid divide by zero

    # --- FEATURES ---
    # 1. Relative Power (percentage of total brain activity) - Robust to volume changes
    rel_theta = theta / total_power
    rel_alpha = alpha / total_power
    rel_beta  = beta / total_power
    
    # 2. Ratios (The "Focus Metric")
    # Beta/Alpha ratio is the standard measure of engagement
    beta_alpha_ratio = beta / (alpha + 1e-6)
    
    # 3. Log Scale (Make data more "Normal" for the classifier)
    # EEG powers are exponential; logs make them linear-ish
    return [
        np.log10(rel_theta + 1e-6), 
        np.log10(rel_alpha + 1e-6), 
        np.log10(rel_beta + 1e-6), 
        np.log10(beta_alpha_ratio + 1e-6)
    ]

# 3. Create Windows
eeg_channels = ["TP9", "AF7", "AF8", "TP10"]
X = []
y = []

step_size = int(window_size * (1 - overlap)) # Move by 1 second (50% overlap)

print("Extracting features (this might take a moment)...")

for i in range(0, len(df) - window_size, step_size):
    event_id = df.loc[i, "Event Id"]
    
    if event_id not in [relax_id, focus_id]:
        continue

    # Grab window
    window_data = df[eeg_channels].iloc[i : i+window_size].values
    
    # --- ARTIFACT REJECTION ---
    # If voltage is too high (blink/jaw clench), skip this window
    if np.max(np.abs(window_data)) > 800: 
        continue
    
    # Check for NaN
    if np.isnan(window_data).any():
        continue

    # Extract features for each channel
    window_features = []
    for ch_idx in range(4): # 4 channels
        feats = extract_features(window_data[:, ch_idx], fs)
        window_features.extend(feats) # Add 4 features per channel = 16 features total
        
    X.append(window_features)
    y.append(0 if event_id == relax_id else 1)

X = np.array(X)
y = np.array(y)

print(f"Cleaned Samples: {len(X)}")
print(f"Relax (0): {np.sum(y==0)} | Focus (1): {np.sum(y==1)}")

# 4. Train
# Stratify ensures we have equal % of relax/focus in train and test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

clf = RandomForestClassifier(n_estimators=500, max_depth=15, random_state=42)
clf.fit(X_train, y_train)

# 5. Evaluate
preds = clf.predict(X_test)
acc = accuracy_score(y_test, preds)

print("-" * 30)
print(f"FINAL ACCURACY: {acc:.4f}")
print("-" * 30)
print(classification_report(y_test, preds, target_names=["Relax", "Focus"]))

# 6. Save
joblib.dump(clf, "eeg_model_v9_gemini_robust.pkl")
print("Saved model to eeg_model_v9_gemini_robust.pkl")