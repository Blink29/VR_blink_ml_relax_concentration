# import pandas as pd
# import numpy as np
# from sklearn.model_selection import train_test_split
# from sklearn.ensemble import RandomForestClassifier
# from sklearn.metrics import accuracy_score, classification_report
# import joblib
# from scipy.signal import welch, iirnotch, filtfilt
# from scipy.integrate import trapezoid

# # ========= CONFIGURE ==========
# csv_path = "data_robust_final.csv"
# window_seconds = 4           # 4 seconds window
# fs = 256                     # Sampling rate
# window_size = fs * window_seconds 
# overlap = 0.75               # 75% overlap

# relax_id = 33041             # Label 0
# focus_id = 33042             # Label 1
# ignore_id = 33024            
# # ==============================

# def clean_event_id(event):
#     if isinstance(event, str):
#         event = event.split(":")[0]
#     try:
#         return int(event)
#     except:
#         return np.nan

# print("Loading data...")
# dtype_map = {"TP9": float, "AF7": float, "AF8": float, "TP10": float, "Event Id": str}
# df = pd.read_csv(csv_path, dtype=dtype_map, low_memory=False)

# # 1. Clean Labels
# df["Event Id"] = df["Event Id"].apply(clean_event_id)
# df.loc[df["Event Id"] == ignore_id, "Event Id"] = np.nan
# df["Event Id"] = df["Event Id"].ffill().fillna(0).astype(int)

# # --- NEW: DEFINE NOTCH FILTER ---
# def apply_notch_filter(data, fs=256, freq=50.0, Q=30):
#     # Create the filter (remove 50Hz)
#     b, a = iirnotch(freq, Q, fs)
#     # Apply it (filtfilt runs it forward & backward to prevent lag)
#     return filtfilt(b, a, data)

# # 2. Define Features Function
# def extract_features(data, fs):
#     freqs, psd = welch(data, fs, nperseg=fs*2)
    
#     delta = trapezoid(psd[(freqs >= 1) & (freqs <= 4)])
#     theta = trapezoid(psd[(freqs >= 4) & (freqs <= 8)])
#     alpha = trapezoid(psd[(freqs >= 8) & (freqs <= 12)])
#     beta  = trapezoid(psd[(freqs >= 13) & (freqs <= 30)])
    
#     total_power = delta + theta + alpha + beta + 1e-6
#     rel_theta = theta / total_power
#     rel_alpha = alpha / total_power
#     rel_beta  = beta / total_power
#     beta_alpha_ratio = beta / (alpha + 1e-6)
    
#     return [
#         np.log10(rel_theta + 1e-6), 
#         np.log10(rel_alpha + 1e-6), 
#         np.log10(rel_beta + 1e-6), 
#         np.log10(beta_alpha_ratio + 1e-6)
#     ]

# # 3. Create Windows
# eeg_channels = ["TP9", "AF7", "AF8", "TP10"]
# X = []
# y = []

# step_size = int(window_size * (1 - overlap))

# print("Extracting features (this might take a moment)...")

# for i in range(0, len(df) - window_size, step_size):
#     event_id = df.loc[i, "Event Id"]
    
#     if event_id not in [relax_id, focus_id]:
#         continue

#     # Grab raw window
#     raw_window = df[eeg_channels].iloc[i : i+window_size].values

#     # Check for NaN
#     if np.isnan(raw_window).any():
#         continue

#     # --- APPLY FILTER HERE ---
#     # We filter the raw window BEFORE checking artifacts
#     clean_window = np.zeros_like(raw_window)
#     for ch in range(4):
#         clean_window[:, ch] = apply_notch_filter(raw_window[:, ch])

#     # --- ARTIFACT REJECTION ---
#     # Now we check the CLEAN signal. If it's still > 800, it's definitely a blink.
#     if np.max(np.abs(clean_window)) > 800: 
#         continue
    
#     # Extract features
#     window_features = []
#     for ch_idx in range(4):
#         feats = extract_features(clean_window[:, ch_idx], fs)
#         window_features.extend(feats)
        
#     X.append(window_features)
#     y.append(0 if event_id == relax_id else 1)

# X = np.array(X)
# y = np.array(y)

# print(f"Cleaned Samples: {len(X)}")
# print(f"Relax (0): {np.sum(y==0)} | Focus (1): {np.sum(y==1)}")

# # 4. Train
# X_train, X_test, y_train, y_test = train_test_split(
#     X, y, test_size=0.2, random_state=42, stratify=y
# )

# clf = RandomForestClassifier(n_estimators=500, max_depth=15, random_state=42)
# clf.fit(X_train, y_train)

# # 5. Evaluate
# preds = clf.predict(X_test)
# acc = accuracy_score(y_test, preds)

# print("-" * 30)
# print(f"FINAL ACCURACY: {acc:.4f}")
# print("-" * 30)
# print(classification_report(y_test, preds, target_names=["Relax", "Focus"]))

# # 6. Save
# joblib.dump(clf, "eeg_model_v8_filtered.pkl")
# print("Saved model to eeg_model_v8_filtered.pkl")

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib
from scipy.signal import welch, iirnotch, filtfilt
from scipy.integrate import trapezoid

# ========= CONFIGURE ==========
csv_path = "data_robust_final.csv" # Ensure this is your merged file
window_seconds = 4           
fs = 256                     
window_size = fs * window_seconds 
overlap = 0.75               

relax_id = 33041             
focus_id = 33042             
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

# --- DEFINE NOTCH FILTER ---
def apply_notch_filter(data, fs=256, freq=50.0, Q=30):
    b, a = iirnotch(freq, Q, fs)
    return filtfilt(b, a, data)

# 2. Define Features Function
def extract_features(data, fs):
    freqs, psd = welch(data, fs, nperseg=fs*2)
    
    delta = trapezoid(psd[(freqs >= 1) & (freqs <= 4)])
    theta = trapezoid(psd[(freqs >= 4) & (freqs <= 8)])
    alpha = trapezoid(psd[(freqs >= 8) & (freqs <= 12)])
    beta  = trapezoid(psd[(freqs >= 13) & (freqs <= 30)])
    
    total_power = delta + theta + alpha + beta + 1e-6
    rel_theta = theta / total_power
    rel_alpha = alpha / total_power
    rel_beta  = beta / total_power
    beta_alpha_ratio = beta / (alpha + 1e-6)
    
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

step_size = int(window_size * (1 - overlap))

print("Extracting features...")

for i in range(0, len(df) - window_size, step_size):
    event_id = df.loc[i, "Event Id"]
    
    if event_id not in [relax_id, focus_id]:
        continue

    # Grab raw window
    raw_window = df[eeg_channels].iloc[i : i+window_size].values

    if np.isnan(raw_window).any():
        continue

    # --- APPLY FILTER HERE ---
    clean_window = np.zeros_like(raw_window)
    for ch in range(4):
        clean_window[:, ch] = apply_notch_filter(raw_window[:, ch])

    # --- ARTIFACT REJECTION ---
    if np.max(np.abs(clean_window)) > 800: 
        continue
    
    # Extract features
    window_features = []
    for ch_idx in range(4):
        feats = extract_features(clean_window[:, ch_idx], fs)
        window_features.extend(feats)
        
    X.append(window_features)
    y.append(0 if event_id == relax_id else 1)

X = np.array(X)
y = np.array(y)

print("-" * 30)
print(f"RAW COUNTS: Relax: {np.sum(y==0)} | Focus: {np.sum(y==1)}")

# --- 4. BALANCING (THE FIX) ---
# We delete extra samples so both classes have the EXACT same count.
min_count = min(np.sum(y==0), np.sum(y==1))

relax_indices = np.where(y == 0)[0]
focus_indices = np.where(y == 1)[0]

# Pick random samples to match the smaller class
relax_indices = np.random.choice(relax_indices, min_count, replace=False)
focus_indices = np.random.choice(focus_indices, min_count, replace=False)

balanced_indices = np.concatenate([relax_indices, focus_indices])
np.random.shuffle(balanced_indices)

X_balanced = X[balanced_indices]
y_balanced = y[balanced_indices]

print(f"BALANCED: Relax: {np.sum(y_balanced==0)} | Focus: {np.sum(y_balanced==1)}")
print("-" * 30)

# 5. Train
X_train, X_test, y_train, y_test = train_test_split(
    X_balanced, y_balanced, test_size=0.2, random_state=42, stratify=y_balanced
)

clf = RandomForestClassifier(
    n_estimators=500, 
    max_depth=15, 
    random_state=42,
    class_weight="balanced_subsample" # Extra safety
)
clf.fit(X_train, y_train)

# 6. Evaluate
preds = clf.predict(X_test)
acc = accuracy_score(y_test, preds)

print("-" * 30)
print(f"FINAL ACCURACY: {acc:.4f}")
print("-" * 30)
print(classification_report(y_test, preds, target_names=["Relax", "Focus"]))

# 7. Save
joblib.dump(clf, "eeg_model_v8_filtered.pkl")
print("Saved model to eeg_model_v8_filtered.pkl")