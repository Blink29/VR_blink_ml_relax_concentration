import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib
from scipy.signal import welch, iirnotch, filtfilt, butter 
from scipy.integrate import trapezoid

# CONFIGURE
csv_path = "data_v4_debug_2.csv" 
window_seconds = 4           
fs = 256                     
window_size = fs * window_seconds 
overlap = 0.75               

relax_id = 33041             
focus_id = 33042             
ignore_id = 33024            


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

# FILTER 1: NOTCH (Remove 50Hz Hum) 
def apply_notch_filter(data, fs=256, freq=50.0, Q=30):
    b, a = iirnotch(freq, Q, fs)
    return filtfilt(b, a, data)

# FILTER 2: BANDPASS (Remove DC Offset & High Freqs)
def apply_bandpass_filter(data, fs=256, low=1.0, high=50.0, order=4):
    nyq = 0.5 * fs
    low_cut = low / nyq
    high_cut = high / nyq
    b, a = butter(order, [low_cut, high_cut], btype='band')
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

    # APPLY FILTERS HERE
    clean_window = np.zeros_like(raw_window)
    for ch in range(4):
        # 1. Notch (Remove 50Hz)
        notched = apply_notch_filter(raw_window[:, ch])
        # 2. Bandpass (Remove DC Offset < 1Hz)
        clean_window[:, ch] = apply_bandpass_filter(notched)

    # ARTIFACT REJECTION
    # Now that DC offset is gone, this check is accurate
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

# 4. Train
# Use stratify to ensure test set has proportional samples
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

clf = RandomForestClassifier(
    n_estimators=500, 
    max_depth=15, 
    random_state=42,
    class_weight="balanced_subsample" 
)
clf.fit(X_train, y_train)

# 5. Evaluate
preds = clf.predict(X_test)
acc = accuracy_score(y_test, preds)

print(f"FINAL ACCURACY: {acc:.4f}")
print(classification_report(y_test, preds, target_names=["Relax", "Focus"]))

# 6. Save
joblib.dump(clf, "eeg_model_v9_final.pkl")
print("Saved model to eeg_model_v9_final.pkl")