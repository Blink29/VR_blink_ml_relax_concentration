import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib
from scipy.signal import welch
from scipy.integrate import trapezoid

# ========= CONFIGURE ==========
csv_path = "data_v3.csv"     # Your file path here
window_size = 256 * 2        # 2 second window at 256Hz
relax_id = 33041             # R key (Relax)
focus_id = 33042             # F key (Focus)
ignore_id = 33024            # Skip marker
# ==============================

###########################################
# 1. CLEAN EVENT ID COLUMN (FIX MIXED CELLS)
###########################################

def clean_event_id(event):
    """Fix values like '33041:33024' → 33041"""
    if isinstance(event, str):
        event = event.split(":")[0]  # take first
    try:
        return int(event)
    except:
        return np.nan

dtype_map = {
    "TP9": float, "AF7": float, "AF8": float, "TP10": float,
    "Event Id": str
}

df = pd.read_csv(csv_path, dtype=dtype_map, low_memory=False)
df["Event Id"] = df["Event Id"].apply(clean_event_id)

#########################################################
# 2. REMOVE IGNORE ID BEFORE FILL-DOWN (VERY IMPORTANT)
#########################################################

df.loc[df["Event Id"] == ignore_id, "Event Id"] = np.nan

###################################################
# 3. STICKY MARKER (FILL-DOWN 33041/33042 CORRECTLY)
###################################################

df["Event Id"] = df["Event Id"].ffill()

# Replace leftover NaN by 0 (no state)
df["Event Id"] = df["Event Id"].fillna(0).astype(int)

###################################################
# 4. EXTRACT EEG CHANNELS
###################################################

eeg_channels = ["TP9", "AF7", "AF8", "TP10"]
event_col = "Event Id"
fs = 256

###############################################
# 5. COMPUTE BAND POWER FEATURES
###############################################

def compute_band_power(data, fs):
    freqs, psd = welch(data, fs, nperseg=256)
    alpha = trapezoid(psd[(freqs >= 8) & (freqs <= 12)])
    beta = trapezoid(psd[(freqs >= 13) & (freqs <= 30)])
    return alpha, beta

#####################################################
# 6. SLIDE THROUGH ENTIRE RECORDING USING STICKY IDS
#####################################################

X = []
y = []

total_len = len(df)

i = 0
while i + window_size < total_len:

    # Determine label at the START of window
    event_id = df.loc[i, event_col]

    if event_id == relax_id or event_id == focus_id:

        window = df[eeg_channels].iloc[i:i+window_size].values

        if np.isnan(window).any():
            i += window_size
            continue

        # Compute α/β features for all channels
        alpha_vals = []
        beta_vals = []

        for ch in range(len(eeg_channels)):
            alpha, beta = compute_band_power(window[:, ch], fs)
            alpha_vals.append(alpha)
            beta_vals.append(beta)

        features = alpha_vals + beta_vals

        X.append(features)
        y.append(0 if event_id == relax_id else 1)

    # Move by half window → more samples
    i += window_size // 2

X = np.array(X)
y = np.array(y)

print(f"Total samples created: {len(X)}")
print(f"Relax: {sum(y==0)}, Focus: {sum(y==1)}")

###################################################
# 7. TRAIN MODEL
###################################################

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

clf = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    class_weight="balanced"
)

clf.fit(X_train, y_train)

pred = clf.predict(X_test)
acc = accuracy_score(y_test, pred)
print("Accuracy:", acc)

###################################################
# 8. SAVE MODEL
###################################################

joblib.dump(clf, "eeg_focus_relax_model_v4.pkl")
print("Model saved as eeg_focus_relax_model_v4.pkl")