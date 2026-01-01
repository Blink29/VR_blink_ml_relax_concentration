import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib

# ========= CONFIGURE ==========
csv_path = "data_v3.csv"     # Your file path here
window_size = 256 * 2          # 2 second window at 256Hz
relax_id = 33041               # R key (Relax)
focus_id = 33042               # F key (Focus)
ignore_id = 33024              # Ignore this marker
# ==============================

# Load CSV
df = pd.read_csv(csv_path)

# Keep only useful columns
eeg_channels = ["TP9", "AF7", "AF8", "TP10"]   # change if needed
event_col = "Event Id"

# Extract marker positions
markers = df[df[event_col].isin([relax_id, focus_id])].index.tolist()

X = []
y = []

# Create dataset by slicing signal windows around markers
for idx in markers:
    event_id = df.loc[idx, event_col]
    if event_id == ignore_id:
        continue

    start = idx
    end = idx + window_size

    if end > len(df):
        continue

    window = df[eeg_channels].iloc[start:end].values.flatten()

    X.append(window)
    y.append(0 if event_id == relax_id else 1)

X = np.array(X)
y = np.array(y)

print(f"Total samples created: {len(X)}")
print(f"Relax: {sum(y==0)}, Focus: {sum(y==1)}")

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train classifier
clf = RandomForestClassifier(n_estimators=200)
clf.fit(X_train, y_train)

# Evaluate
pred = clf.predict(X_test)
acc = accuracy_score(y_test, pred)
print("Accuracy:", acc)

# Save model
joblib.dump(clf, "eeg_focus_relax_model_v2.pkl")
print("Model saved as eeg_focus_relax_model.pkl")
