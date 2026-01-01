import numpy as np
import time
import joblib
from pylsl import StreamInlet, resolve_streams, StreamOutlet, StreamInfo
from scipy.signal import welch
from scipy.integrate import trapezoid

# ================= CONFIGURATION =================
MODEL_PATH = "eeg_model_v6_gemini_robust.pkl"
WINDOW_SECONDS = 4      # Must match training
FS = 256                # Sampling rate
BUFFER_LENGTH = WINDOW_SECONDS * FS
PREDICT_EVERY = 0.2     # Predict every 1 second
# =================================================

print("1. Loading Model...")
clf = joblib.load(MODEL_PATH)

print("2. Looking for Muse EEG stream...")
streams = resolve_streams()
eeg_stream = next((s for s in streams if s.type() == 'EEG'), None)
if not eeg_stream:
    raise RuntimeError("No EEG stream found! (Did you run 'muselsl stream'?)")

inlet = StreamInlet(eeg_stream)

# Create the Outlet (Just like BlinkMarkers, but for Focus)
info = StreamInfo('FocusMarkers', 'Markers', 1, 0, 'string')
outlet = StreamOutlet(info)
print("3. Connected! Streaming 'Focus'/'Relax' markers...")

# Buffer
eeg_buffer = np.zeros((BUFFER_LENGTH, 4)) # 4 channels [TP9, AF7, AF8, TP10]
last_predict_time = time.time()

# --- FEATURE EXTRACTION (Exact copy from training) ---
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

# --- MAIN LOOP ---
while True:
    # Pull data chunk
    chunk, timestamps = inlet.pull_chunk(timeout=0.0, max_samples=128)
    
    if chunk:
        chunk_data = np.array(chunk)[:, :4] # Take first 4 channels
        
        # Update buffer (Push old data out, put new data in)
        eeg_buffer = np.roll(eeg_buffer, -len(chunk_data), axis=0)
        eeg_buffer[-len(chunk_data):, :] = chunk_data
        
        # Check if it's time to predict
        if time.time() - last_predict_time >= PREDICT_EVERY:
            
            # 1. Extract features from current buffer
            feat_vector = []
            for ch in range(4):
                feat_vector.extend(extract_features(eeg_buffer[:, ch], FS))
            
            # 2. Predict (0=Relax, 1=Focus)
            prediction = clf.predict([feat_vector])[0]
            
            # 3. Send Marker to Unity
            marker = "Focus" if prediction == 1 else "Relax"
            outlet.push_sample([marker])
            
            # Optional: Print to console
            print(f"State: {marker}")
            
            last_predict_time = time.time()