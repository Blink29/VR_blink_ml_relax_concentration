import numpy as np
import time
import joblib
from pylsl import StreamInlet, resolve_streams, StreamOutlet, StreamInfo
from scipy.signal import welch, iirnotch, filtfilt
from scipy.integrate import trapezoid

# ================= CONFIGURATION =================
# UPDATE THIS to your latest filtered model
MODEL_PATH = "eeg_model_v8_filtered.pkl" 

WINDOW_SECONDS = 4      # Must match training
FS = 256                # Sampling rate
BUFFER_LENGTH = WINDOW_SECONDS * FS
PREDICT_EVERY = 0.2     # Predict 5 times a second (fast)
# =================================================

print(f"1. Loading Model: {MODEL_PATH}...")
clf = joblib.load(MODEL_PATH)

print("2. Looking for Muse EEG stream...")
streams = resolve_streams()
eeg_stream = next((s for s in streams if s.type() == 'EEG'), None)
if not eeg_stream:
    raise RuntimeError("No EEG stream found! (Did you run 'muselsl stream'?)")

inlet = StreamInlet(eeg_stream)

info = StreamInfo('FocusMarkers', 'Markers', 1, 0, 'string')
outlet = StreamOutlet(info)
print("3. Connected! Streaming 'Focus'/'Relax' markers...")

eeg_buffer = np.zeros((BUFFER_LENGTH, 4)) 
last_predict_time = time.time()

# --- 1. DEFINE NOTCH FILTER (CRITICAL) ---
def apply_notch_filter(data, fs=256, freq=50.0, Q=30):
    b, a = iirnotch(freq, Q, fs)
    return filtfilt(b, a, data)

# --- 2. FEATURE EXTRACTION ---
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
    chunk, timestamps = inlet.pull_chunk(timeout=0.0, max_samples=128)
    
    if chunk:
        chunk_data = np.array(chunk)[:, :4] 
        eeg_buffer = np.roll(eeg_buffer, -len(chunk_data), axis=0)
        eeg_buffer[-len(chunk_data):, :] = chunk_data
        
        if time.time() - last_predict_time >= PREDICT_EVERY:
            
            # 1. PREPARE DATA
            feat_vector = []
            
            # 2. FILTER & EXTRACT per channel
            for ch in range(4):
                # Grab raw channel data
                raw_channel = eeg_buffer[:, ch]
                
                # APPLY NOTCH FILTER (Matches Training)
                clean_channel = apply_notch_filter(raw_channel)
                
                # EXTRACT FEATURES
                feat_vector.extend(extract_features(clean_channel, FS))
            
            # 3. PREDICT
            prediction = clf.predict([feat_vector])[0]
            
            # 4. SEND
            marker = "Focus" if prediction == 1 else "Relax"
            outlet.push_sample([marker])
            
            print(f"State: {marker}")
            last_predict_time = time.time()