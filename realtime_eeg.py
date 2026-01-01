from pylsl import StreamInlet, resolve_streams, StreamOutlet, StreamInfo
import numpy as np
import time
import joblib

# Load trained RF model
model = joblib.load("eeg_focus_relax_model.pkl")

print("🔍 Searching EEG stream...")
streams = resolve_streams()
inlet = StreamInlet(streams[0])

# Unity output stream
info = StreamInfo('MentalState', 'Markers', 1, 0, 'string')
outlet = StreamOutlet(info)

# Settings
fs = int(inlet.info().nominal_srate())  # ~256Hz for Muse
window_size = fs * 2  # 2 seconds like training
channels = 4

buffer = np.zeros((window_size, channels))

print("🚀 Real-time model running (RAW INPUT LIKE TRAINING)")

while True:
    sample, _ = inlet.pull_sample()
    if sample:
        buffer = np.roll(buffer, -1, axis=0)
        buffer[-1] = sample[:channels]

    # Predict every 2 sec chunk
    if int(time.time() * 10) % 20 == 0:  # every 2 seconds
        flat = buffer.flatten().reshape(1, -1)
        pred = model.predict(flat)[0]

        state = "FOCUS" if pred == 1 else "RELAX"
        print("🧠 Prediction:", state)

        outlet.push_sample([state])

        time.sleep(2)  # avoid spamming
