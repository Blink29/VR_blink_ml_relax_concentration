from pylsl import StreamInlet, resolve_streams, StreamOutlet, StreamInfo
import numpy as np
import time
from scipy.signal import iirnotch, butter, filtfilt

print("Looking for an EEG stream...")
streams = resolve_streams()
eeg_stream = next((s for s in streams if s.type() == 'EEG'), None)
if not eeg_stream:
    raise RuntimeError("No EEG stream found!")

inlet = StreamInlet(eeg_stream)
info = StreamInfo('BlinkMarkers', 'Markers', 1, 0, 'string')
outlet = StreamOutlet(info)
print("Connected! Stabilizing signal...")

buffer_length = 200  # Number of samples for baseline
eeg_buffer = np.zeros((buffer_length, 5))  # 5 channels [TP9, AF7, AF8, TP10, AUX]

cooldown = 0.8  # seconds between blinks
last_blink_time = 0
blink_detected = False

fs = int(eeg_stream.nominal_srate())  # sampling rate

# Notch filter to remove mains hum (50 Hz)
notch_freq = 50
Q = 30
b_notch, a_notch = iirnotch(notch_freq, Q, fs)

# Low-pass filter < 4 Hz to isolate blink signal
b_lp, a_lp = butter(2, 4 / (fs / 2), btype='low')

while True:
    sample, timestamp = inlet.pull_sample()
    if sample:
        sample = np.array(sample)

        # Update buffer
        eeg_buffer = np.roll(eeg_buffer, -1, axis=0)
        eeg_buffer[-1] = sample

        # Baseline subtraction
        baseline = np.mean(eeg_buffer, axis=0)
        clean_sample = sample - baseline

        # Take forehead channels (AF7=1, AF8=2) and apply filters
        forehead = clean_sample[[1, 2]]

        # Notch filter
        forehead = filtfilt(b_notch, a_notch, np.vstack([eeg_buffer[:, [1, 2]]]).T, axis=1)[:, -1]

        # Low-pass filter to isolate blink component
        forehead_lp = filtfilt(b_lp, a_lp, np.vstack([eeg_buffer[:, [1, 2]]]).T, axis=1)[:, -1]

        # Average the two channels
        forehead_val = np.mean(forehead_lp)

        # Adaptive threshold: 3× standard deviation of recent buffer
        std_val = np.std(eeg_buffer[:, [1, 2]])
        threshold = 3 * std_val

        current_time = time.time()

        # Rising-edge detection with cooldown
        if abs(forehead_val) > threshold and not blink_detected:
            if current_time - last_blink_time > cooldown:
                print(f" >>> BLINK! <<< | Value: {forehead_val:.2f} µV")
                outlet.push_sample(['blink'])
                last_blink_time = current_time
                blink_detected = True
        elif abs(forehead_val) < threshold / 2:
            blink_detected = False  # reset when signal goes below half threshold
