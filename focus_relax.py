from pylsl import StreamInlet, resolve_streams, StreamOutlet, StreamInfo
import numpy as np
import time
from scipy.signal import welch, iirnotch, butter, filtfilt

print("🔍 Searching EEG stream...")
streams = resolve_streams()
eeg_stream = next((s for s in streams if s.type() == 'EEG'), None)

if not eeg_stream:
    raise RuntimeError("No EEG stream found!")

inlet = StreamInlet(eeg_stream)

# LSL Output marker stream
info = StreamInfo('MentalState', 'Markers', 1, 0, 'string')
outlet = StreamOutlet(info)

fs = int(eeg_stream.nominal_srate())  # typically 256Hz
window_size = fs * 2  # 2-second analysis window
channels = 4

buffer = np.zeros((window_size, channels))

# Notch filter to remove mains hum (50 Hz)
notch_freq = 50
Q = 30
b_notch, a_notch = iirnotch(notch_freq, Q, fs)

# Low-pass filter < 30 Hz to remove high-frequency noise
b_lp, a_lp = butter(2, 30 / (fs / 2), btype='low')

def compute_band_power(data, fs):
    freqs, psd = welch(data, fs, nperseg=256)
    alpha = np.trapz(psd[(freqs >= 8) & (freqs <= 12)])
    beta = np.trapz(psd[(freqs >= 13) & (freqs <= 30)])
    return alpha, beta

print("🚀 Running real-time band power classifier")

while True:
    sample, _ = inlet.pull_sample()
    if sample:
        sample = np.array(sample[:channels])

        # Update buffer
        buffer = np.roll(buffer, -1, axis=0)
        buffer[-1] = sample

        # Apply filters to the entire buffer
        filtered_buffer = filtfilt(b_notch, a_notch, buffer, axis=0)
        filtered_buffer = filtfilt(b_lp, a_lp, filtered_buffer, axis=0)

    if int(time.time() * 10) % 20 == 0:  # every 2 seconds
        alpha_vals = []
        beta_vals = []

        for ch in range(channels):
            alpha, beta = compute_band_power(filtered_buffer[:, ch], fs)
            alpha_vals.append(alpha)
            beta_vals.append(beta)

        alpha_avg = np.mean(alpha_vals)
        beta_avg = np.mean(beta_vals)

        ratio = beta_avg / (alpha_avg + 1e-6)

        state = "FOCUS" if ratio > 1.2 else "RELAX"  # threshold can be tuned

        print(f"α={alpha_avg:.4f}, β={beta_avg:.4f}, ratio={ratio:.2f} → {state}")

        outlet.push_sample([state])

        time.sleep(2)
