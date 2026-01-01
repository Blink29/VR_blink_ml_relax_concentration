import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import welch 
from scipy.integrate import cumulative_trapezoid

# ========= CONFIGURE ==========
csv_path = "data_v4_debug_2.csv"  # Point this to your latest large dataset
fs = 256                          # Sampling rate
# ==============================

def clean_event_id(event):
    if isinstance(event, str):
        event = event.split(":")[0]
    try:
        return int(event)
    except:
        return np.nan

print(f"Loading {csv_path}...")
df = pd.read_csv(csv_path, low_memory=False)

# Clean Data (same as before)
df["Event Id"] = df["Event Id"].apply(clean_event_id)
df["Event Id"] = df["Event Id"].ffill().fillna(0).astype(int)

# Filter for only relevant rows (Relax or Focus)
mask = df["Event Id"].isin([33041, 33042])
data = df.loc[mask, ["TP9", "AF7", "AF8", "TP10"]].values

if len(data) == 0:
    print("Error: No valid Relax/Focus data found in file.")
    exit()

print(f"Analyzing {len(data)} samples of EEG data...")

# --- CALCULATE ENERGY (PSD) ---
# nperseg=fs*2 gives us 0.5Hz resolution
freqs, psd = welch(data.T, fs, nperseg=fs*2) 
# psd shape is (4, frequencies)

# Average across the 4 channels to get a "Global" view
mean_psd = np.mean(psd, axis=0)

# --- CALCULATE CUMULATIVE ENERGY ---
# Integration (Area under the curve)
total_energy = np.trapz(mean_psd, freqs)
cumulative_energy = cumulative_trapezoid(mean_psd, freqs, initial=0)
normalized_energy = cumulative_energy / total_energy

# --- FIND "EDGES" (Where the signal ends) ---
# Find frequency where 90%, 95%, and 99% of energy is contained
def find_edge_freq(percent):
    idx = np.where(normalized_energy >= percent)[0][0]
    return freqs[idx]

sef_90 = find_edge_freq(0.90)
sef_95 = find_edge_freq(0.95)
sef_99 = find_edge_freq(0.99)

print("-" * 40)
print(f"TOTAL SIGNAL ENERGY: {total_energy:.2f} uV^2")
print("-" * 40)
print(f"90% of signal is below: {sef_90:.2f} Hz")
print(f"95% of signal is below: {sef_95:.2f} Hz  <-- Standard Cutoff")
print(f"99% of signal is below: {sef_99:.2f} Hz")
print("-" * 40)

if sef_95 < 20:
    print("WARNING: Signal is very low frequency. Mostly artifacts or sleep?")
elif sef_95 > 50:
    print("WARNING: Signal has high frequency noise (EMG/Mains hum).")
else:
    print("STATUS: Signal bandwidth looks healthy (Typical EEG is < 40-50Hz).")

# --- PLOT ---
plt.figure(figsize=(10, 6))

# Plot 1: Power Spectrum
plt.subplot(2, 1, 1)
plt.plot(freqs, mean_psd, color='black')
plt.title('Power Spectral Density (Where the Energy is)')
plt.ylabel('Power (uV^2/Hz)')
plt.xlim(0, 60)
plt.grid(True, alpha=0.3)
plt.axvline(sef_95, color='red', linestyle='--', label=f'95% Edge ({sef_95:.1f}Hz)')
plt.legend()

# Plot 2: Cumulative Energy
plt.subplot(2, 1, 2)
plt.plot(freqs, normalized_energy * 100, color='blue')
plt.title('Cumulative Energy %')
plt.ylabel('Energy (%)')
plt.xlabel('Frequency (Hz)')
plt.xlim(0, 60)
plt.ylim(0, 105)
plt.grid(True, alpha=0.3)

# Draw lines for 95%
plt.axhline(95, color='red', linestyle='--')
plt.axvline(sef_95, color='red', linestyle='--')
plt.text(sef_95 + 1, 90, f"Signal Effectively Ends Here", color='red')

plt.tight_layout()
plt.show()