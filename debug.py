import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import welch, butter, filtfilt

# CONFIGURATION
csv_path = "data_v4_debug.csv" 
relax_id = 33041
focus_id = 33042
ignore_id = 33024
fs = 256

# 1. Define Filter Function (Crucial for scaling)
def bandpass_filter(data, lowcut=1.0, highcut=50.0, fs=256, order=4):
    """
    Removes DC offset (0Hz) and high freq noise.
    Makes the graph readable.
    """
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    return filtfilt(b, a, data)

print(f"Loading {csv_path} for diagnosis...")
df = pd.read_csv(csv_path, low_memory=False)

# 2. Robust ID Cleaning
def clean_id(x):
    try:
        x = str(x)
        if ':' in x:
            x = x.split(':')[0]
        return int(float(x)) 
    except:
        return np.nan

df['Event Id'] = df['Event Id'].apply(clean_id)
df.loc[df["Event Id"] == ignore_id, "Event Id"] = np.nan
df['Event Id'] = df['Event Id'].ffill().fillna(0).astype(int)

# 3. Separate Data
raw_relax = df[df['Event Id'] == relax_id][['TP9', 'AF7', 'AF8', 'TP10']].values
raw_focus = df[df['Event Id'] == focus_id][['TP9', 'AF7', 'AF8', 'TP10']].values

print(f"Relax Samples: {len(raw_relax)}, Focus Samples: {len(raw_focus)}")

if len(raw_relax) == 0 or len(raw_focus) == 0:
    print("ERROR: No data found for one of the IDs. Check your CSV labels!")
    exit()

# 4. Apply Filter (The Fix)
# We filter each channel individually before PSD
clean_relax = np.array([bandpass_filter(raw_relax[:, i]) for i in range(4)]).T
clean_focus = np.array([bandpass_filter(raw_focus[:, i]) for i in range(4)]).T

def get_average_psd(data, fs):
    if len(data) < fs: return None, None
    freqs, psd = welch(data.T, fs, nperseg=fs) 
    mean_psd = np.mean(psd, axis=0)
    return freqs, mean_psd

f_relax, p_relax = get_average_psd(clean_relax, fs)
f_focus, p_focus = get_average_psd(clean_focus, fs)

# 5. Plotting with ZOOM
plt.figure(figsize=(10, 6))
plt.plot(f_relax, p_relax, label='Relax', color='blue', linewidth=2)
plt.plot(f_focus, p_focus, label='Focus', color='red', linewidth=2)

# ZOOM FIX 
plt.xlim(4, 40)   # Focus on Theta/Alpha/Beta range
plt.ylim(0, 5)   # Force Y-axis to small values (adjust to 100 if lines go off top)

plt.xlabel('Frequency (Hz)')
plt.ylabel('Power (uV^2/Hz)')
plt.title('Brainwave Comparison (Filtered & Zoomed)')
plt.legend()
plt.grid(True, which='both', linestyle='--')

# Highlight Alpha
plt.axvspan(8, 12, color='blue', alpha=0.1, label='Alpha')
plt.axvspan(13, 30, color='red', alpha=0.1, label='Beta')

print("Generating Plot...")
plt.show()