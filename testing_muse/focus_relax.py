"""
Muse real-time EEG + blink detection.
Single blink  -> send LEFT  to Unity
Double blink  -> send RIGHT to Unity
"""

from pylsl import StreamInlet, resolve_byprop
import numpy as np
import pyqtgraph as pg
from pyqtgraph.Qt import QtWidgets, QtCore
import sys
import socket
import time

# -------------------------------------------------------------------------
# UDP setup (Python -> Unity)
# -------------------------------------------------------------------------
UDP_IP = "127.0.0.1"
UDP_PORT = 5005
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

def send_command(cmd):
    data = cmd.encode("utf-8")
    sock.sendto(data, (UDP_IP, UDP_PORT))
    print("Sent command:", cmd)

# -------------------------------------------------------------------------
# Connect Muse EEG
# -------------------------------------------------------------------------
print("Searching Muse EEG stream...")
streams = resolve_byprop('type', 'EEG', timeout=10)
if not streams:
    raise RuntimeError("Can't find Muse EEG stream.")
inlet = StreamInlet(streams[0])
print("Muse EEG Stream Found!")

# -------------------------------------------------------------------------
# EEG setup
# -------------------------------------------------------------------------
channels = ['TP9', 'AF7', 'AF8', 'TP10', 'AUX']
buffer_len = 5.0          # seconds visible in the window
sampling_rate = 256       # Hz
n_channels = len(channels)
n_samples = int(buffer_len * sampling_rate)

eeg_buffer = np.zeros((n_channels, n_samples))
time_axis = np.linspace(-buffer_len, 0, n_samples)

# Choose which channel for blink detection, here TP9 (index 0)
blink_channel_index = 0

# Blink detection parameters
blink_threshold = 120.0        # µV or raw units; adjust for your data
min_blink_interval = 0.25      # seconds, ignore too-fast repeats
double_blink_window = 0.7      # seconds, 2 blinks within this = double blink

last_sample_over = False       # was previous sample above threshold?
last_blink_time = 0.0
pending_single = False         # we saw a blink, waiting to see if it becomes double
single_blink_time = 0.0

def process_blink(sample_value, sample_time):
    """
    Simple blink detector on one channel.
    Returns: "LEFT", "RIGHT" or None
    """
    global last_sample_over, last_blink_time
    global pending_single, single_blink_time

    command = None
    over = abs(sample_value) > blink_threshold

    # Rising edge: we just crossed the threshold
    if over and not last_sample_over:
        if sample_time - last_blink_time > min_blink_interval:
            last_blink_time = sample_time

            if pending_single and (sample_time - single_blink_time) < double_blink_window:
                # Second blink within window -> double blink -> RIGHT
                pending_single = False
                command = "RIGHT"
            else:
                # First blink; maybe single, maybe start of a double
                pending_single = True
                single_blink_time = sample_time

    # If we had a pending single blink and enough time passed with no second blink
    if pending_single and (sample_time - single_blink_time) >= double_blink_window:
        pending_single = False
        command = "LEFT"

    last_sample_over = over
    return command

# -------------------------------------------------------------------------
# PyQtGraph window
# -------------------------------------------------------------------------
app = QtWidgets.QApplication(sys.argv)
pg.setConfigOptions(antialias=True)

main = QtWidgets.QWidget()
main.setWindowTitle("Muse EEG + Blink control")

layout = QtWidgets.QVBoxLayout(main)
glw = pg.GraphicsLayoutWidget()
layout.addWidget(glw)

plots = []
curves = []
colors = ['c', 'orange', 'g', 'r', 'm']

for i, ch in enumerate(channels):
    p = glw.addPlot()
    p.setLabel('left', ch)
    p.setLabel('bottom', 'Time', 's')
    p.showGrid(x=True, y=True, alpha=0.3)
    p.setXRange(-buffer_len, 0)
    p.enableAutoRange('y', True)

    curve = p.plot(time_axis, eeg_buffer[i], pen=colors[i])
    curves.append(curve)
    plots.append(p)
    glw.nextRow()

main.resize(1000, 800)
main.show()

running = True

def update():
    global eeg_buffer

    if not running:
        return

    max_samples = int(sampling_rate * 0.05)
    samples, timestamps = inlet.pull_chunk(timeout=0.0, max_samples=max_samples)

    if timestamps:
        samples = np.array(samples).T
        n_new = samples.shape[1]

        if n_new >= n_samples:
            eeg_buffer = samples[:, -n_samples:]
        else:
            eeg_buffer = np.roll(eeg_buffer, -n_new, axis=1)
            eeg_buffer[:, -n_new:] = samples

        # Blink detection on each new sample of the chosen channel
        blink_channel_values = samples[blink_channel_index]
        for val, ts in zip(blink_channel_values, timestamps):
            cmd = process_blink(val, ts)
            if cmd is not None:
                send_command(cmd)

        # Update plots
        for i in range(n_channels):
            curves[i].setData(time_axis, eeg_buffer[i])

timer = QtCore.QTimer()
timer.timeout.connect(update)
timer.start(20)

sys.exit(app.exec_())
