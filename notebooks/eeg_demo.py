import mne
import numpy as np
import matplotlib.pyplot as plt

# Load sample dataset
data_path = mne.datasets.sample.data_path(download=True)

raw_path = data_path / 'MEG' / 'sample' / 'sample_audvis_filt-0-40_raw.fif'

raw = mne.io.read_raw_fif(raw_path, preload=True)

# Keep EEG only
raw.pick_types(meg=False, eeg=True)

# Filter general EEG band
raw.filter(1., 40.)

# Extract alpha band (8–12 Hz)
alpha = raw.copy().filter(8., 12.)

# Get data (channels x time)
data = alpha.get_data()

# Compute power (mean squared signal)
alpha_power = np.mean(data**2, axis=0)

# Create time vector
times = raw.times

# Plot alpha power over time
plt.figure(figsize=(10, 4))

plt.plot(times, alpha_power)

plt.xlabel("Time (s)")
plt.ylabel("Alpha Power")
plt.title("EEG Alpha Power Over Time")

plt.tight_layout()

# Save figure
plt.savefig("figures/alpha_power.png", dpi=300)

# Show figure
plt.show()