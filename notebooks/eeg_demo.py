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

from mne.time_frequency import psd_array_welch

# Get EEG data
data = raw.get_data()

# Compute PSD using Welch's method
psds, freqs = psd_array_welch(
    data,
    sfreq=raw.info['sfreq'],
    fmin=1,
    fmax=40,
    n_fft=2048
)

# Average across channels
mean_psd = psds.mean(axis=0)

# Plot frequency spectrum
plt.figure(figsize=(10, 4))

plt.plot(freqs, mean_psd)

plt.xlabel("Frequency (Hz)")
plt.ylabel("Power Spectral Density")
plt.title("EEG Power Spectrum")

plt.tight_layout()

plt.savefig("figures/power_spectrum.png", dpi=300)

plt.show()