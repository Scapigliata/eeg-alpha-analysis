import mne
import matplotlib.pyplot as plt

# Load sample dataset (built into MNE)
from mne.datasets import sample
data_path = sample.data_path()
raw_path = data_path + '/MEG/sample/sample_audvis_filt-0-40_raw.fif'

raw = mne.io.read_raw_fif(raw_path, preload=True)

# Pick EEG channels only
raw.pick_types(meg=False, eeg=True)

print(raw)

# Plot raw signal
raw.plot(duration=5, n_channels=10)

# Apply bandpass filter (1–40 Hz typical EEG range)
raw_filtered = raw.copy().filter(1., 40.)

# Plot filtered signal
raw_filtered.plot(duration=5, n_channels=10)

# Optional: Power spectral density (important EEG visualization)
raw.compute_psd().plot()