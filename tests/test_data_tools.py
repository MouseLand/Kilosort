import numpy as np

from kilosort import io
from kilosort.data_tools import get_spike_waveforms


def test_spike_waveforms_tmin(tmp_path, torch_device):
    # Spike times in spike_times.npy count from the start of the binary file,
    # also when sorting started at tmin > 0.
    n_chan, n_samples, fs = 4, 5000, 1000
    spike_time, chan = 2500, 1
    data = np.zeros((n_samples, n_chan), dtype='int16')
    data[spike_time, chan] = 100
    filename = tmp_path / 'data.bin'
    data.tofile(filename)
    np.save(tmp_path / 'whitening_mat_inv.npy', np.eye(n_chan, dtype='float32'))

    for tmin in [0.0, 1.0]:
        bfile = io.BinaryFiltered(
            filename, n_chan, fs=fs, tmin=tmin, do_CAR=False, device=torch_device
            )
        waves = get_spike_waveforms([spike_time], tmp_path, bfile=bfile)
        assert waves.shape == (n_chan, bfile.nt, 1)
        # Peak is at the same position as in the templates.
        assert waves[chan,:,0].argmax() == bfile.nt0min
        assert waves[chan,:,0].max() > 90
