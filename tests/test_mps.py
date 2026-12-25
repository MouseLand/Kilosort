"""Tests for sorting on Apple GPUs (device 'mps'). None of them download data."""

import numpy as np
import pytest
import torch

from kilosort import run_kilosort
from kilosort.clustering_qr import nearest_neighbors, neigh_mat
from kilosort.preprocessing import get_drift_matrix, get_highpass_filter
from kilosort.spikedetect import extract_snippets
from kilosort.utils import to_device, torch_version


needs_mps = pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason='needs an Apple GPU'
    )
new_torch = pytest.mark.skipif(
    torch_version() < (2, 13), reason='needs PyTorch 2.13 or later'
    )
DEVICES = ['cpu', pytest.param('mps', marks=needs_mps)]


class TestToDevice:

    @pytest.mark.parametrize('dtype', ['float64', 'float32', 'int64', 'bool'])
    def test_dtype_is_kept_on_cpu(self, dtype):
        x = np.arange(4).astype(dtype)
        y = to_device(x, torch.device('cpu'))
        assert y.dtype == torch.from_numpy(x).dtype
        assert np.array_equal(y.numpy(), x)

    @needs_mps
    def test_float64_becomes_float32_on_mps(self):
        y = to_device(np.arange(4) / 3, torch.device('mps'))
        assert y.device.type == 'mps'
        assert y.dtype == torch.float32
        assert to_device(np.arange(4), 'mps').dtype == torch.int64


class TestNearestNeighbors:
    rng = np.random.default_rng(0)
    X = rng.standard_normal((900, 12)).astype('float32')

    @pytest.mark.parametrize('device', DEVICES)
    def test_matches_brute_force(self, device):
        Xsub = self.X[::3]
        d = ((self.X[:, np.newaxis].astype('float64') - Xsub)**2).sum(-1)
        kn = nearest_neighbors(self.X, Xsub, 10, device, batch_size=128)
        assert np.array_equal(kn, np.argsort(d, 1)[:, :10])

    @needs_mps
    def test_neigh_mat(self):
        # Each spike has 10 neighbors, minus itself if it is in the subset.
        kn, M = neigh_mat(torch.from_numpy(self.X), nskip=3, n_neigh=10, device='mps')
        n = np.asarray(M.sum(1)).flatten()
        assert kn.shape == (900, 10) and M.shape == (900, 300)
        assert np.all(n[::3] == 9)
        assert np.all(np.delete(n, np.s_[::3]) == 10)


@needs_mps
def test_highpass_filter_matches_cpu():
    a = get_highpass_filter(device=torch.device('mps')).cpu()
    b = get_highpass_filter(device=torch.device('cpu'))
    assert torch.equal(a, b)


@needs_mps
def test_drift_matrix_matches_cpu():
    yc = np.arange(16) * 20.
    ops = {'yblk': None, 'nblocks': 1, 'settings': {'sig_interp': 20},
           'probe': {'xc': np.zeros(16), 'yc': yc}}
    M = []
    for device in ('cpu', 'mps'):
        ops['iKxx'] = torch.eye(16, device=device).to(
            torch.float64 if device == 'cpu' else torch.float32)
        M.append(get_drift_matrix(ops, np.array([7.5]), device=device).cpu())
    assert torch.allclose(M[0].float(), M[1], atol=1e-6)


@needs_mps
def test_snippets_match_cpu():
    """Isolated peaks are found by counting, which must not depend on rounding."""
    rng = np.random.default_rng(0)
    X = torch.zeros((96, 60000))
    X[rng.integers(0, 96, 4000), rng.integers(100, 59900, 4000)] = -20
    a = extract_snippets(X, 61, 20, 6, device=torch.device('cpu'))
    b = extract_snippets(X.to('mps'), 61, 20, 6, device=torch.device('mps'))
    assert len(a) > 100
    assert torch.equal(a, b.cpu())


def simulate(path, n_channels=16, n_units=6, seconds=60, fs=30000, seed=0):
    """Noise plus units with known spike times, saved as an int16 binary file."""
    rng = np.random.default_rng(seed)
    n = seconds * fs
    X = rng.standard_normal((n, n_channels)) * 10
    t = np.arange(61)
    xc = np.tile([0., 32.], n_channels // 2)
    yc = np.repeat(np.arange(n_channels // 2) * 20., 2)
    times = []
    for i in range(n_units):
        width = rng.uniform(3, 6)
        wav = -np.exp(-(t - 20)**2 / (2 * width**2))
        wav += 0.4 * np.exp(-(t - 20 - 3*width)**2 / (2 * (2*width)**2))
        d2 = (xc - rng.uniform(0, 32))**2 + (yc - (i + 0.5) * yc.max() / n_units)**2
        waveform = 150 * wav[:, np.newaxis] * np.exp(-d2 / (2 * 25**2))
        st = np.cumsum(rng.integers(100, 6000, 2 * n // 3000))
        st = st[st < n - 100]
        X[st[:, np.newaxis] + t - 20] += waveform
        times.append(st)
    X.astype('int16').tofile(path)
    probe = {'chanMap': np.arange(n_channels), 'xc': xc, 'yc': yc,
             'kcoords': np.zeros(n_channels), 'n_chan': n_channels}
    return times, probe


@needs_mps
@new_torch
def test_sort(tmp_path):
    """A complete sort on the Apple GPU finds the simulated units."""
    times, probe = simulate(tmp_path / 'data.bin')
    out = run_kilosort(
        settings={'n_chan_bin': 16, 'nblocks': 1}, probe=probe,
        filename=tmp_path / 'data.bin', results_dir=tmp_path / 'ks4',
        device=torch.device('mps')
        )
    st, clu = out[1][:, 0], out[2]
    for true in times:
        found = 0
        for c in np.unique(clu):
            s = np.sort(st[clu == c])
            j = np.clip(np.searchsorted(s, true), 1, len(s) - 1)
            hit = (np.minimum(abs(s[j] - true), abs(s[j-1] - true)) <= 15).sum()
            found = max(found, hit / (len(true) + len(s) - hit))
        assert found > 0.9


@needs_mps
def test_old_torch_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(torch, '__version__', '2.8.0')
    _, probe = simulate(tmp_path / 'data.bin', seconds=1)
    with pytest.raises(ValueError, match='PyTorch 2.13'):
        run_kilosort(
            settings={'n_chan_bin': 16}, probe=probe,
            filename=tmp_path / 'data.bin', results_dir=tmp_path / 'ks4',
            device=torch.device('mps')
            )
