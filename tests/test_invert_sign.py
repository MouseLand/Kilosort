import numpy as np
import pytest
import torch

import importlib

rk = importlib.import_module('kilosort.run_kilosort')


def _make_ops(filename, invert_sign):
    n_chan = 4
    return {
        'filename': filename,
        'data_dtype': 'int16',
        'do_CAR': False,
        'invert_sign': invert_sign,
        'probe': {'chanMap': np.arange(n_chan), 'xc': np.zeros(n_chan),
                  'yc': np.arange(n_chan, dtype=float)},
        'settings': {
            'n_chan_bin': n_chan, 'fs': 30000, 'batch_size': 1000, 'nt': 61,
            'nt0min': 20, 'tmin': 0, 'tmax': np.inf, 'artifact_threshold': np.inf,
            'shift': None, 'scale': None, 'batch_downsampling': 1,
        },
        'preprocessing': {'hp_filter': None, 'whiten_mat': None},
    }


@pytest.mark.parametrize('invert_sign', [True, False])
def test_drift_corrected_bfile_keeps_invert_sign(tmp_path, monkeypatch, invert_sign):
    """The BinaryFiltered returned by compute_drift_correction is used for
    spike detection, saving templates, etc, so it must honor `invert_sign`."""
    filename = tmp_path / 'data.bin'
    np.zeros((2000, 4), dtype='int16').tofile(filename)
    ops = _make_ops(filename, invert_sign)

    def fake_run(ops, bfile, **kwargs):
        ops['dshift'] = np.zeros((1, 1))
        return ops, None
    monkeypatch.setattr(rk.datashift, 'run', fake_run)

    ops, bfile, _ = rk.compute_drift_correction(ops, torch.device('cpu'))
    assert bfile.invert_sign == invert_sign
