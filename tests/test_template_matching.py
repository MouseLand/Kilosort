"""Tests for wide subtraction in template matching (settings['wide_subtraction'], issue #792).

Synthetic data, CPU (or GPU with --gpu), no downloads: a template whose true waveform extends beyond its own
channels, as for a back-propagating spike. Kilosort's matching subtracts the template on its own channels only, so
the extension stays in the residual, where another template would match it (a "shadow" unit). With the measured
extension E, the matching removes the spike whole, and a subtraction never raises the residual's energy (the guard;
barring exact score ties, see run_matching).
"""
import numpy as np
import pytest
import torch
from torch.nn.functional import conv1d, max_pool1d

from kilosort import template_matching as tm

NT, NPC, NCH = 61, 6, 64


def _ops(device, Th=6.0):
    g = torch.Generator().manual_seed(0)
    W = torch.linalg.qr(torch.randn(NT, NPC, generator=g))[0].T.contiguous().to(device)    # orthonormal PCs
    xc = np.tile([0.0, 32.0], NCH // 2).astype(np.float32)
    yc = np.repeat(np.arange(NCH // 2) * 15.0, 2).astype(np.float32)
    kcoords = np.zeros(NCH, dtype=np.float32)
    return dict(nt=NT, wPCA=W, Th_learned=Th, max_peels=100, xc=xc, yc=yc, kcoords=kcoords, Nchan=NCH,
                settings=dict(wide_subtraction=True, wide_subtraction_passes=1))


def _templates(device):
    """U: one template on 4 own channels. true: the same unit's waveform, also on 6 more channels (the extension)."""
    g = torch.Generator().manual_seed(1)
    U = torch.zeros(1, NPC, NCH)
    U[0, :, 20:24] = torch.randn(NPC, 4, generator=g) * 3
    true = U.clone()
    true[0, :, 24:30] = torch.randn(NPC, 6, generator=g) * 2
    return U.to(device), true.to(device)


def _wave(ops, V):
    """Time-domain waveforms (n, Nchan, nt) of templates V (n, n_pcs, Nchan)."""
    return torch.einsum('kpc, pt -> kct', V, ops['wPCA'])


def _batch(ops, true, n_spikes=20, noise=0.3, seed=2):
    """A padded batch: spikes of `true` at known times plus white noise, in Kilosort's (Nchan, time) layout."""
    g = torch.Generator().manual_seed(seed)
    dev = true.device
    n = 2 * NT + n_spikes * 3 * NT
    X = noise * torch.randn(NCH, n, generator=g).to(dev)
    wave = _wave(ops, true)[0]                                   # (Nchan, nt)
    times = NT + 30 + 3 * NT * np.arange(n_spikes)
    for t in times:
        X[:, t - NT // 2: t + NT // 2 + 1] += wave
    return X, times


def _scores(ops, X, U):
    """Kilosort's matching scores (n_templates, time) of templates U in data X, computed as run_matching does."""
    B = conv1d(X.unsqueeze(1), ops['wPCA'].unsqueeze(1), padding=NT // 2)
    return torch.einsum('ijk, kjl -> il', U, B)


@pytest.fixture
def setup(torch_device):
    ops = _ops(torch_device)
    U, true = _templates(torch_device)
    return ops, U, true, torch_device


def test_prepare_matching_default_is_U(setup):
    ops, U, true, dev = setup
    assert torch.equal(tm.prepare_matching(ops, U), tm.prepare_matching(ops, U, U))


def test_ctc_is_the_score_change(torch_device):
    """prepare_matching(ops, U, V)[i, j, lag] is the change in template i's score when V[j] is subtracted at that lag,
    for every pair of templates, including different templates with overlapping channels (nonzero cross-terms)."""
    ops = _ops(torch_device)
    g = torch.Generator().manual_seed(4)
    U = torch.zeros(3, NPC, NCH)
    V = torch.zeros(3, NPC, NCH)
    for k in range(3):
        U[k, :, 10 + 4 * k: 16 + 4 * k] = torch.randn(NPC, 6, generator=g)
        V[k, :, 6 + 4 * k: 22 + 4 * k] = torch.randn(NPC, 16, generator=g)
    U, V = U.to(torch_device), V.to(torch_device)
    ctc = tm.prepare_matching(ops, U, V)
    t0, trange, tiwave = 3 * NT, torch.arange(-NT, NT + 1), torch.arange(-(NT // 2), NT // 2 + 1)
    for j in range(3):
        X = torch.zeros(NCH, 6 * NT, device=torch_device)
        X[:, t0 + tiwave] = _wave(ops, V[j:j + 1])[0]
        B = _scores(ops, X, U)
        assert torch.allclose(B[:, t0 + trange], ctc[:, j, :], atol=1e-4 * ctc.abs().max())
        assert ctc[:, j, :].abs().amax(1).gt(0).all()             # every pair overlaps: the cross-terms are tested


def test_extension_left_in_residual_without_E(setup):
    ops, U, true, dev = setup
    X, times = _batch(ops, true)
    ctc = tm.prepare_matching(ops, U)
    out = tm.run_matching(ops, X, U, ctc, device=dev)
    assert len(out) == 4                                       # Kilosort's return values, unchanged without E
    st, amps, th, Xres = out
    assert len(st) == len(times)
    ext = Xres[24:30].pow(2).sum() / X[24:30].pow(2).sum()
    assert ext > 0.5            # Kilosort's matching leaves most of the extension in the residual


def test_extension_removed_with_E(setup):
    ops, U, true, dev = setup
    X, times = _batch(ops, true)
    ctc = tm.prepare_matching(ops, U)
    E = true - U
    ctc_e = tm.prepare_matching(ops, U, E)
    st, amps, th, Xres, betas = tm.run_matching(ops, X, U, ctc, device=dev, E=E, ctc_e=ctc_e)
    assert len(st) == len(times)
    noise_only = 0.3 ** 2 * 6 * Xres.shape[1]
    assert Xres[24:30].pow(2).sum() < 1.5 * noise_only      # the extension is gone: noise is left
    assert torch.allclose(betas, amps, rtol=0.05)            # spikes that carry the extension get it at full scale


def test_guard_does_not_raise_residual(setup):
    """Spikes WITHOUT the extension (e.g. another unit's waveform shape): subtracting E would add an inverted copy;
    the guard scales it down so the residual energy does not grow."""
    ops, U, true, dev = setup
    X, times = _batch(ops, U)                                # the data hold U only, no extension
    ctc = tm.prepare_matching(ops, U)
    E = true - U
    ctc_e = tm.prepare_matching(ops, U, E)
    st0, _, _, Xres0 = tm.run_matching(ops, X, U, ctc, device=dev)
    st1, amps, _, Xres1, betas = tm.run_matching(ops, X, U, ctc, device=dev, E=E, ctc_e=ctc_e)
    assert len(st1) == len(st0)
    assert Xres1.pow(2).sum() <= Xres0.pow(2).sum() * 1.001
    assert torch.all(betas <= 0.5 * amps)


def _matching_recomputed(ops, X, U, E):
    """run_matching with E, written out the slow way: the scores are recomputed from the residual at every peel,
    instead of being updated with ctc and ctc_e after each subtraction."""
    W, Th = ops['wPCA'], ops['Th_learned']
    nm = (U ** 2).sum((1, 2))
    tiwave = torch.arange(-(NT // 2), NT // 2 + 1, device=X.device)
    Xres = X.clone()
    st, amps, betas = [], [], []
    for _ in range(ops['max_peels']):
        B = _scores(ops, Xres, U)
        Cf = torch.relu(B) ** 2 / nm[:, None]
        Cf[:, :NT] = 0
        Cf[:, -NT:] = 0
        Cfmax, imax = torch.max(Cf, 0)
        Cmax = max_pool1d(Cfmax[None, None], 2 * NT + 1, stride=1, padding=NT)[0, 0]
        iX = torch.nonzero((Cmax > Th ** 2) & ((Cmax - Cfmax).abs() < 1e-9))[:, 0]
        if len(iX) == 0:
            break
        iY = imax[iX]
        amp = (B[iY, iX] / nm[iY])[:, None]
        beta = torch.zeros_like(amp)
        for j in range(2):                                     # the two interleaved halves, as in run_matching
            ix, iy, a = iX[j::2, None], iY[j::2], amp[j::2]
            Xres[:, ix + tiwave] -= a * torch.einsum('ijk, jl -> kil', U[iy], W)
            wE = torch.einsum('ijk, jl -> kil', E[iy], W)
            ip = (Xres[:, ix + tiwave] * wE).sum((0, 2))[:, None]
            ee = (wE ** 2).sum((0, 2))[:, None].clamp(min=1e-12)
            b = torch.where(ip >= a * ee / 2, a, torch.minimum((ip / ee).clamp(min=0), a))
            Xres[:, ix + tiwave] -= b * wE
            beta[j::2] = b
        st.append(torch.stack([iX, iY], 1))
        amps.append(amp)
        betas.append(beta)
    return torch.cat(st), torch.cat(amps), Xres, torch.cat(betas)


def test_scores_follow_the_residual(torch_device):
    """Three templates with overlapping channels, whose extensions reach the other templates' channels, and spikes
    of different templates close in time: the scores that run_matching updates with ctc and ctc_e (nonzero
    cross-terms) give the same matches, amplitudes and extension scales (full and partial) as scores recomputed from
    the residual."""
    ops = _ops(torch_device)
    g = torch.Generator().manual_seed(5)
    U = torch.zeros(3, NPC, NCH)
    E = torch.zeros(3, NPC, NCH)
    for k in range(3):
        U[k, :, 14 + 6 * k: 20 + 6 * k] = torch.randn(NPC, 6, generator=g) * 2.5
        E[k, :, 8 + 6 * k: 14 + 6 * k] = torch.randn(NPC, 6, generator=g)
        E[k, :, 20 + 6 * k: 28 + 6 * k] = torch.randn(NPC, 8, generator=g)
    U, E = U.to(torch_device), E.to(torch_device)
    wU, wE = _wave(ops, U), _wave(ops, E)
    rng = np.random.default_rng(6)
    X = 0.3 * torch.randn(NCH, 2 * NT + 40 * 3 * NT, generator=g).to(torch_device)
    tiwave = torch.arange(-(NT // 2), NT // 2 + 1)
    for i in range(40):
        t = NT + 40 + 3 * NT * i
        for k, dt in zip(rng.permutation(3)[:2], (0, int(rng.integers(5, 25)))):   # two spikes, 5-24 samples apart
            ext = (1.0, 0.0, 0.5)[i % 3]                       # full, no and half extension: full and partial betas
            X[:, t + dt + tiwave] += rng.uniform(0.8, 1.2) * (wU[k] + ext * wE[k])
    ctc, ctc_e = tm.prepare_matching(ops, U), tm.prepare_matching(ops, U, E)
    st, amps, _, Xres, betas = tm.run_matching(ops, X, U, ctc, device=torch_device, E=E, ctc_e=ctc_e)
    st_r, amps_r, Xres_r, betas_r = _matching_recomputed(ops, X, U, E)
    assert torch.equal(st, st_r)
    assert torch.allclose(amps, amps_r, atol=1e-3)
    assert torch.allclose(betas, betas_r, atol=1e-3)
    assert torch.allclose(Xres, Xres_r, atol=1e-3)
    assert ((betas > 0.1) & (betas < 0.9 * amps)).any()       # the guard's partial scales are exercised


def _sums(ops, mean, N, std=0.3):
    """S and SS as waveform_sums gives them for N windows whose mean is `mean` (n_templates, Nchan, nt) and which
    vary around it like white noise of this std (a number, or one per channel): on the orthonormal PCs the windows'
    squared norms then average the mean's plus n_pcs * std^2."""
    std = torch.as_tensor(std, dtype=torch.float32, device=mean.device)
    norm2 = torch.einsum('kct, pt -> kpc', mean, ops['wPCA']).pow(2).sum(1)      # (n_templates, Nchan)
    return mean * N[:, None, None], N[:, None] * (norm2 + NPC * std ** 2)


def test_subtraction_templates_scale_and_support(setup):
    """Usub from measured sums: equals the true waveform's support (own + significant channels), scaled so that
    <U, Usub> = |U|^2 (the template's own score is zeroed after its match, as in Kilosort)."""
    ops, U, true, dev = setup
    N = torch.tensor([200.0], device=dev)
    g = torch.Generator().manual_seed(3)
    # the mean of 200 noisy spikes: the waveform plus noise of std 0.3 / sqrt(200) on every channel, which is
    # the floor that the channel threshold is measured from
    noise = 0.3 / np.sqrt(200) * torch.randn(1, NCH, NT, generator=g).to(dev)
    mean = _wave(ops, true) + noise
    S, SS = _sums(ops, mean, N)
    Usub = tm.subtraction_templates(ops, U, S, N, SS)
    assert torch.allclose((U * Usub).sum(), (U ** 2).sum(), rtol=1e-4)
    assert torch.allclose(Usub[0, :, 24:30], true[0, :, 24:30], rtol=0.05, atol=0.05)
    support = (Usub ** 2).sum(1)[0] > 0
    assert support[20:30].all() and not support[:20].any() and not support[30:].any()


def test_subtraction_templates_waveform_on_every_channel(torch_device):
    """A probe with few channels, all of which hold the unit's waveform: each channel's mean is compared with its
    own standard error, so all are kept. (A floor taken across the channels, such as their median norm, would be
    the waveform itself, and none would be.)"""
    n_chan = 12
    ops = _ops(torch_device)
    ops.update(xc=ops['xc'][:n_chan], yc=ops['yc'][:n_chan], kcoords=ops['kcoords'][:n_chan], Nchan=n_chan)
    g = torch.Generator().manual_seed(8)
    U = torch.zeros(1, NPC, n_chan)
    U[0, :, 4:8] = torch.randn(NPC, 4, generator=g) * 3
    true = U.clone()
    true[0, :, :4] = torch.randn(NPC, 4, generator=g) * 2
    true[0, :, 8:] = torch.randn(NPC, 4, generator=g) * 2
    U, true = U.to(torch_device), true.to(torch_device)
    N = torch.tensor([200.0], device=torch_device)
    mean = _wave(ops, true) + 0.3 / np.sqrt(200) * torch.randn(1, n_chan, NT, generator=g).to(torch_device)
    Usub = tm.subtraction_templates(ops, U, *_sums(ops, mean, N)[:1], N, _sums(ops, mean, N)[1])
    assert ((Usub ** 2).sum(1)[0] > 0).all()
    assert torch.allclose(Usub[0], true[0], rtol=0.05, atol=0.05)


def test_subtraction_templates_noisy_channel(setup):
    """A channel with 5x the noise of the others and none of the unit's waveform: its mean is 5x theirs, and so is
    its standard error, so it is not kept. The channels with the waveform and ordinary noise beside it are."""
    ops, U, true, dev = setup
    N = torch.tensor([200.0], device=dev)
    g = torch.Generator().manual_seed(9)
    std = torch.full((NCH,), 0.3)
    std[31] = 1.5                                              # 15 um beyond the extension (channels 24-29)
    mean = _wave(ops, true) + (std[:, None] / np.sqrt(200) * torch.randn(1, NCH, NT, generator=g)).to(dev)
    S, SS = _sums(ops, mean, N, std.to(dev))
    support = (tm.subtraction_templates(ops, U, S, N, SS) ** 2).sum(1)[0] > 0
    assert support[20:30].all() and not support[31]
    # the same mean, judged as if that channel's windows varied no more than the others', would keep it
    S, SS = _sums(ops, mean, N)
    assert ((tm.subtraction_templates(ops, U, S, N, SS) ** 2).sum(1)[0] > 0)[31]


@pytest.mark.parametrize('n_spikes', [50.0, 200.0, 5000.0])
def test_subtraction_templates_threshold_is_three_standard_errors(setup, n_spikes):
    """Two channels beside the extension, with the waveform at 2.6 and at 3.6 times the standard error of a mean of
    N windows of noise (0.3 * sqrt(n_pcs) / sqrt(N)): the first is dropped, the second kept, whatever N is."""
    ops, U, true, dev = setup
    se = 0.3 * NPC ** 0.5 / n_spikes ** 0.5
    faint = true.clone()
    faint[0, 0, 31], faint[0, 0, 33] = 2.6 * se, 3.6 * se     # on one PC, so these are the channels' norms
    N = torch.tensor([n_spikes], device=dev)
    S, SS = _sums(ops, _wave(ops, faint), N)
    support = (tm.subtraction_templates(ops, U, S, N, SS) ** 2).sum(1)[0] > 0
    assert support[20:30].all() and not support[31] and support[33]


def test_subtraction_templates_radius_and_shank(setup):
    """Channels with signal but more than WIDE_RADIUS_UM from the template's own channels, or on another shank,
    are not subtracted."""
    ops, U, true, dev = setup
    ops['yc'] = ops['yc'].copy()
    ops['kcoords'] = ops['kcoords'].copy()
    ops['yc'][40] = ops['yc'][20] + tm.WIDE_RADIUS_UM + 100    # far along the shank
    ops['kcoords'][30] = 1                                      # 15 um from channel 28, but on another shank
    signal = true.clone()
    signal[0, :, [30, 40]] = true[0, :, 24:26]
    N = torch.tensor([200.0], device=dev)
    g = torch.Generator().manual_seed(3)
    mean = _wave(ops, signal) + 0.3 / np.sqrt(200) * torch.randn(1, NCH, NT, generator=g).to(dev)
    S, SS = _sums(ops, mean, N)
    Usub = tm.subtraction_templates(ops, U, S, N, SS)
    support = (Usub ** 2).sum(1)[0] > 0
    assert support[20:30].all() and not support[30:].any() and not support[:20].any()


def test_subtraction_templates_falls_back_to_U(setup):
    ops, U, true, dev = setup
    mean = _wave(ops, true)
    few = torch.tensor([10.0], device=dev)                   # fewer spikes than WIDE_MIN_SPIKES
    assert torch.equal(tm.subtraction_templates(ops, U, *_sums(ops, mean, few)[:1], few, _sums(ops, mean, few)[1]), U)
    N = torch.tensor([200.0], device=dev)
    other = _wave(ops, -true)                                # disagrees with U on its own channels
    assert torch.equal(tm.subtraction_templates(ops, U, *_sums(ops, other, N)[:1], N, _sums(ops, other, N)[1]), U)
    none = torch.zeros(1, device=dev)                        # no spikes matched at all
    assert torch.equal(tm.subtraction_templates(ops, U, 0 * mean, none, torch.zeros(1, NCH, device=dev)), U)


def test_subtraction_templates_gate_on_own_channels(setup):
    """The first direction gate on its own: a mean without extension whose cosine with U on U's channels is 0.65
    (under WIDE_MIN_COS, but within the 60 degree test, whose limit is 0.5) keeps U; at 0.9 the mean is used."""
    ops, U, true, dev = setup
    N = torch.tensor([200.0], device=dev)
    g = torch.Generator().manual_seed(12)
    u = U[0, :, 20:24]
    v = torch.randn(NPC, 4, generator=g).to(dev)
    v = v - (v * u).sum() / (u * u).sum() * u                # orthogonal to U
    v = v * (u.norm() / v.norm())
    for cos, used in ((0.65, False), (0.9, True)):
        mix = torch.zeros_like(U)
        mix[0, :, 20:24] = cos * u + (1 - cos ** 2) ** 0.5 * v
        S, SS = _sums(ops, _wave(ops, mix), N)
        Usub = tm.subtraction_templates(ops, U, S, N, SS)
        assert torch.equal(Usub, U) != used
        if used:
            assert torch.allclose(Usub, mix / cos, rtol=1e-4, atol=1e-4)     # scaled so that <U, Usub> = |U|^2


def test_subtraction_templates_gate_on_the_extension(setup):
    """The second direction gate on its own: the mean equals U on U's channels (cosine 1) and its extension holds
    3.5 times U's energy, so the kept mean lies more than 60 degrees from U (cos^2 = 1 / 4.5 < 1 / 4) and U is
    kept. With 2.5 times U's energy the mean is used."""
    ops, U, true, dev = setup
    N = torch.tensor([200.0], device=dev)
    ext = true - U
    for ratio, used in ((3.5, False), (2.5, True)):
        big = U + ext * (ratio * (U ** 2).sum() / (ext ** 2).sum()).sqrt()
        S, SS = _sums(ops, _wave(ops, big), N)
        Usub = tm.subtraction_templates(ops, U, S, N, SS)
        assert torch.equal(Usub, U) != used
        if used:
            assert torch.allclose(Usub, big, rtol=1e-4, atol=1e-4)


def test_consensus(torch_device):
    """A spike is in consensus when the reference has one of the same template within +-tol samples."""
    ref = torch.tensor([[100, 0], [200, 1], [300, 70000]], device=torch_device)
    keys = torch.sort(tm.match_keys(ref)).values.cpu()
    stt = torch.tensor([[103, 0], [104, 0], [200, 0], [197, 1], [300, 70000], [300, 69999]], device=torch_device)
    expected = torch.tensor([True, False, False, True, True, False], device=torch_device)
    assert torch.equal(tm.consensus(stt, keys, 3), expected)
    assert not tm.consensus(stt, keys[:0], 3).any()


class _Batches:
    """The part of a BinaryFiltered that `extract` uses: padded batches, already filtered."""
    batch_downsampling = 1

    def __init__(self, batches):
        self.batches = batches
        self.n_batches = len(batches)

    def padded_batch_to_torch(self, ibatch, ops=None):
        return self.batches[ibatch].clone()




def _shadow_recording(torch_device):
    """Unit A's spikes extend onto the channels of template B, which has the extension's shape, so B matches the
    extension that Kilosort's matching leaves behind (a shadow unit holding copies of A's spikes). B also has spikes
    of its own. Two batches; A and B alternate and never overlap."""
    ops = _ops(torch_device)
    g = torch.Generator().manual_seed(7)
    U = torch.zeros(2, NPC, NCH)
    U[0, :, 20:24] = torch.randn(NPC, 4, generator=g) * 3      # A
    ext = torch.zeros(NPC, NCH)
    ext[:, 24:30] = torch.randn(NPC, 6, generator=g) * 1.5     # A's extension
    U[1] = ext                                                 # B
    U, ext = U.to(torch_device), ext.to(torch_device)
    true_A = U[:1] + ext
    waves = (_wave(ops, true_A)[0], _wave(ops, U[1:])[0])
    n_per_batch, batch_size = 30, 2 * 30 * 3 * NT
    tiwave = torch.arange(-(NT // 2), NT // 2 + 1)
    batches = []
    for ib in range(2):
        X = 0.3 * torch.randn(NCH, batch_size + 2 * NT, generator=g).to(torch_device)
        for i in range(2 * n_per_batch):
            X[:, 2 * NT + 3 * NT * i + tiwave] += waves[i % 2]
        batches.append(X)
    ops.update(nt0min=20, batch_size=batch_size)
    ops['settings'].update(nearest_chans=10, position_limit=100, n_pcs=NPC, wide_subtraction_passes=2)
    n = 2 * n_per_batch                                        # spikes of each unit
    return ops, U, true_A, ext, _Batches(batches), n


def test_waveform_sums_counts_consensus_only(torch_device):
    """Kilosort's own matches (pass 0) include B's shadows of A; later passes average only matches that are also
    in the reference."""
    ops, U, true_A, ext, bfile, n = _shadow_recording(torch_device)
    ctc = tm.prepare_matching(ops, U)
    S, N, SS, matches = tm.waveform_sums(ops, bfile, U, ctc, None, None, None, device=torch_device)
    assert N.tolist() == [n, 2 * n]                            # B: its own spikes and a shadow of every A spike
    assert all(torch.equal(m, torch.sort(m).values) for m in matches)
    only_A = [m[m < (1 << 32)] for m in matches]               # keys of template 0 only
    S, N, SS, later = tm.waveform_sums(ops, bfile, U, ctc, None, None, only_A, device=torch_device)
    assert N.tolist() == [n, 0] and SS[1].sum() == 0
    assert later == []                                         # the matches come from pass 0 only


def test_waveform_sums_consensus_tolerates_jitter(torch_device):
    """Subtracting E can move a match by a sample or two; it is still the reference's spike. A match of the same
    template a whole waveform away is not."""
    ops, U, true_A, ext, bfile, n = _shadow_recording(torch_device)
    ctc = tm.prepare_matching(ops, U)
    matches = tm.waveform_sums(ops, bfile, U, ctc, None, None, None, device=torch_device)[3]
    for shift, counted in ((2, True), (-2, True), (NT, False)):
        moved = [m + shift for m in matches]                   # same templates, times moved
        N = tm.waveform_sums(ops, bfile, U, ctc, None, None, moved, device=torch_device)[1]
        assert N.tolist() == ([n, 2 * n] if counted else [0, 0])


def test_waveform_sums_are_the_matched_windows(torch_device):
    """S, N and SS against sums written out window by window from the matches, on data where they are not
    interchangeable with anything simpler: noise that is correlated in time and differs between channels, spikes
    whose amplitude varies, and on two channels spikes of another source at times of their own."""
    ops, U, true_A, ext, bfile, n = _shadow_recording(torch_device)
    g = torch.Generator().manual_seed(11)
    W, tiwave = ops['wPCA'].double().cpu(), torch.arange(-(NT // 2), NT // 2 + 1)
    smooth = torch.ones(1, 1, 9) / 3
    other = torch.zeros(NCH, NT)
    other[40:42] = 4 * torch.randn(2, NT, generator=g)         # another source, on channels 40 and 41
    wave_A = _wave(ops, true_A)[0].cpu()
    for X in bfile.batches:
        T = X.shape[1]
        noise = torch.nn.functional.conv1d(torch.randn(NCH, 1, T + 8, generator=g), smooth)[:, 0]
        noise *= torch.linspace(0.2, 1.0, NCH)[:, None]        # correlated in time, 5x larger on the last channel
        Y = noise.clone()
        for i in range(n):                                     # the spikes of _shadow_recording, amplitude 0.7 to 1.3
            wave = wave_A if i % 2 == 0 else _wave(ops, U[1:])[0].cpu()
            Y[:, 2 * NT + 3 * NT * i + tiwave] += (0.7 + 0.6 * torch.rand(1, generator=g)) * wave
        for t0 in torch.randint(NT, T - NT, (40,), generator=g).tolist():
            Y[:, t0 + tiwave] += other
        X[:] = Y.to(torch_device)
    ctc = tm.prepare_matching(ops, U)
    S, N, SS, matches = tm.waveform_sums(ops, bfile, U, ctc, None, None, None, device=torch_device)
    S2, N2 = torch.zeros(2, NCH, NT, dtype=torch.float64), torch.zeros(2, dtype=torch.float64)
    SS2 = torch.zeros(2, NCH, dtype=torch.float64)
    for X, keys in zip(bfile.batches, matches):
        for key in keys.tolist():
            k, t0 = key >> 32, key & ((1 << 32) - 1)
            x = X[:, t0 - NT // 2: t0 + NT // 2 + 1].double().cpu()
            S2[k] += x
            N2[k] += 1
            SS2[k] += ((x @ W.T) ** 2).sum(1)
    assert N2.min() >= 50 and torch.equal(N.double().cpu(), N2)
    assert torch.allclose(S.double().cpu(), S2, rtol=1e-4, atol=1e-3)
    assert torch.allclose(SS.double().cpu(), SS2, rtol=1e-4)
    # and what subtraction_templates makes of them: the spread on a channel without the waveform is its noise
    # there, so the standard error differs between channels as the noise does
    spread = (SS2 / N2[:, None] - torch.einsum('kct, pt -> kpc', S2 / N2[:, None, None], W).pow(2).sum(1)).sqrt()
    assert 3 < spread[0, 63] / spread[0, 0] < 7                # the noise is 5x larger on channel 63 than on 0
    assert spread[0, 40] > 2 * spread[0, 38]                   # the other source's spikes add to the spread


def test_extension_templates_measures_extension(torch_device):
    """extension_templates: A's E is its extension, B's (whose pass-0 mean holds A's spikes, from its shadow
    matches) is back to ~0, and ctc_e is the score change of subtracting E."""
    ops, U, true_A, ext, bfile, n = _shadow_recording(torch_device)
    ctc = tm.prepare_matching(ops, U)
    E, ctc_e = tm.extension_templates(ops, bfile, U, ctc, device=torch_device)
    assert torch.allclose(E[0], ext, atol=0.05 * ext.abs().max())
    assert E[1].abs().max() < 0.05 * ext.abs().max()
    assert torch.equal(ctc_e, tm.prepare_matching(ops, U, E))


def test_extract_removes_shadow_unit(torch_device):
    """End to end through `extract`: with wide subtraction, B keeps only its own spikes, and A's features hold
    its whole waveform (the extension added back). In vanilla Kilosort, B also matches every A spike, and that
    match removes the extension from A's features."""
    ops, U, true_A, ext, bfile, n = _shadow_recording(torch_device)
    out = {}
    for wide in (False, True):
        ops['settings']['wide_subtraction'] = wide
        st, tF, _ = tm.extract(ops, bfile, U, device=torch_device)
        out[wide] = st[:, 1], tF
    clu, tF = out[False]
    assert (clu == 0).sum() == n and (clu == 1).sum() == 2 * n                # vanilla: B shadows every A spike
    clu_w, tF_w = out[True]
    assert (clu_w == 0).sum() == n and (clu_w == 1).sum() == n                # wide subtraction: no shadows
    chans = ops['iCC'][:, ops['iU'][0]]
    assert set(chans.tolist()) & set(range(24, 30))           # A's features include extension channels
    true_f = true_A[0][:, chans].T.cpu()                       # (nearest_chans, n_pcs), on the CPU like tF
    atol = 0.05 * true_f.abs().max()
    assert torch.allclose(tF_w[clu_w == 0].mean(0), true_f, atol=atol)
    assert not torch.allclose(tF[clu == 0].mean(0), true_f, atol=atol)


def test_zero_extension_is_kilosort_matching(torch_device):
    """With E = 0, matching gives exactly what it gives without E: the same spikes, amplitudes and residual, bit
    for bit (two overlapping templates, so the score updates between templates are compared too)."""
    ops, U, true_A, ext, bfile, n = _shadow_recording(torch_device)
    X = bfile.batches[0]
    ctc = tm.prepare_matching(ops, U)
    E = torch.zeros_like(U)
    plain = tm.run_matching(ops, X, U, ctc, device=torch_device)
    wide = tm.run_matching(ops, X, U, ctc, device=torch_device, E=E, ctc_e=tm.prepare_matching(ops, U, E))
    assert len(plain) == 4 and len(wide) == 5 and len(plain[0]) == 3 * n // 2
    assert all(torch.equal(p, w) for p, w in zip(plain, wide))
    assert not wide[4].any()                                   # betas


def _half_extended_recording(torch_device):
    """One unit, every other spike of which lacks the extension: the measured E is then half the extension, and for
    the spikes without it the guard subtracts (almost) none of E. Two batches."""
    ops = _ops(torch_device)
    U, true = _templates(torch_device)
    waves = (_wave(ops, true)[0], _wave(ops, U)[0])
    n_per_batch, batch_size = 60, 60 * 3 * NT
    tiwave = torch.arange(-(NT // 2), NT // 2 + 1)
    g = torch.Generator().manual_seed(13)
    batches = []
    for ib in range(2):
        X = 0.3 * torch.randn(NCH, batch_size + 2 * NT, generator=g).to(torch_device)
        for i in range(n_per_batch):
            X[:, 2 * NT + 3 * NT * i + tiwave] += waves[i % 2]
        batches.append(X)
    ops.update(nt0min=20, batch_size=batch_size)
    ops['settings'].update(nearest_chans=10, position_limit=100, n_pcs=NPC, wide_subtraction_passes=2)
    return ops, U, true, _Batches(batches), 2 * n_per_batch


def test_features_are_the_data_whatever_the_guard_subtracts(torch_device):
    """A spike's features are the data on its channels, whatever was subtracted for the spike itself: `extract`
    adds back amps * U and betas * E, with the scale betas that the guard chose for that spike. Here betas is far
    below amps for half of the spikes, so adding back amps * E instead would put an extension into the features
    of spikes that have none."""
    ops, U, true, bfile, n = _half_extended_recording(torch_device)
    ctc = tm.prepare_matching(ops, U)
    E, ctc_e = tm.extension_templates(ops, bfile, U, ctc, device=torch_device)
    assert torch.allclose(E[0], (true - U)[0] / 2, atol=0.1 * (true - U).abs().max())
    amps, betas = [tm.run_matching(ops, bfile.batches[0], U, ctc, device=torch_device, E=E, ctc_e=ctc_e)[i]
                   for i in (1, 4)]
    assert (betas < 0.3 * amps).sum() == n // 4 and (betas == amps).sum() == n // 4   # per batch: bare, whole
    st, tF, _ = tm.extract(ops, bfile, U, device=torch_device)
    assert len(st) == n and (st[:, 1] == 0).all()
    chans = ops['iCC'][:, ops['iU'][0]]
    assert E[0][:, chans].abs().max() > 0.3                    # E reaches the feature channels
    tiwave = torch.arange(-(NT // 2), NT // 2 + 1, device=torch_device)
    first = np.round(st[:, 0]).astype(np.int64) - ops['nt0min'] + NT // 2    # the window's center, from 0
    for i in range(n):
        ib, t = int(first[i] // ops['batch_size']), int(first[i] % ops['batch_size']) + NT
        x = bfile.batches[ib][chans][:, t + tiwave]            # (nearest_chans, nt), the padded batch's data
        assert torch.allclose(tF[i], (x @ ops['wPCA'].T).cpu(), atol=1e-3)


def test_default_passes_without_the_setting(torch_device, monkeypatch):
    """`extract` called with settings that lack `wide_subtraction_passes` (e.g. an ops saved before the setting
    existed): the parameter's default number of passes, not a KeyError."""
    from kilosort.parameters import DEFAULT_SETTINGS
    default = DEFAULT_SETTINGS['wide_subtraction_passes']
    ops, U, true_A, ext, bfile, n = _shadow_recording(torch_device)
    ctc = tm.prepare_matching(ops, U)
    ops['settings']['wide_subtraction_passes'] = default
    want = tm.extension_templates(ops, bfile, U, ctc, device=torch_device)[0]
    del ops['settings']['wide_subtraction_passes']
    calls = []
    sums = tm.waveform_sums
    monkeypatch.setattr(tm, 'waveform_sums', lambda *a, **k: calls.append(1) or sums(*a, **k))
    got = tm.extension_templates(ops, bfile, U, ctc, device=torch_device)[0]
    assert len(calls) == 1 + default                           # pass 0 and the re-measuring passes
    assert torch.allclose(got, want, atol=1e-5)


class _Bar:
    """What Kilosort's steps do with the GUI's progress bar: emit a percentage."""

    def __init__(self):
        self.values = []

    def emit(self, value):
        self.values.append(value)


def test_progress_bar_follows_every_pass(torch_device):
    """With 2 re-measuring passes, the recording is read 4 times (pass 0, the 2 passes, the final matching), and
    the progress bar goes to 100 each time; once without wide subtraction."""
    ops, U, true_A, ext, bfile, n = _shadow_recording(torch_device)
    for wide, times in ((True, 4), (False, 1)):
        ops['settings']['wide_subtraction'] = wide
        bar = _Bar()
        tm.extract(ops, bfile, U, device=torch_device, progress_bar=bar)
        assert bar.values == [50, 100] * times                 # two batches


def _initialize(**settings):
    from kilosort.parameters import DEFAULT_SETTINGS
    from kilosort.run_kilosort import initialize_ops
    probe = dict(chanMap=np.arange(16), xc=np.zeros(16, 'float32'), yc=15 * np.arange(16, dtype='float32'),
                 kcoords=np.zeros(16, 'float32'), n_chan=16)
    return initialize_ops({**DEFAULT_SETTINGS, 'n_chan_bin': 16, **settings}, probe, 'int16', True, False,
                          torch.device('cpu'), False)


@pytest.mark.parametrize('bad', [True, False, np.True_, 0, -1, 2.0, '2', None])
def test_passes_must_be_a_positive_integer(bad):
    """True is an int in Python and would otherwise run as 1 pass."""
    with pytest.raises(ValueError, match='wide_subtraction_passes'):
        _initialize(wide_subtraction_passes=bad)


@pytest.mark.parametrize('good', [1, 2, np.int64(3)])
def test_passes_accepted(good):
    ops, settings = _initialize(wide_subtraction=True, wide_subtraction_passes=good)
    assert ops['settings']['wide_subtraction_passes'] == good
    assert _initialize()[1]['wide_subtraction_passes'] == 2    # the default
