from kilosort.spikedetect import extract_wPCA_wTEMP


def test_wpca_wtemp(bfile, saved_ops, torch_device):
    # Make sure extracting templates from data works, and with
    # differnt values than the default for n_templates, n_pcs
    ops = saved_ops.copy()
    ops['n_templates'] = 3
    ops['n_pcs'] = 5

    wPCA, wTEMP = extract_wPCA_wTEMP(ops, bfile, device=torch_device)


import numpy as np
import pytest
import torch

from kilosort import DEFAULT_SETTINGS
from kilosort.spikedetect import (
    template_centers, nearest_chans, neighbor_max_plan, neighbor_max,
    template_match
    )


def staggered_probe(n_chans=384):
    # Neuropixels 1 style layout: 4 lateral positions, 20um between rows.
    xc = np.tile([43., 11., 59., 27.], n_chans // 4)
    yc = np.repeat(np.arange(n_chans // 2) * 20., 2)
    return xc, yc, np.zeros(n_chans)

def two_column_probe(n_chans=384):
    # Neuropixels 2 style layout: 2 lateral positions, 15um between rows.
    xc = np.tile([27., 59.], n_chans // 2)
    yc = np.repeat(np.arange(n_chans // 2) * 15., 2)
    return xc, yc, np.zeros(n_chans)

def linear_probe(n_chans=16):
    return np.zeros(n_chans), np.arange(n_chans) * 25., np.zeros(n_chans)

def four_shank_probe(n_chans=384):
    # Neuropixels 2 style, 4 shanks 250um apart, same depth on each shank.
    xc0, yc0, _ = two_column_probe(n_chans // 4)
    xc = np.concatenate([xc0 + 250*i for i in range(4)])
    return xc, np.tile(yc0, 4), np.repeat(np.arange(4.), n_chans // 4)

def two_shank_probe(n_chans=384):
    xc0, yc0, _ = two_column_probe(n_chans // 2)
    xc = np.concatenate([xc0, xc0 + 250])
    return xc, np.tile(yc0, 2), np.repeat(np.arange(2.), n_chans // 2)

def random_four_shank_probe(n_chans=384):
    # Random subset of all contacts on 4 shanks, as in test_clustering.py.
    rng = np.random.default_rng(0)
    xc0, yc0, _ = two_column_probe(2560)
    xc = np.concatenate([xc0 + 250*i for i in range(4)])
    yc = np.tile(yc0, 4)
    kcoords = np.repeat(np.arange(4.), 2560)
    idx = rng.choice(xc.size, n_chans, replace=False)
    return xc[idx], yc[idx], kcoords[idx]

def template_grid(xc, yc, kcoords):
    # Same steps as `spikedetect.run` uses to place universal templates.
    ops = {'xc': xc, 'yc': yc, 'kcoords': kcoords,
           'settings': DEFAULT_SETTINGS.copy()}
    ops = template_centers(ops)
    ys, xs = np.meshgrid(ops['yup'], ops['xup'])
    ys, xs = ys.flatten(), xs.flatten()
    # Drop templates that are too far from any channel.
    _, ds = nearest_chans(ys, yc, xs, xc, 1, device=torch.device('cpu'))
    igood = ds[0,:] <= ops['settings']['max_channel_distance']**2
    return ys[igood], xs[igood]


class TestNeighborMax:

    @pytest.mark.parametrize(
        'probe', [staggered_probe, two_column_probe, linear_probe,
                  four_shank_probe, two_shank_probe, random_four_shank_probe]
        )
    def test_matches_gather(self, probe, torch_device):
        # The shortcut must give exactly the max over all nearest templates.
        ys, xs = template_grid(*probe())
        iC2, _ = nearest_chans(ys, ys, xs, xs, 100, device=torch_device)
        plan = neighbor_max_plan(iC2, ys, xs, device=torch_device)
        assert plan is not None

        torch.manual_seed(0)
        Aa = torch.rand((ys.size, 257), device=torch_device)
        expected = torch.max(Aa[iC2], 0)[0]
        assert torch.equal(neighbor_max(Aa, plan), expected)

    def test_matches_gather_with_missing_templates(self, torch_device):
        # `spikedetect.run` drops templates that are too far from any channel,
        # so columns of the grid can have different numbers of templates.
        ys, xs = template_grid(*staggered_probe(96))
        keep = np.random.default_rng(0).random(ys.size) > 0.1
        ys, xs = ys[keep], xs[keep]
        iC2, _ = nearest_chans(ys, ys, xs, xs, 100, device=torch_device)
        plan = neighbor_max_plan(iC2, ys, xs, device=torch_device)
        assert plan is not None

        torch.manual_seed(0)
        Aa = torch.rand((ys.size, 257), device=torch_device)
        expected = torch.max(Aa[iC2], 0)[0]
        assert torch.equal(neighbor_max(Aa, plan), expected)

    def test_runs_of_different_lengths(self, torch_device):
        # On a multi-shank probe, neighbors near the end of a shank spill over
        # to the next shank, so runs range from 1 row to more than 30.
        ys, xs = template_grid(*four_shank_probe())
        iC2, _ = nearest_chans(ys, ys, xs, xs, 100, device=torch_device)
        plan = neighbor_max_plan(iC2, ys, xs, device=torch_device)
        assert plan is not None
        assert len(plan['levels']) > 1

    def test_no_plan_without_run_structure(self, torch_device):
        # Neighbor sets that are not one run of rows per column get no plan,
        # and `template_match` gathers as before.
        ys, xs = template_grid(*staggered_probe(96))
        g = torch.manual_seed(0)
        iC2 = torch.stack(
            [torch.randperm(ys.size, generator=g)[:100] for _ in range(ys.size)], 1
            ).to(torch_device)
        assert neighbor_max_plan(iC2, ys, xs, device=torch_device) is None

    def test_template_match_unchanged(self, torch_device):
        # Detected spikes must be identical with and without the plan.
        xc, yc, kcoords = four_shank_probe(128)
        ys, xs = template_grid(xc, yc, kcoords)
        settings = DEFAULT_SETTINGS.copy()
        settings['nt0min'] = 20
        nt = settings['nt']
        iC, ds = nearest_chans(ys, yc, xs, xc, settings['nearest_chans'],
                               device=torch_device)
        iC2, _ = nearest_chans(ys, ys, xs, xs, settings['nearest_templates'],
                               device=torch_device)
        sizes = settings['min_template_size'] * (
            1 + torch.arange(settings['template_sizes'], device=torch_device)
            )
        ds = torch.from_numpy(ds).to(torch_device).float()
        weigh = torch.exp(-ds.unsqueeze(-1) / sizes**2)
        weigh = torch.permute(weigh, (2, 0, 1)).contiguous()
        weigh = weigh / (weigh**2).sum(1).unsqueeze(1)**.5

        torch.manual_seed(0)
        wTEMP = torch.randn((settings['n_templates'], nt), device=torch_device)
        wTEMP = wTEMP / (wTEMP**2).sum(1, keepdim=True)**.5
        ops = {'nt': nt, 'settings': settings, 'wTEMP': wTEMP,
               'Th_universal': 3.0}
        X = torch.randn((xc.size, 6000), device=torch_device)

        plan = neighbor_max_plan(iC2, ys, xs, device=torch_device)
        assert plan is not None
        old = template_match(X, ops, iC, iC2, weigh, device=torch_device)
        new = template_match(X, ops, iC, iC2, weigh, device=torch_device,
                             nbr_plan=plan)
        assert len(old[0]) > 0
        for a, b in zip(old, new):
            assert torch.equal(a, b)
