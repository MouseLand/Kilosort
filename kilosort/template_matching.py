import logging

import numpy as np
import torch 
from torch.nn.functional import conv1d, max_pool2d, max_pool1d
from tqdm import tqdm

from kilosort import CCG
from kilosort.utils import log_performance
from kilosort.parameters import DEFAULT_SETTINGS

logger = logging.getLogger(__name__)

# Wide subtraction (settings['wide_subtraction'], issue #792): which channels of
# a template's measured mean waveform are subtracted, and when U is kept instead.
# See `subtraction_templates`.
WIDE_NOISE_MULT = 3     # keep channels where the mean's norm is > 3x its standard error
WIDE_RADIUS_UM = 400    # ... and that lie within 400 um of one of the template's own channels
WIDE_MIN_SPIKES = 50    # templates with fewer matched spikes keep U
WIDE_MIN_COS = 0.8      # templates whose mean disagrees with U on U's channels keep U
WIDE_TOL = 3            # samples; see `waveform_sums`


def prepare_extract(xc, yc, U, nC, position_limit, device=torch.device('cuda')):
    """Identify desired channels based on distances and template norms.
    
    Parameters
    ----------
    xc : np.ndarray
        X-coordinates of contact positions on probe.
    yc : np.ndarray
        Y-coordinates of contact positions on probe.
    U : torch.Tensor
        TODO
    nC : int
        Number of nearest channels to use.
    position_limit : float
        Max distance (in microns) between channels that are used to estimate
        spike positions in `postprocessing.compute_spike_positions`.

    Returns
    -------
    iCC : np.ndarray
        For each channel, indices of nC nearest channels.
    iCC_mask : np.ndarray
        For each channel, a 1 if the channel is within 100um and a 0 otherwise.
        Used to control spike position estimate in post-processing.
    iU : torch.Tensor
        For each template, index of channel with greatest norm.
    Ucc : torch.Tensor
        For each template, spatial PC features corresponding to iCC.
    
    """
    ds = (xc - xc[:, np.newaxis])**2 +  (yc - yc[:, np.newaxis])**2 
    iCC = np.argsort(ds, 0)[:nC]
    iCC = torch.from_numpy(iCC).to(device)
    iCC_mask = np.sort(ds, 0)[:nC]
    iCC_mask = iCC_mask < position_limit**2
    iCC_mask = torch.from_numpy(iCC_mask).to(device)
    iU = torch.argmax((U**2).sum(1), -1)
    Ucc = U[torch.arange(U.shape[0]),:,iCC[:,iU]]

    return iCC, iCC_mask, iU, Ucc


def extract(ops, bfile, U, device=torch.device('cuda'), progress_bar=None):
    nC = ops['settings']['nearest_chans']
    position_limit = ops['settings']['position_limit']
    iCC, iCC_mask, iU, Ucc = prepare_extract(
        ops['xc'], ops['yc'], U, nC, position_limit, device=device
        )
    ops['iCC'] = iCC
    ops['iCC_mask'] = iCC_mask
    ops['iU'] = iU
    nt = ops['nt']
    
    tiwave = torch.arange(-(nt//2), nt//2+1, device=device) 
    ctc = prepare_matching(ops, U)
    E = ctc_e = None
    if ops['settings'].get('wide_subtraction', False):
        # Each template's measured waveform beyond U, which matching subtracts
        # after U (run_matching) and the features add back (below).
        E, ctc_e = extension_templates(ops, bfile, U, ctc, device=device,
                                       progress_bar=progress_bar)
        Ucc_e = E[torch.arange(E.shape[0]),:,iCC[:,iU]]
    st = np.zeros((10**6, 3), 'float64')
    tF  = torch.zeros((10**6, nC , ops['settings']['n_pcs']))
    k = 0
    prog = tqdm(
        np.arange(bfile.n_batches, dtype=np.int64),
        miniters=200 if progress_bar else None, 
        mininterval=60 if progress_bar else None
        )
    
    try:
        for ibatch in prog:
            if ibatch % 100 == 0:
                log_performance(logger, 'debug', f'Batch {ibatch}')

            X = bfile.padded_batch_to_torch(ibatch, ops)
            if E is None:
                stt, amps, th_amps, Xres = run_matching(ops, X, U, ctc, device=device)
                added = amps * Ucc[:,stt[:,1]]
            else:
                stt, amps, th_amps, Xres, betas = run_matching(
                    ops, X, U, ctc, device=device, E=E, ctc_e=ctc_e
                    )
                # Add back all that was subtracted for the spike, so that its
                # features are still the data minus the other spikes.
                added = amps * Ucc[:,stt[:,1]] + betas * Ucc_e[:,stt[:,1]]
            xfeat = Xres[iCC[:, iU[stt[:,1:2]]],stt[:,:1] + tiwave] @ ops['wPCA'].T
            xfeat += added

            if ibatch == 0:
                # Can sometimes get negative spike times for first batch since
                # we're aligning to nt0min, not nt//2, but these should be discarded.
                neg_spikes = (stt[:,0] - nt - nt//2 + ops['nt0min']) < 0
                stt = stt[~neg_spikes,:]
                xfeat = xfeat[:,~neg_spikes,:]
                amps = amps[~neg_spikes,:]
                th_amps = th_amps[~neg_spikes,:]

            nsp = len(stt) 
            if k+nsp>st.shape[0]:                     
                st = np.concatenate((st, np.zeros_like(st)), 0)
                tF  = torch.cat((tF,  torch.zeros_like(tF)), 0)

            t_shift = ibatch * bfile.batch_downsampling * (ops['batch_size'])
            stt = stt.double()
            st[k:k+nsp,0] = ((stt[:,0]-nt) + t_shift).cpu().numpy() - nt//2 + ops['nt0min']
            st[k:k+nsp,1] = stt[:,1].cpu().numpy()
            st[k:k+nsp,2] = th_amps.cpu().numpy().squeeze()
            
            tF[k:k+nsp]  = xfeat.transpose(0,1).cpu()

            k+= nsp
            
            if progress_bar is not None:
                progress_bar.emit(int((ibatch+1) / bfile.n_batches * 100))
    except:
        logger.exception(f'Error in template_matching.extract on batch {ibatch}')
        logger.debug(f'X shape: {X.shape}')
        logger.debug(f'stt shape: {stt.shape}')
        raise

    log_performance(logger, 'debug', f'Batch {ibatch}')

    isort = np.argsort(st[:k,0])
    st = st[isort]
    tF = tF[isort]

    return st, tF, ops


def align_U(U, ops, device=torch.device('cuda')):
    Uex = torch.einsum('xyz, zt -> xty', U.to(device), ops['wPCA'])
    X = Uex.reshape(-1, ops['Nchan']).T
    X = conv1d(X.unsqueeze(1), ops['wTEMP'].unsqueeze(1), padding=ops['nt']//2)
    Xmax = X.abs().max(0)[0].max(0)[0].reshape(-1, ops['nt'])
    imax = torch.argmax(Xmax, 1)

    Unew = Uex.clone() 
    for j in range(ops['nt']):
        ix = imax==j
        Unew[ix] = torch.roll(Unew[ix], ops['nt']//2 - j, -2)
    Unew = torch.einsum('xty, zt -> xzy', Unew, ops['wPCA'])#.transpose(1,2).cpu()
    return Unew, imax


def postprocess_templates(Wall, ops, clu, st, tF, device=torch.device('cuda')):
    Wall2, _ = align_U(Wall, ops, device=device)
    #Wall3, _= remove_duplicates(ops, Wall2)
    Wall3, _, _, _, _ = merging_function(
        ops, Wall2.transpose(1,2), clu, st, tF,
        0.9, 'mu', check_dt=False, device=device
        )
    Wall3 = Wall3.transpose(1,2).to(device)
    return Wall3


def prepare_matching(ops, U, V=None):
    """ctc[i, j, lag]: the change in template i's score per unit amplitude of
    V[j] subtracted at that lag (V defaults to U)."""
    if V is None:
        V = U
    nt = ops['nt']
    W = ops['wPCA'].contiguous()
    WtW = conv1d(W.reshape(-1, 1,nt), W.reshape(-1, 1 ,nt), padding = nt) 
    WtW = torch.flip(WtW, [2,])

    #mu = (U**2).sum(-1).sum(-1)**.5
    #U2 = U / mu.unsqueeze(-1).unsqueeze(-1)

    UtU = torch.einsum('ikl, jml -> ijkm',  U, V)
    ctc = torch.einsum('ijkm, kml -> ijl', UtU, WtW)

    return ctc


def run_matching(ops, X, U, ctc, device=torch.device('cuda'), E=None, ctc_e=None):
    """Matching pursuit with templates U. With E (extensions, see `extract`),
    each match also subtracts its template's extension E after U, and ctc_e is
    prepare_matching(ops, U, E). Detection and amplitudes use U alone either way.
    With E, also returns betas: for each spike, the scale of E that was
    subtracted, which `extract` adds back into the spike's features."""
    Th = ops['Th_learned']
    nt = ops['nt']
    max_peels = ops['max_peels']
    W = ops['wPCA'].contiguous()

    nm = (U**2).sum(-1).sum(-1)
    #mu = nm**.5 
    #U2 = U / mu.unsqueeze(-1).unsqueeze(-1)

    B = conv1d(X.unsqueeze(1), W.unsqueeze(1), padding=nt//2)
    B = torch.einsum('ijk, kjl -> il', U, B)

    trange = torch.arange(-nt, nt+1, device=device) 
    tiwave = torch.arange(-(nt//2), nt//2+1, device=device) 

    st = torch.zeros((100000,2), dtype = torch.int64, device = device)
    amps = torch.zeros((100000,1), dtype = torch.float, device = device)
    th_amps = torch.zeros((100000,1), dtype = torch.float, device = device)
    betas = torch.zeros((100000,1), dtype = torch.float, device = device)
    k = 0

    Xres = X.clone()
    lam = 20

    for t in range(max_peels):
        # Cf = 2 * B - nm.unsqueeze(-1) 
        # Cf is shape (n_units, n_times)
        Cf = torch.relu(B)**2 /nm.unsqueeze(-1)
        #a = 1 + lam
        #b = torch.relu(B) + lam * mu.unsqueeze(-1)
        #Cf = b**2 / a - lam * mu.unsqueeze(-1)**2

        Cf[:, :nt] = 0
        Cf[:, -nt:] = 0

        Cfmax, imax = torch.max(Cf, 0)
        Cmax  = max_pool1d(Cfmax.unsqueeze(0).unsqueeze(0), (2*nt+1), stride=1, padding=(nt))

        #print(Cfmax.shape)
        #import pdb; pdb.set_trace()
        cnd1 = Cmax[0,0] > Th**2
        cnd2 = torch.abs(Cmax[0,0] - Cfmax) < 1e-9
        xs = torch.nonzero(cnd1 * cnd2)

        
        if len(xs)==0:
            #print('iter %d'%t)
            break

        iX = xs[:,:1]
        iY = imax[iX]

        #isort = torch.sort(iX)

        nsp = len(iX)
        st[k:k+nsp, 0] = iX[:,0]
        st[k:k+nsp, 1] = iY[:,0]
        amps[k:k+nsp] = B[iY,iX] / nm[iY]
        amp = amps[k:k+nsp]
        beta = betas[k:k+nsp]
        th_amps[k:k+nsp] = Cmax[0, 0, iX[:,0], None]**.5

        k+= nsp

        #amp = B[iY,iX] 

        n = 2
        for j in range(n):
            Xres[:, iX[j::n] + tiwave]  -= amp[j::n] * torch.einsum('ijk, jl -> kil', U[iY[j::n,0]], W)
            if E is None:
                B[   :, iX[j::n] + trange]  -= amp[j::n] * ctc[:,iY[j::n,0],:]
                continue
            # Then the extension, at scale b: the spike's amplitude a, unless
            # subtracting a * E would raise the residual's energy in the
            # spike's window (the data there lack the extension); then the
            # least-squares scale, clipped to [0, a]. So no subtraction raises
            # the residual, as in Kilosort, and peels cannot feed one another
            # (amplitudes ran away without this on low-amplitude recordings).
            # This relies on the spikes of one peel being > nt samples apart,
            # so that their windows do not overlap. As in Kilosort's own
            # subtraction above, that fails only if scores within nt samples
            # tie exactly (e.g. on clipped, flat data): those spikes are
            # subtracted in the same peel, overlapping.
            ix, iy, a = iX[j::n], iY[j::n,0], amp[j::n]
            wE = torch.einsum('ijk, jl -> kil', E[iy], W)
            ip = (Xres[:, ix + tiwave] * wE).sum((0, 2))[:, None]
            ee = (wE**2).sum((0, 2))[:, None].clamp(min=1e-12)
            b = torch.where(ip >= a * ee / 2, a, torch.minimum((ip / ee).clamp(min=0), a))
            Xres[:, ix + tiwave] -= b * wE
            beta[j::n] = b
            B[:, ix + trange] -= a * ctc[:, iy, :] + b * ctc_e[:, iy, :]

    st = st[:k]
    amps = amps[:k]
    th_amps = th_amps[:k]

    if E is None:
        return  st, amps, th_amps, Xres
    return  st, amps, th_amps, Xres, betas[:k]


def extension_templates(ops, bfile, U, ctc, device=torch.device('cuda'),
                        progress_bar=None):
    """Wide subtraction (issue #792): for each template, E = Usub - U, where
    Usub is its waveform measured from the data on all channels
    (`subtraction_templates`).

    A template U is nonzero only on its cluster's nearest channels, so for a
    spatially extended spike, subtracting amp * U leaves the rest of the spike
    in the residual, where a second template learns it and matches it a few
    samples later: a "shadow" unit holding copies of the first unit's spikes.

    Usub is first measured at Kilosort's own matches. Those include other
    units' shadow matches; once the other unit subtracts its whole waveform,
    they are gone, but their waveform would stay in this template's Usub and
    leave an inverted copy in the residual on every one of its own spikes. So
    Usub is measured again, `wide_subtraction_passes` times, at the matches
    found by matching that subtracts the current Usub.
    """
    E = ctc_e = reference = None
    # Pass 0 is Kilosort's own matching (E is None): it gives the first
    # measurement, and its matches are the reference for the later passes'
    # consensus (`waveform_sums`). Each later pass subtracts the current E.
    passes = ops['settings'].get('wide_subtraction_passes')
    if passes is None:
        passes = DEFAULT_SETTINGS['wide_subtraction_passes']
    for i in range(1 + passes):
        S, N, SS, matches = waveform_sums(
            ops, bfile, U, ctc, E, ctc_e, reference, device=device,
            progress_bar=progress_bar, desc=f'Wide subtraction pass {i}'
            )
        if reference is None:
            reference = matches
        E = subtraction_templates(ops, U, S, N, SS) - U
        logger.info(f'Wide subtraction, pass {i}: {int(N.sum())} spikes averaged; '
                    f'{int((E != 0).any(2).any(1).sum())} of {len(U)} templates '
                    f'use their measured waveform')
        # Free the sums and the previous ctc_e before the next ones are made
        # (ctc_e has n_templates^2 * (2 * nt + 1) entries).
        del S, N, SS
        ctc_e = None
        ctc_e = prepare_matching(ops, U, E)
    return E, ctc_e


def waveform_sums(ops, bfile, U, ctc, E, ctc_e, reference, device=torch.device('cuda'),
                  progress_bar=None, desc=None):
    """Per template, from one matching pass over the recording: the sum S of
    the data (all channels) in the windows around its matched spikes, their
    number N, and per channel the sum SS of the windows' squared norms on the
    temporal PCs (the norm their sum would have if they were unrelated noise,
    squared).
    Also returns the matches, per batch, as sorted `match_keys` on the CPU
    (without `reference` only).

    With `reference` (Kilosort's own matches, per batch, as returned here),
    only matches that the reference also gives to the same template, within
    WIDE_TOL samples, are averaged: matching that subtracts a not yet
    corrected E makes spurious matches where it leaves an inverted copy of
    another unit, and the data there hold that unit's spike, which must not
    enter this template's mean.
    """
    nt = ops['nt']
    W = ops['wPCA'].contiguous()
    tiwave = torch.arange(-(nt//2), nt//2+1, device=device)
    S = torch.zeros((U.shape[0], ops['Nchan'], nt), device=device)
    N = torch.zeros(U.shape[0], device=device)
    SS = torch.zeros((U.shape[0], ops['Nchan']), device=device)
    matches = []
    prog = tqdm(
        range(bfile.n_batches), desc=desc,
        miniters=200 if progress_bar else None,
        mininterval=60 if progress_bar else None
        )
    for ibatch in prog:
        X = bfile.padded_batch_to_torch(ibatch, ops)
        stt = run_matching(ops, X, U, ctc, device=device, E=E, ctc_e=ctc_e)[0]
        if reference is None:
            matches.append(torch.sort(match_keys(stt)).values.cpu())
        else:
            stt = stt[consensus(stt, reference[ibatch], WIDE_TOL)]
        for j in range(0, len(stt), 2000):
            s = stt[j:j+2000]
            x = X[:, s[:,:1] + tiwave]                      # (Nchan, spikes, nt)
            S.index_add_(0, s[:,1], x.transpose(0, 1))
            SS.index_add_(0, s[:,1], ((x @ W.T)**2).sum(2).T)
            N.index_add_(0, s[:,1], torch.ones(len(s), device=device))
        if progress_bar is not None:
            progress_bar.emit(int((ibatch+1) / bfile.n_batches * 100))
    return S, N, SS, matches


def match_keys(stt):
    """One int64 key per spike of stt (n, 2: sample, template), ordered by
    template, then sample."""
    return stt[:,1] * (1 << 32) + stt[:,0]


def consensus(stt, keys, tol):
    """For each spike of stt (n, 2: sample, template), whether the sorted
    `keys` (`match_keys` of other spikes) hold one of the same template
    within +-tol samples."""
    if len(keys) == 0 or len(stt) == 0:
        return torch.zeros(len(stt), dtype=torch.bool, device=stt.device)
    keys = keys.to(stt.device)
    kc = match_keys(stt)
    return torch.searchsorted(keys, kc + tol, right=True) > torch.searchsorted(keys, kc - tol)


def subtraction_templates(ops, U, S, N, SS):
    """Usub: what matching subtracts for each template, in U's PC form.

    The template's mean waveform (S / N) projected on the temporal PCs, kept
    on the template's own channels (U itself underestimates the waveform
    toward the edges of its channels, where spikes whose nearest channels do
    not reach contribute zeros) and on the channels of the same shank within
    WIDE_RADIUS_UM of them where it is above noise. Scaled so that
    <U, Usub> = |U|^2: after a match the template's own score at the spike is
    0, as in Kilosort.
    U itself for a template with fewer than WIDE_MIN_SPIKES spikes, whose mean
    disagrees with U on U's channels, or whose kept mean points more than 60
    degrees away from U.

    "Above noise" is judged for each template and channel on its own: the
    norm of the mean must exceed WIDE_NOISE_MULT times its standard error,
    taken as the RMS norm of the template's N windows on that channel (from
    SS, `waveform_sums`) over sqrt(N), which is the norm that the mean of N
    unrelated windows would have. The windows hold the channel's noise and the
    other units' spikes there, at this template's spike times, so the floor
    does not depend on the other channels or on how many of the probe's
    channels the waveform covers. (Where the waveform is present it is in the
    RMS too, which raises the floor by 10% at WIDE_MIN_SPIKES spikes and by
    less with more.) A channel that is all zeros is never kept.
    """
    W = ops['wPCA'].contiguous()
    n = N.clamp(min=1)[:, None]
    Uw = torch.einsum('kct, pt -> kpc', S / n[:, :, None], W)
    norm = (Uw**2).sum(1).sqrt()                        # (n_templates, Nchan)
    own = (U**2).sum(1).sqrt() > 0
    sem = SS.sqrt() / n                                 # = sqrt(SS / N) / sqrt(N)
    xc = torch.as_tensor(np.asarray(ops['xc'], dtype=np.float32), device=U.device)
    yc = torch.as_tensor(np.asarray(ops['yc'], dtype=np.float32), device=U.device)
    kc = torch.as_tensor(np.asarray(ops['kcoords']), device=U.device)
    close = ((torch.hypot(xc[:, None] - xc, yc[:, None] - yc) <= WIDE_RADIUS_UM)
             & (kc[:, None] == kc))                     # same shank
    near = (own.float() @ close.float()) > 0            # near one of the own channels
    keep = ((norm > WIDE_NOISE_MULT * sem) & near) | own
    Uw = Uw * keep[:, None, :]

    nu = (U**2).sum((1, 2))
    dot = (U * Uw).sum((1, 2))                          # = <U, Uw> on U's channels
    cos_own = dot / (nu.sqrt() * (Uw**2 * own[:, None, :]).sum((1, 2)).sqrt()).clamp(min=1e-12)
    use = ((N >= WIDE_MIN_SPIKES) & (cos_own >= WIDE_MIN_COS)
           & (dot > 0.5 * nu.sqrt() * (Uw**2).sum((1, 2)).sqrt()))
    scale = nu / dot.clamp(min=1e-12)
    return torch.where(use[:, None, None], scale[:, None, None] * Uw, U)


def merging_function(ops, Wall, clu, st, tF, r_thresh=0.5, mode='ccg', check_dt=True,
                     device=torch.device('cuda')):
    clu2 = clu.copy()
    clu_unq, ns = np.unique(clu2, return_counts = True)

    Ww = Wall.to(device)
    NN = len(Ww)

    isort = np.argsort(ns)[::-1]

    is_merged = np.zeros(NN, 'bool')
    is_good = np.zeros(NN,)

    acg_threshold = ops['settings']['acg_threshold']
    ccg_threshold = ops['settings']['ccg_threshold']
    if mode == 'ccg':
        is_ref, est_contam_rate = CCG.refract(clu, st[:,0]/ops['fs'],
                                              acg_threshold=acg_threshold,
                                              ccg_threshold=ccg_threshold)

    nt = ops['nt']
    W = ops['wPCA'].contiguous()
    WtW = conv1d(W.reshape(-1, 1,nt), W.reshape(-1, 1 ,nt), padding = nt) 
    WtW = torch.flip(WtW, [2,])

    t = 0
    nmerge = 0
    while t<NN:
        #if t%100==0:
            #print(t, nmerge)

        kk = clu_unq[isort[t]]

        if (mode == 'ccg') and is_ref[kk]==0:
            t += 1
            continue

        if is_merged[kk]:            
            t += 1
            continue

        mu = (Ww**2).sum((1,2), keepdims=True)**.5
        Wnorm = Ww / (1e-6 + mu)

        UtU = torch.einsum('lk, jlm -> jkm',  Wnorm[kk], Wnorm)
        ctc = torch.einsum('jkm, kml -> jl', UtU, WtW)

        cmax, imax = ctc.max(1)
        cmax[kk] = 0

        jsort = np.argsort(cmax.cpu().numpy())[::-1]

        if mode == 'ccg':
            st0 = st[:,0][clu2==kk] / ops['fs']
        
        is_ccg  = 0
        for j in range(NN):
            jj = jsort[j]
            if cmax[jj] < r_thresh:
                break
            # compare with CCG
            if mode == 'ccg':
                st1 = st[:,0][clu2==jj] / ops['fs']
                _, is_ccg, _ = CCG.check_CCG(st0, st1, acg_threshold=acg_threshold,
                                             ccg_threshold=ccg_threshold)        
            else:
                dmu = 2 * (mu[kk] - mu[jj]) / (mu[kk] + mu[jj])
                is_ccg = dmu.abs() < 0.2

            if is_ccg:
                is_merged[jj] = 1
                dt = (imax[kk] -imax[jj]).item()
                if dt != 0 and check_dt:
                    # Get spike indices for cluster jj
                    idx = (clu2 == jj)
                    # Update tF and Wall with shifted features
                    tF, Wall = roll_features(W, tF, Ww, idx, jj, dt)
                    # Shift spike times
                    st[idx,0] -= dt
                
                Ww[kk] = ns[kk]/(ns[kk]+ns[jj]) * Ww[kk] + ns[jj]/(ns[kk]+ns[jj]) * Ww[jj]            
                Ww[jj] = 0
                ns[kk] += ns[jj]
                ns[jj] = 0
                clu2[clu2==jj] = kk            

                break

        if is_ccg==0:            
            t +=1    
        else:                
            nmerge+=1
    
    imap = np.cumsum((~is_merged).astype('int32')) - 1
    if imap.size > 0:
        # Otherwise, everything has been merged into a single cluster
        clu2 = imap[clu2]

    Ww = Ww[~is_merged]

    if mode == 'ccg':
        is_ref = is_ref[~is_merged]
    else:
        is_ref = None

    sorted_idx = np.argsort(st[:,0])
    st = np.take_along_axis(st, sorted_idx[..., np.newaxis], axis=0)
    clu2 = clu2[sorted_idx]
    tensor_idx = torch.from_numpy(sorted_idx)
    tF = tF[tensor_idx]

    return Ww.cpu(), clu2, is_ref, st, tF


def roll_features(wPCA, tF, Wall, spike_idx, clust_idx, dt):
    W = wPCA.cpu()
    # Project from PC space back to sample time, shift by dt
    feats = torch.roll(tF[spike_idx] @ W, shifts=dt, dims=2)
    temps = torch.roll(Wall[clust_idx:clust_idx+1] @ wPCA, shifts=dt, dims=2)

    # For values that "rolled over the edge," set equal to next closest bin
    if dt > 0:
        feats[:,:,:dt] = feats[:,:,dt].unsqueeze(-1)
        temps[:,:,:dt] = temps[:,:,dt].unsqueeze(-1)
    elif dt < 0:
        feats[:,:,dt:] = feats[:,:,dt-1].unsqueeze(-1)
        temps[:,:,dt:] = temps[:,:,dt-1].unsqueeze(-1)

    # Project back to PC space and update tF
    tF[spike_idx] = feats @ W.T
    Wall[clust_idx] = temps @ wPCA.T

    return tF, Wall
