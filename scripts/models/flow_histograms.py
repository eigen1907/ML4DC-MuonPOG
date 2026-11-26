"""Continuous full-count histograms and observation conditions for Flow Matching.

Each integer bin h becomes y=h+U[0,1), then z=(log1p(y)-Train mean)/Train std.
The flow models density in z coordinates, not exact discrete count probability.
`log_abs_det` permits conversion to continuous dequantized-count density:
log p(y|context) = log p(z|context) + log_abs_det. A discrete probability would
still require integration over the bin's dequantization cell. No normalized
histogram/simplex or Gaussian Prefit is used.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.data.grouping import _recorded_luminosity, recorded_pileup
from scripts.models.config import IDS


VERSION = 'count-log-dequant-v1'


def _observation_keys(frame, seed):
    """Stable keys include the full LS interval and ignore row order/index."""
    if frame.empty or frame.duplicated(IDS).any():
        raise ValueError('Expected unique nonempty dataset/run/LS observations')
    keys = frame[IDS].assign(
        ls_end=frame['ls_end'] if 'ls_end' in frame else frame.ls_number,
        n_ls=frame['n_ls'] if 'n_ls' in frame else 1)
    if not keys.ls_end.sub(keys.ls_number).add(1).eq(keys.n_ls).all():
        raise ValueError('Expected consecutive LS inside every observation')
    return np.fromiter((int.from_bytes(hashlib.blake2b(
        repr((int(seed), *row)).encode(), digest_size=8).digest(), 'little')
        for row in keys.itertuples(index=False, name=None)), dtype=np.uint64, count=len(keys))


def _uniform(keys, width, offset):
    """Counter-based SplitMix64 gives the same noise in any row/bin batch."""
    columns = np.arange(offset+1, offset+width+1, dtype=np.uint64)
    values = keys[:, None]+columns[None, :]*np.uint64(0x9E3779B97F4A7C15)
    values = (values ^ (values >> np.uint64(30)))*np.uint64(0xBF58476D1CE4E5B9)
    values = (values ^ (values >> np.uint64(27)))*np.uint64(0x94D049BB133111EB)
    values ^= values >> np.uint64(31)
    return (values >> np.uint64(11)).astype(np.float64)*(1./2**53)


def _pileup(frame):
    """Use recorded-luminosity-weighted PU; retain zero-luminosity native LS."""
    frame = frame.copy()
    if 'n_ls' not in frame:
        frame = frame.assign(n_ls=1, ls_end=frame.ls_number)
    if 'recorded_lumi_pb' not in frame:
        frame['recorded_lumi_pb'] = _recorded_luminosity(frame)
    values = recorded_pileup(frame)
    native_zero = values.isna() & frame.n_ls.eq(1) & frame.recorded_lumi_pb.eq(0)
    if native_zero.any():
        selected = frame.loc[native_zero]
        tables = []
        for year in sorted(selected.era.str[:4].unique()):
            raw = json.loads((Path('data/oms')/f'{year}.json').read_text())['lumisections']
            table = pd.DataFrame(raw).rename(columns={'lumisection_number': 'ls_number'})
            tables.append(table[['run_number', 'ls_number', 'pileup']])
        matched = selected[['run_number', 'ls_number']].merge(
            pd.concat(tables, ignore_index=True), on=['run_number', 'ls_number'],
            how='left', validate='one_to_one')
        values.loc[native_zero] = matched.pileup.to_numpy(float)
    result = values.to_numpy(float)
    if not np.isfinite(result).all() or (result < 0).any():
        raise ValueError('Every observation needs finite nonnegative OMS pile-up')
    return result


def _fit_standardization(values, train):
    """Float64 streamed moments avoid making a full Train matrix copy."""
    total = np.zeros(values.shape[1], dtype=np.float64)
    squared = np.zeros_like(total)
    size = int(train.sum())
    if not size:
        raise ValueError('Expected nonempty Good Train observations')
    for first in range(0, len(values), 4096):
        last = first+4096
        selected = values[first:last][train[first:last]].astype(np.float64)
        total += selected.sum(axis=0)
        squared += np.square(selected).sum(axis=0)
    mean = total/size
    scale = np.sqrt(np.maximum(squared/size-mean*mean, 0))
    scale[scale < 1e-8] = 1.
    return mean, scale


def prepare(dataset, saved=None, *, seed=42):
    """Return (z, standardized context, saved transform, diagnostics).

    Context is log1p of each ME's actual visible-bin count sum, followed by PU.
    Zero-count MEs retain dequantization noise and an exact zero count condition;
    they supply no measured shape, rather than being assigned invented counts.
    Both scalers fit only `split == train`. Supplying `saved` applies frozen
    transforms and its recorded seed, without fitting any new statistics.
    """
    frame, histograms = dataset['frame'], dataset['histograms']
    names = list(dataset['me_names'])
    if len(histograms) != len(names) or len(dataset['axes']) != len(names) or not names:
        raise ValueError('Expected one count histogram per ME')
    histograms = [np.asarray(histogram) for histogram in histograms]
    if any(histogram.ndim != 2 or not histogram.shape[1] for histogram in histograms):
        raise ValueError('Expected nonempty LS-by-bin histogram arrays')
    widths = [np.asarray(histogram).shape[1] for histogram in histograms]
    axes = [{key: axis[key] for key in ('low', 'high')} for axis in dataset['axes']]
    identity = dict(version=VERSION, me_names=names, bins=widths, axes=axes)
    if saved is not None:
        if any(saved.get(key) != value for key, value in identity.items()):
            raise ValueError('Histogram axes or representation differ from the saved flow')
        seed = saved['seed']
    keys = _observation_keys(frame, seed)
    values = np.empty((len(frame), sum(widths)), dtype=np.float32)
    counts = np.empty((len(frame), len(names)), dtype=np.float64)
    log_jacobian = np.zeros(len(frame), dtype=np.float64)
    offset = 0
    for me, (histogram, width) in enumerate(zip(histograms, widths)):
        histogram = np.asarray(histogram)
        if histogram.shape != (len(frame), width):
            raise ValueError('Histogram observations and metadata differ')
        for first in range(0, len(frame), 2048):
            last = min(first+2048, len(frame))
            raw = np.asarray(histogram[first:last], dtype=np.float64)
            if (not np.isfinite(raw).all() or (raw < 0).any()
                    or not np.equal(raw, np.floor(raw)).all()):
                raise ValueError('Flow inputs must be nonnegative integer bin counts')
            counts[first:last, me] = raw.sum(axis=1)
            logged = np.log1p(raw+_uniform(keys[first:last], width, offset))
            values[first:last, offset:offset+width] = logged
            log_jacobian[first:last] -= logged.sum(axis=1)
        offset += width
    pileup = _pileup(frame)
    context = np.column_stack((np.log1p(counts), pileup)).astype(np.float32)
    if not np.isfinite(context).all():
        raise ValueError('Nonfinite histogram-count or pile-up conditions')
    if saved is None:
        train = frame.split.eq('train').to_numpy(bool)
        if 'quality_pass' in frame and not frame.loc[train, 'quality_pass'].all():
            raise ValueError('Flow scalers may only use qualified Train observations')
        mean, scale = _fit_standardization(values, train)
        context_mean, context_scale = _fit_standardization(context, train)
        saved = dict(identity, seed=int(seed), mean=mean, scale=scale,
            context_mean=context_mean, context_scale=context_scale, training_observations=int(train.sum()),
            density_space='standardized log1p uniformly dequantized native-bin counts',
            context_names=[f'log1p_count:{name}' for name in names]+['pileup'])
    for array, mean_key, scale_key in ((values, 'mean', 'scale'),
                                      (context, 'context_mean', 'context_scale')):
        mean, scale = np.asarray(saved[mean_key]), np.asarray(saved[scale_key])
        if (mean.shape != (array.shape[1],) or scale.shape != mean.shape
                or not np.isfinite(mean).all() or not np.isfinite(scale).all() or (scale <= 0).any()):
            raise ValueError('Invalid frozen flow standardization')
        for first in range(0, len(array), 4096):
            array[first:first+4096] -= mean
            array[first:first+4096] /= scale
    log_jacobian -= np.log(saved['scale']).sum()
    return values, context, saved, dict(pileup=pileup, native_count=counts,
                                       log_abs_det=log_jacobian)
