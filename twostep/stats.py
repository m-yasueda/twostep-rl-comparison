"""Statistical tests used across figures."""
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats


def stars(p):
    return '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else 'ns'


def rm_anova_oneway(Y):
    """One-way repeated-measures ANOVA.

    Y : array (n_subjects, k_conditions), balanced, no NaNs.
    Returns F, p, degrees of freedom, partial eta squared, and the
    Greenhouse-Geisser epsilon and corrected p.
    """
    Y = np.asarray(Y, dtype=float)
    n, k = Y.shape
    grand = Y.mean()
    ss_total = ((Y - grand) ** 2).sum()
    ss_cond = n * ((Y.mean(axis=0) - grand) ** 2).sum()
    ss_subj = k * ((Y.mean(axis=1) - grand) ** 2).sum()
    ss_error = ss_total - ss_cond - ss_subj
    df_cond, df_error = k - 1, (k - 1) * (n - 1)
    F = (ss_cond / df_cond) / (ss_error / df_error)
    eps = greenhouse_geisser_epsilon(Y)
    return {
        'n_subjects': n, 'k_conditions': k,
        'df_stage': df_cond, 'df_error': df_error,
        'F': F, 'p': stats.f.sf(F, df_cond, df_error),
        'partial_eta2': ss_cond / (ss_cond + ss_error),
        'gg_epsilon': eps,
        'p_gg': stats.f.sf(F, df_cond * eps, df_error * eps),
    }


def greenhouse_geisser_epsilon(Y):
    n, k = Y.shape
    S = np.cov(Y, rowvar=False, ddof=1)
    Sc = S - S.mean(axis=1, keepdims=True) - S.mean(axis=0, keepdims=True) + S.mean()
    den = (k - 1) * np.sum(Sc ** 2)
    eps = np.trace(Sc) ** 2 / den if den > 0 else 1.0
    return min(1.0, max(1.0 / (k - 1), eps))


def paired_posthoc(pivot, correction='bonferroni'):
    """Pairwise paired t-tests between the columns of a subject x condition frame.

    correction : 'bonferroni' or 'holm'.
    """
    pairs = list(combinations(pivot.columns, 2))
    rows = []
    for a, b in pairs:
        t, p = stats.ttest_rel(pivot[a], pivot[b])
        rows.append({'a': a, 'b': b, 't': t, 'df': len(pivot) - 1, 'p_raw': p,
                     'mean_diff': pivot[a].mean() - pivot[b].mean()})
    out = pd.DataFrame(rows)
    m = len(out)
    if correction == 'bonferroni':
        out['p_adj'] = np.minimum(out['p_raw'] * m, 1.0)
    elif correction == 'holm':
        order = np.argsort(out['p_raw'].values)
        adj, running = np.empty(m), 0.0
        for rank, idx in enumerate(order):
            running = max(running, min(out['p_raw'].iloc[idx] * (m - rank), 1.0))
            adj[idx] = running
        out['p_adj'] = adj
    else:
        raise ValueError(correction)
    out['correction'] = correction
    out['sig'] = out['p_adj'].map(stars)
    return out


def format_anova(res):
    return (f"F({res['df_stage']}, {res['df_error']}) = {res['F']:.3f}, "
            f"p = {res['p']:.4g}, partial eta^2 = {res['partial_eta2']:.3f} "
            f"(GG eps = {res['gg_epsilon']:.3f}, p_GG = {res['p_gg']:.4g})")


def bh_fdr(pvals):
    """Benjamini-Hochberg adjusted p-values (q-values), in the input order."""
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p)
    q = p[order] * m / np.arange(1, m + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.minimum(q, 1.0)
    return out


def rm_anova_twoway(Y):
    """Two-way repeated-measures ANOVA (both factors within subject).

    Y : array (n_subjects, a_levels, b_levels), balanced, no NaNs.
    Returns {'A', 'B', 'AxB'} -> {'F', 'df1', 'df2', 'p'}; each effect is tested
    against its own subject interaction (sphericity assumed).
    """
    Y = np.asarray(Y, dtype=float)
    n, a, b = Y.shape
    g = Y.mean()
    mA, mB, mS = Y.mean(axis=(0, 2)), Y.mean(axis=(0, 1)), Y.mean(axis=(1, 2))
    mAB, mSA, mSB = Y.mean(0), Y.mean(2), Y.mean(1)

    def ss(x):
        return float((x ** 2).sum())
    effects = {
        'A': (n * b * ss(mA - g), a - 1,
              b * ss(mSA - mS[:, None] - mA[None, :] + g), (a - 1) * (n - 1)),
        'B': (n * a * ss(mB - g), b - 1,
              a * ss(mSB - mS[:, None] - mB[None, :] + g), (b - 1) * (n - 1)),
        'AxB': (n * ss(mAB - mA[:, None] - mB[None, :] + g), (a - 1) * (b - 1),
                ss(Y - mSA[:, :, None] - mSB[:, None, :] - mAB[None] + mS[:, None, None]
                   + mA[None, :, None] + mB[None, None, :] - g), (a - 1) * (b - 1) * (n - 1)),
    }
    out = {}
    for k, (s1, d1, s2, d2) in effects.items():
        F = (s1 / d1) / (s2 / d2)
        out[k] = {'F': F, 'df1': d1, 'df2': d2, 'p': stats.f.sf(F, d1, d2)}
    return out
