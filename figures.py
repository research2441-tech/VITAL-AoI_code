"""Grayscale manuscript figures for VITAL-AoI. Each function writes one PNG into figures/."""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.patches import FancyBboxPatch

os.makedirs('figures', exist_ok=True)
GREYS = ['#000000', '#4d4d4d', '#808080', '#a6a6a6', '#c8c8c8']
LS = ['-', '--', '-.', ':', (0, (5, 1, 1, 1, 1, 1))]
MK = ['o', 's', '^', 'D', 'v', 'P', 'X']


def box(ax, x0, y0, x1, y1, title, body=None, fill='white', lw=1.0, ls='-', tsize=8, bsize=6.8):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle='round,pad=0,rounding_size=0.8',
                                fc=fill, ec='black', lw=lw, ls=ls))
    if body:
        ax.text((x0 + x1) / 2, y1 - 1.3, title, ha='center', va='top', fontsize=tsize, fontweight='bold', linespacing=1.15)
        ax.text((x0 + x1) / 2, y0 + 1.2, body, ha='center', va='bottom', fontsize=bsize, linespacing=1.3)
    else:
        ax.text((x0 + x1) / 2, (y0 + y1) / 2, title, ha='center', va='center', fontsize=tsize, fontweight='bold',
                linespacing=1.2)


def arrow(ax, pts, ls='-', lw=1.0, label=None, lpos=None, lha='center', lva='bottom', lsize=6.8):
    for (xa, ya), (xb, yb) in zip(pts[:-2], pts[1:-1]):
        ax.plot([xa, xb], [ya, yb], color='black', lw=lw, ls=ls, solid_capstyle='butt')
    ax.annotate('', xy=pts[-1], xytext=pts[-2],
                arrowprops=dict(arrowstyle='-|>', lw=lw, color='black', ls=ls, shrinkA=0, shrinkB=0, mutation_scale=9))
    if label:
        ax.text(*lpos, label, ha=lha, va=lva, fontsize=lsize)


def fig_system(path='figures/fig1_system.png'):
    fig, ax = plt.subplots(figsize=(7.16, 3.1))
    ax.set_xlim(0, 143); ax.set_ylim(-8, 62); ax.axis('off')
    # wearable frame
    ax.add_patch(FancyBboxPatch((1, 1), 107, 60, boxstyle='round,pad=0,rounding_size=1.2', fc='#f2f2f2', ec='black',
                                lw=1.0, ls='--'))
    ax.text(3, 59.2, 'Wearable (int8 microcontroller), once per minute', ha='left', va='top', fontsize=7.5, style='italic')
    # top row
    box(ax, 3, 36, 23, 53, 'Sensors', 'RR, SpO$_2$,\nSBP, HR, temp.')
    box(ax, 28, 36, 48, 53, 'Readings,\nbuffer', '$x_{t,j}$, $n_t$, $b_t$', tsize=7.5)
    box(ax, 54, 36, 75, 53, 'NEWS2\nscores', '$\\mathbf{s}_t$, $U_t$, $A^0_t$', tsize=7.5)
    box(ax, 81, 36, 104, 53, 'Int8 TCN\nforecaster', '$\\tilde{p}_t$ (30 min)', tsize=7.5)
    arrow(ax, [(23, 44.5), (28, 44.5)])
    arrow(ax, [(48, 44.5), (54, 44.5)])
    arrow(ax, [(75, 44.5), (81, 44.5)])
    # bottom row
    box(ax, 81, 6, 104, 25, 'Risk weight', '$\\omega_t=1+\\kappa[U_t$\n$+(1-U_t)\\tilde{p}_t]$')
    box(ax, 41, 6, 75, 25, 'Drift-plus-penalty\nscheduler', tsize=7.5, body='send if $Z_t\\omega_tA^0_t\\geq V\\tilde{E}(b_t)$\nqueue $Z_{t+1}$, keep-alive $K$')
    box(ax, 4, 6, 33, 25, 'BLE / LoRa radio', 'duty-cycle bucket $\\theta_t$\n(LoRa only)')
    arrow(ax, [(92.5, 36), (92.5, 25)])
    arrow(ax, [(81, 15.5), (75, 15.5)])
    arrow(ax, [(64.5, 36), (64.5, 25)], label='$\\mathbf{s}_t$, $A^0_t$', lpos=(65.6, 30.5), lha='left', lva='center')
    arrow(ax, [(38, 36), (38, 30.5), (51.5, 30.5), (51.5, 25)], label='$b_t$', lpos=(44.75, 31.4), lva='bottom')
    arrow(ax, [(41, 15.5), (33, 15.5)], label='$u_t$', lpos=(37, 16.4))
    # station
    box(ax, 116, 20, 141, 50, 'Monitoring\nstation', 'displayed scores\n$\\hat{\\mathbf{s}}_t=\\mathbf{s}_{\\tau_t}$\nNEWS2 view and\nescalation')
    arrow(ax, [(18.5, 6), (18.5, -3.0), (128.5, -3.0), (128.5, 20)], ls='--',
          label='update over BLE or LoRa: buffered readings ($b_t$ bytes)', lpos=(73, -3.8), lva='top', lha='center')
    fig.savefig(path, dpi=400, bbox_inches='tight', pad_inches=0.02)
    return fig


FAM_STYLE = {
    'Periodic': dict(c='#808080', ls='--', m='o'),
    'Send-on-delta': dict(c='#a6a6a6', ls='-.', m='s'),
    'AoI-Lyapunov': dict(c='#4d4d4d', ls=':', m='^'),
    'Score trigger': dict(c='#000000', ls='', m='*'),
    'AoII-Lyapunov': dict(c='#606060', ls=(0, (5, 1, 1, 1, 1, 1)), m='D'),
    'VITAL-AoI': dict(c='#000000', ls='-', m='v'),
}


def pareto(df, x='E_day', y='delay_mean'):
    d = df.sort_values(x)
    keep, best = [], np.inf
    for _, r in d.iterrows():
        if r[y] < best - 1e-12:
            keep.append(r); best = r[y]
    return pd.DataFrame(keep)


import pandas as pd  # noqa: E402


def fig_frontier(SW, path='figures/fig3_frontier.png', link='BLE'):
    cohorts = ['eICU', 'VitalDB', 'MIMIC-IV']
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.55))
    for ax, c, letter in zip(axes, cohorts, 'abc'):
        d = SW[(SW.cohort == c) & (SW.split == 'test') & (SW.link == link)]
        for fam, st in FAM_STYLE.items():
            q = d[d.family == fam]
            if fam == 'VITAL-AoI':
                q = q.groupby('param', as_index=False)[['E_day', 'delay_mean']].mean()
            if len(q) == 0:
                continue
            q = q.sort_values('E_day')
            ax.plot(q.E_day * 1e3, q.delay_mean, color=st['c'], ls=st['ls'] if st['ls'] else 'none', marker=st['m'],
                    ms=3.6 if fam != 'Score trigger' else 7, lw=1.0, label=fam, mfc='white' if fam == 'Periodic' else st['c'])
        ax.set_xscale('log')
        ax.set_xlabel('Radio energy (mJ per patient-day)')
        ax.set_title('(%s) %s' % (letter, c), loc='left', fontsize=8)
        ax.margins(0.05)
    axes[0].set_ylabel('Mean onset reporting delay (min)')
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=6, frameon=False, fontsize=7, bbox_to_anchor=(0.5, -0.02), handlelength=2.6)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.savefig(path, dpi=400, bbox_inches='tight', pad_inches=0.02)
    return fig


def fig_vsweep(vs, path='figures/fig6_vsweep.png'):
    d = pd.DataFrame(vs)
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.9))
    for G, ls, m in ((10.0, '-', 'o'), (30.0, '--', 's')):
        q = d[d.Gamma == G]
        axes[0].plot(q.V, q.E_day * 1e3, ls=ls, marker=m, color='black', ms=3, lw=1, label='$\\Gamma=%g$' % G)
        axes[1].plot(q.V, q.rw_mean, ls=ls, marker=m, color='black', ms=3, lw=1, label='$\\Gamma=%g$' % G)
        axes[1].axhline(G, color='#808080', lw=0.8, ls=':')
    for ax in axes:
        ax.set_xscale('log'); ax.set_xlabel('$V$')
    axes[0].set_ylabel('Energy (mJ/day)')
    axes[1].set_ylabel('Mean $\\omega_tA_t$')
    axes[0].set_title('(a)', loc='left', fontsize=8); axes[1].set_title('(b)', loc='left', fontsize=8)
    axes[1].legend(frameon=False, fontsize=6.5, loc='upper left')
    fig.tight_layout(w_pad=1.0)
    fig.savefig(path, dpi=400, bbox_inches='tight', pad_inches=0.02)
    return fig


# ---------------------------------------------------------------------------------------------------------------
def fig_forecaster(curves, path='figures/fig2_forecaster.png'):
    """curves[cohort] = dict(tcn=(rec, prec, auprc), cur=(rec, prec, auprc), prev=float)."""
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.3), sharey=True)
    for ax, (c, letter) in zip(axes, (('eICU', 'a'), ('VitalDB', 'b'), ('MIMIC-IV', 'c'))):
        d = curves[c]
        r, p, a = d['tcn']
        ax.plot(r, p, color='black', lw=1.2, ls='-')
        r, p, a = d['cur']
        ax.plot(r, p, color='#808080', lw=1.2, ls='--')
        ax.axhline(d['prev'], color='#a6a6a6', lw=0.8, ls=':')
        ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
        ax.set_xlabel('Recall')
        ax.set_title('(%s) %s test, AUPRC %.2f vs %.2f' % (letter, c, d['tcn'][2], d['cur'][2]), loc='left', fontsize=7.5)
    axes[0].set_ylabel('Precision')
    h = [plt.Line2D([], [], color='black', lw=1.2), plt.Line2D([], [], color='#808080', lw=1.2, ls='--'),
         plt.Line2D([], [], color='#a6a6a6', lw=0.8, ls=':')]
    fig.legend(h, ['Int8 TCN forecast', 'Current aggregate score', 'Prevalence'], loc='lower center', ncol=3,
               frameon=False, fontsize=7, bbox_to_anchor=(0.5, -0.01), handlelength=2.6)
    fig.tight_layout(rect=(0, 0.1, 1, 1), w_pad=0.8)
    fig.savefig(path, dpi=400, bbox_inches='tight', pad_inches=0.02)
    return fig


def fig_trace(tr, path='figures/fig5_trace.png'):
    """tr: dict(t, news, disp, p, urgent, onset, tx={family: idx})."""
    fig, axes = plt.subplots(3, 1, figsize=(3.05, 3.6), sharex=True, gridspec_kw=dict(height_ratios=[1.3, 1.0, 1.1]))
    t = tr['t']
    ax = axes[0]
    ax.fill_between(t, 0, 1, where=tr['urgent'], transform=ax.get_xaxis_transform(), color='#e0e0e0', lw=0, step='mid')
    ax.step(t, tr['news'], where='post', color='#808080', lw=1.0, label='True NEWS2 (5 parameters)')
    ax.step(t, tr['disp'], where='post', color='black', lw=1.0, ls='--', label='Displayed, VITAL-AoI')
    ax.set_ylabel('Score')
    ax.legend(frameon=False, fontsize=7, loc='lower left', bbox_to_anchor=(0.06, 0.99), ncol=2, handlelength=2.0,
              borderaxespad=0, columnspacing=1.0)
    ax.set_title('(a)', loc='left', fontsize=8)
    ax.set_ylim(0, max(tr['news'].max(), tr['disp'].max()) + 1.5)
    ax = axes[1]
    ax.plot(t, tr['p'], color='black', lw=1.0)
    ax.set_ylabel('$\\tilde{p}_t$')
    ax.set_ylim(0, 1.0)
    ax.set_title('(b)', loc='left', fontsize=8)
    ax = axes[2]
    fams = list(tr['tx'])
    for i, f in enumerate(fams):
        x = tr['tx'][f]
        ax.vlines(x, i - 0.35, i + 0.35, color='black', lw=0.9)
    ax.set_yticks(range(len(fams))); ax.set_yticklabels(fams, fontsize=7)
    ax.set_ylim(-0.7, len(fams) - 0.3)
    ax.set_title('(c) transmissions', loc='left', fontsize=8)
    ax.set_xlabel('Minutes from sustained onset')
    for a in axes:
        a.axvline(0, color='black', lw=0.8, ls=':')
    fig.tight_layout(h_pad=0.4)
    fig.savefig(path, dpi=400, bbox_inches='tight', pad_inches=0.02)
    return fig


def fig_delay_cdf(dl, path='figures/fig6_delay_cdf.png'):
    """dl[cohort][family] = array of onset delays (min) under the equal-energy protocol, BLE."""
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 2.2), sharey=True)
    for ax, (c, letter) in zip(axes, (('eICU', 'a'), ('MIMIC-IV', 'b'))):
        for fam, st in FAM_STYLE.items():
            if fam == 'Score trigger':
                continue
            d = np.sort(np.minimum(dl[c][fam], 60))
            y = np.arange(1, len(d) + 1) / len(d)
            ax.step(d, y, where='post', color=st['c'], ls=st['ls'], lw=1.1 if fam == 'VITAL-AoI' else 0.9, label=fam)
        ax.axvline(15, color='#a6a6a6', lw=0.8, ls=':')
        ax.set_xlim(0, 60); ax.set_ylim(0, 1.02)
        ax.set_xlabel('Delay (min)')
        ax.set_title('(%s) %s' % (letter, c), loc='left', fontsize=8)
    axes[0].set_ylabel('Fraction of onsets reported')
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=3, frameon=False, fontsize=7, bbox_to_anchor=(0.5, -0.01), handlelength=2.4)
    fig.tight_layout(rect=(0, 0.2, 1, 1), w_pad=0.6)
    fig.savefig(path, dpi=400, bbox_inches='tight', pad_inches=0.02)
    return fig


def fig_battery(E, path='figures/fig7_battery.png', q_mah=500, v=3.0):
    """E[link][family] = radio energy per patient-day (J) on eICU test, equal-reliability protocol."""
    pnr = np.linspace(0, 100e-6, 101)
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 2.2))
    for ax, (lk, letter) in zip(axes, (('BLE', 'a'), ('LoRa', 'b'))):
        for fam, st in FAM_STYLE.items():
            e = E[lk][fam]
            life = q_mah * 3.6 * v / (pnr + e / 86400) / 86400
            ax.plot(pnr * 1e6, life, color=st['c'], ls=st['ls'] if st['ls'] else (0, (1, 2.5)), lw=1.1 if fam == 'VITAL-AoI' else 0.9,
                    label=fam)
        ax.set_yscale('log')
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        if lk == 'LoRa':
            ax.set_yticks([500, 1000, 2000, 4000])
            ax.yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.set_xlabel('Non-radio power (µW)')
        ax.set_title('(%s) %s' % (letter, lk), loc='left', fontsize=8)
    axes[0].set_ylabel('Projected battery life (days)')
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=3, frameon=False, fontsize=7, bbox_to_anchor=(0.5, -0.01), handlelength=2.4)
    fig.tight_layout(rect=(0, 0.2, 1, 1), w_pad=0.8)
    fig.savefig(path, dpi=400, bbox_inches='tight', pad_inches=0.02)
    return fig


def fig_calib_triggers(X, path='figures/fig8_calib_triggers.png'):
    """X: contents of out/extra.json. (a) reliability diagram of the eICU forecast before and after prior-shift
    correction; (b) share of updates in which each NEWS2 component had changed since the last update (eICU test)."""
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.5), gridspec_kw=dict(width_ratios=[1, 1.5]))
    ax = axes[0]
    ax.plot([0, 1], [0, 1], color='#a6a6a6', lw=0.8, ls=':')
    for k, st in (('raw', dict(color='#808080', ls='--', marker='o', mfc='white')),
                  ('calibrated', dict(color='black', ls='-', marker='s'))):
        q = X['calibration']['eICU'][k]
        ax.plot(q['mean_pred'], q['frac_pos'], ms=3, lw=1.0, label='%s (ECE %.3f)' % ('Raw $\\hat{p}_t$' if k == 'raw' else 'Corrected $\\tilde{p}_t$', q['ece']), **st)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xlabel('Mean forecast'); ax.set_ylabel('Observed frequency')
    ax.set_title('(a) eICU calibration', loc='left', fontsize=8)
    ax.legend(frameon=False, fontsize=7, loc='upper left', handlelength=1.8)
    ax = axes[1]
    labs = ['RR', 'SpO$_2$', 'SBP', 'HR', 'Temp.', 'None']
    x = np.arange(len(labs))
    for i, (fam, fc) in enumerate((('Periodic', 'white'), ('AoII-Lyapunov', '#a6a6a6'), ('VITAL-AoI', 'black'))):
        t = X['triggers'][fam]
        v = list(t['share_component']) + [t['share_nochange']]
        ax.bar(x + (i - 1) * 0.27, v, width=0.27, color=fc, edgecolor='black', lw=0.6, label=fam)
    ax.set_xticks(x); ax.set_xticklabels(labs, fontsize=7)
    ax.set_ylabel('Share of updates')
    ax.set_ylim(0, 0.75)
    ax.set_title('(b) changed component', loc='left', fontsize=8)
    ax.legend(frameon=False, fontsize=7, loc='upper center', handlelength=1.2, ncol=3)
    fig.tight_layout(w_pad=0.6)
    fig.savefig(path, dpi=400, bbox_inches='tight', pad_inches=0.02)
    return fig


def fig_hospitals(H, path='figures/fig10_hospitals.png'):
    """H: per-hospital results from out/extra.json. (a) energy reduction of VITAL-AoI relative to periodic reporting and
    to the unweighted AoII rule; (b) change in mean onset delay. One marker per eICU test hospital, sorted."""
    keys = [h for h in H if H[h]['VITAL-AoI']['onsets'] > 0]
    rp = np.array([100 * (1 - H[h]['VITAL-AoI']['E_day'] / H[h]['Periodic']['E_day']) for h in keys])
    ra = np.array([100 * (1 - H[h]['VITAL-AoI']['E_day'] / H[h]['AoII-Lyapunov']['E_day']) for h in keys])
    dp = np.array([H[h]['VITAL-AoI']['delay_mean'] - H[h]['Periodic']['delay_mean'] for h in keys])
    da = np.array([H[h]['VITAL-AoI']['delay_mean'] - H[h]['AoII-Lyapunov']['delay_mean'] for h in keys])
    o = np.argsort(rp)
    x = np.arange(len(keys))
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.3))
    ax = axes[0]
    ax.plot(x, rp[o], 'o', color='black', ms=3.2, label='vs. periodic')
    ax.plot(x, ra[o], 's', color='#808080', mfc='white', ms=3.2, label='vs. unweighted AoII')
    ax.axhline(0, color='#a6a6a6', lw=0.8, ls=':')
    ax.set_xlabel('eICU test hospital (sorted)'); ax.set_ylabel('Energy reduction (%)')
    ax.set_xticks([])
    ax.set_title('(a) energy', loc='left', fontsize=8)
    ax.legend(frameon=False, fontsize=7, loc='upper left')
    ax = axes[1]
    ax.plot(x, dp[o], 'o', color='black', ms=3.2, label='vs. periodic')
    ax.plot(x, da[o], 's', color='#808080', mfc='white', ms=3.2, label='vs. unweighted AoII')
    ax.axhline(0, color='#a6a6a6', lw=0.8, ls=':')
    ax.set_xlabel('eICU test hospital (same order)'); ax.set_ylabel('Change in mean delay (min)')
    ax.set_xticks([])
    ax.set_title('(b) onset delay', loc='left', fontsize=8)
    ax.legend(frameon=False, fontsize=7, loc='upper right')
    fig.tight_layout(w_pad=1.0)
    fig.savefig(path, dpi=400, bbox_inches='tight', pad_inches=0.02)
    return fig
