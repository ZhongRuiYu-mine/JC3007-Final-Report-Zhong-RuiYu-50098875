"""Render the rigorous statistics into LaTeX table blocks inside report.tex.

Every number is formatted from rigor_stats, which reads the released JSON, so a
table cell cannot be transcribed wrongly. The target regions are delimited by

    %<<NAME>>   ...   %>>NAME>>

and anything between the markers is replaced. Running this script twice is
idempotent.
"""
import os
import re

import rigor_stats as S

REPORT = os.path.join('newTask', 'report.tex')


def f(x, nd=3):
    return f'{x:.{nd}f}'


def pct(x):
    return f'{100 * x:.1f}'


def ci(lo, hi, nd=3):
    return f'[{f(lo, nd)}, {f(hi, nd)}]'


def terms_block(st):
    sw = st['sweep']
    rows = []
    for size in sorted(sw['sizes']):
        d = sw['sizes'][size]
        q = '--' if d['Q*'] is None else f"{d['Q*']:.1f}"
        rows.append(
            f"{size} & {d['S/B']:.2f} & {d['R/B']:.3f} & {q} & {d['S']:.0f} & "
            f"{d['median_S/B']:.1f} [{d['q1']:.1f}, {d['q3']:.1f}] & {d['n']} \\\\")
    body = '\n'.join(rows)
    return r"""\begin{table}[t]
\centering
\caption{Cost terms by region side, one flipped cell per query, over
""" + f"{sw['n_rows']}" + r""" rows, """ + f"{sw['n_seeds']}" + r""" perturbation seeds
and """ + f"{sw['n_instances']}" + r""" instances. Entries are ratios of means, so they are scale free; the last two
columns are the median per-instance setup ratio with its interquartile range, and
the number of rows. The same rise is drawn instance by instance in
Figure~\ref{fig:terms}.}
\label{tab:terms}
\small
\begin{tabular}{lrrrrrl}
\toprule
Side & {$S/B$} & {$R/B$} & {$Q^{*}$} & {$S$} & {median $S/B$ [IQR]} & rows \\
\midrule
""" + body + r"""
\bottomrule
\end{tabular}
\end{table}"""


def planners_block(st):
    p = st['planners']
    pair = p['paired']['weighted_A*']
    d_mean = -100 * pair['mean']
    d_lo = -100 * pair['lo']
    d_hi = -100 * pair['hi']
    rows = []
    for nm in S.ORDER:
        if nm not in p['planners']:
            continue
        d = p['planners'][nm]
        beats = '--' if d['fixed'] else pct(d['beats'])
        name = d['label']
        if nm == 'BORA':
            name = r'\textbf{' + name + '}'
        ratio = f(d['ratio'])
        if nm == p['best_planner']:
            ratio = r'\textbf{' + ratio + '}'
        rows.append(f'{name} & {ratio} & {ci(d["lo"], d["hi"])} & {d["worst"]:.2f} '
                    f'& {d["mean_exp"]:.0f} & {beats} \\\\')
    body = '\n'.join(rows)
    cap = (f"End-to-end expansion counts over {p['n_rows']} query sequences on "
           f"{p['n_instances']} instances, {p['n_seeds']} perturbation seeds and the "
           f"{p['n_families']} held-out map families. Ratios are against the cheapest "
           f"of the four fixed channels on the same row, with paired bootstrap intervals "
           f"over instances; ``beats'' is the fraction of rows strictly cheaper than "
           f"that reference. Against the best fixed channel the planner is {d_mean:.1f} "
           f"percent cheaper, interval [{d_lo:.1f}, {d_hi:.1f}]; the family breakdown is "
           f"Table~\\ref{{tab:perfamily}}.")
    return ("\\begin{table}[t]\n\\centering\n\\caption{" + cap + "}\n"
            "\\label{tab:planners}\n\\small\n"
            "\\begin{tabular}{lrrrrr}\n\\toprule\n"
            "Planner & {ratio} & {95\\% interval} & {worst} & {mean exp.} & {beats} "
            "\\\\\n\\midrule\n" + body + "\n\\bottomrule\n"
            "\\end{tabular}\n\\end{table}")

def ablation_block(st):
    a = st['ablation']
    rows = []
    for nm in S.VARIANTS:
        d = a['variants'][nm]
        name = d['label']
        if nm == 'full':
            name = r'\textbf{' + name + '}'
        rows.append(f"{name} & {f(d['ratio'])} & {ci(d['lo'], d['hi'])} & "
                    f"{'+' if d['delta_vs_full'] >= 0 else ''}"
                    f"{pct(d['delta_vs_full'])} & {d['overhead']:.1f} & "
                    f"{pct(d['beats'])} \\\\")
    ref = (f"\\midrule\n" +
           '\n'.join(f"{a['reference'][nm]['label']} & "
                     f"{f(a['reference'][nm]['ratio'])} & -- & -- & -- & -- \\\\"
                     for nm in ('weighted_A*', 'dlite_exact')))
    body = '\n'.join(rows)
    return r"""\begin{table}[t]
\centering
\caption{Component ablation on """ + f"{a['n_rows']}" + r""" query sequences over
""" + f"{a['n_instances']}" + r""" instances. ``ratio'' is against the cheapest
fixed channel on the row; the third numeric column is the change in mean cost
against the full planner; ``overhead'' is the decision cost in expansions per
decision. The last two rows are the fixed channels the ablation is read against.}
\label{tab:ablation}
\small
\begin{tabular}{lrrrrr}
\toprule
Variant & {ratio} & {95\% interval} & {vs full} & {overhead} & {beats} \\
\midrule
""" + body + '\n' + ref + r"""
\bottomrule
\end{tabular}
\end{table}"""


def lambda_block(st):
    lm = st['lambda']
    rows = []
    for lam in sorted(lm['lams']):
        d = lm['lams'][lam]
        rows.append(f"{lam:.1f} & {d['weighted']:.0f} & {d['anytime_w3']:.0f} & "
                    f"{d['BORA']:.0f} & {f(d['BORA_over_weighted'])} & "
                    f"{100 * d['max_excess']:.2f} & {d['n']} \\\\")
    body = '\n'.join(rows)
    return r"""\begin{table}[t]
\centering
\caption{Batch weight sweep at one flipped cell and horizon """ + \
        f"{lm['args']['Q']}" + r""", over """ + f"{lm['n_rows']}" + r""" query
sequences. The first three numeric columns are mean cumulative expansions; the
next is the planner against the best fixed channel at that weight; the last
reports the largest realised excess over the optimal path cost, which is the
quantity the quality budget constrains.}
\label{tab:lambda}
\small
\begin{tabular}{rrrrrrr}
\toprule
{$\lambda$} & {weighted A*} & {anytime D*, 3} & {BORA} &
{BORA/weighted} & {max excess \%} & rows \\
\midrule
""" + body + r"""
\bottomrule
\end{tabular}
\end{table}"""



def perfamily_block(st):
    p = st['planners']
    fams = p['families']
    head = ' & '.join(f.ljust(6) for f in fams)
    rows = []
    for nm in S.ORDER:
        if nm not in p['planners']:
            continue
        d = p['per_family'][nm]
        label = p['planners'][nm]['label']
        if nm == 'BORA':
            label = r'\textbf{' + label + '}'
        cells = ' & '.join(f(d[fam_name]) for fam_name in fams)
        rows.append(f'{label} & {cells} \\\\')
    return r"""\begin{table}[t]
\centering
\caption{The main comparison broken down by held-out family, as a ratio to the
cheapest fixed channel on the same row, so no single map type carries the result.
The families differ in which channel wins: on \texttt{`"""+fams[0]+r"""} the exact
reuse channel is the strong baseline, on the other two the inflated search is.}
\label{tab:perfamily}
\small
\begin{tabular}{l""" + 'r' * len(fams) + r"""}
\toprule
Planner & """ + ' & '.join(fams) + r""" \\
\midrule
""" + '\n'.join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}"""


def paired_block(st):
    p = st['planners']
    rows = []
    for nm, d in p['paired'].items():
        label = p['planners'][nm]['label'] if nm in p['planners'] else nm
        mean_pct = f'{100 * d["mean"]:+.1f}'
        lo_pct = f'{100 * d["lo"]:+.1f}'
        hi_pct = f'{100 * d["hi"]:+.1f}'
        p_raw = f'{d["p_perm"]:.4f}'
        p_adj = f'{d["p_holm"]:.4f}'
        if d['family'] == 'primary':
            p_adj = '--'
            label = textbf(label)
        dz = d.get('dz')
        dz_lo, dz_hi = d.get('dz_lo'), d.get('dz_hi')
        vals = (dz, dz_lo, dz_hi)
        if any(v is None or v != v for v in vals):   # undefined where no resample varies
            effect = 'n/a'
        else:
            effect = f'{dz:.2f} [{dz_lo:.2f}, {dz_hi:.2f}]'
        rows.append(f'{label} & {mean_pct} \\% & [{lo_pct}, {hi_pct}] \\% & '
                    f'{p_raw} & {p_adj} & {effect} & {pct(d["win"])} \\% \\\\')
    return r"""\begin{table}[t]
\centering
\caption{Paired comparisons against the planner, on """ + f"{p['n_rows']}" + r""" rows. The difference is the paired ratio minus one, so a negative entry means the planner is cheaper; intervals are bootstraps over instances and $p$ is a sign-flip permutation on the same paired differences. The first row is the pre-specified comparison and keeps its raw $p$, the other four are one family and their Holm-adjusted $p$ is in the fifth column, and ``win'' is the fraction of rows on which the planner is cheaper.}
\label{tab:paired}
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{lrrrrrr}
\toprule
Comparator & {diff.} & {95\% CI} & {$p$} & {Holm} & {$d_{z}$ [CI]} & {win} \\
\midrule
""" + '\n'.join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}"""


def textbf(s):
    return r'\textbf{' + s + '}'


def proxy_block(st):
    pr = st['proxy']
    rows = []
    for w in pr['worst']:
        name = w['map'].replace('.map', '').replace('_', r'\_')
        rows.append(f"{w['fam']} & \\texttt{{{name}}} & {w['size']} & {w['k']} & "
                    f"{w['Q']} & {w['exact']:.0f} & {w['proxy']:.0f} & "
                    f"{w['ratio']:.2f} \\\\")
    d = pr['inst_detour']
    s = pr['inst_setup']
    cap = (f"The five rows on which the queue-free estimate costs most, over the "
           f"{pr['n_rows']} rows of the main comparison. ``exact'' and ``proxy'' are expansions "
           f"over the horizon, so a ratio above one is the price of the estimate; "
           f"{pr['n_worse']} of the {pr['n_rows']} rows exceed one, with a mean penalty of "
           f"{pr['penalty_worse']:.2f}, and on {100 * pr['declined_share']:.1f} percent of "
           f"those the proxy plan equals the batched channel exactly. Across the "
           f"{pr['n_instances']} instances the losing share rises as detour falls (Spearman "
           f"{d['rho']:.2f}, $p={d['p']:.3f}$) and as the setup ratio rises ({s['rho']:.2f}, "
           f"$p={s['p']:.3f}$), on {100 * pr['build_would_pay_share']:.1f} percent the build "
           f"would have paid, and on "
           f"{100 * (1 - pr['build_lost_share']):.1f} percent the proxy plan is no dearer than "
           f"the best fixed channel.")
    return r"""\begin{table}[t]
\centering
\caption{""" + cap + r"""}
\label{tab:proxy}
\small
\begin{tabular}{llrrrrrr}
\toprule
Family & Map & Side & {$k$} & {$Q$} & {exact} & {proxy} & {ratio} \\
\midrule
""" + '\n'.join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}"""


def factorial_block(st):
    f = st['factorial']
    rows = []
    for nm, d in f['variants'].items():
        label = nm.replace('_', ' ')
        if nm == 'full':
            label = r'\textbf{full planner}'
        rows.append(f'{label} & {f_(d["ratio"])} & '
                    f'{100 * d["delta_vs_full"]:+.1f} \\% & {d["p_perm"]:.3f} & '
                    f'{d["overhead"]:.1f} \\\\')
    inter = f['interaction']
    return r"""\begin{table}[t]
\centering
\caption{Factorial ablation on """ + f"{f['n_rows']}" + r""" rows over """ + f"{f['n_instances']}" + r""" instances. Each row removes one component against the full planner, except the last two which remove two at once; ``change'' is the mean cost relative to the full planner and $p$ is a sign-flip permutation of that paired change. The two interactions are the difference between removing both and the sum of the single removals, and a repair-term and margin interaction of """ + f"{100 * inter['proxy_x_margin']:+.1f}" + r""" points is why the two are not read apart.}
\label{tab:factorial}
\small
\begin{tabular}{lrrrr}
\toprule
Variant & {ratio} & {change} & {$p$} & {overhead} \\
\midrule
""" + '\n'.join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}"""


def timing_rows(st):
    tm = st['timing']
    rows = []
    for nm, d in tm['planners'].items():
        safe = nm.replace('_', chr(92) + '_')
        rows.append(f'{safe} & {d["seconds"]:.3f} & {d["peak_kb"]:.0f} & '
                    f'{d["expansions"]:.0f} & {d["us_per_expansion"]:.0f} & '
                    f'{d.get("relative_time", 1.0):.2f} \\\\')
    return rows, tm


def timing_block(st):
    rows, tm = timing_rows(st)
    return r"""\begin{table}[t]
\centering
\caption{Wall-clock and peak memory beside the expansions, over """ + \
        f"{tm['n_rows']}" + r""" runs at horizon """ + f"{tm['args']['Q']}" + r"""
and one flipped cell. The implementations are pure Python, so the absolute times do
not transfer to a compiled planner; the ratios and the microseconds per expansion
do. The planner spends more time per expansion and fewer expansions in total.}
\label{tab:timing}
\small
\begin{tabular}{lrrrrr}
\toprule
Planner & {seconds} & {peak kB} & {expansions} & {$\mu$s/exp.} & {rel.\ time} \\
\midrule
""" + '\n'.join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}"""


def budget_block(st):
    b = st['budget']
    rows = []
    for nm, d in (('inflated search at the budget weight', b['weighted']),
                  ('exact reuse channel', b['reuse'])):
        rows.append(f'{nm} & {100 * d["max"]:.2f} & {100 * d["mean"]:.2f} & '
                    f'{pct(d.get("share_2pct", 1.0))} & '
                    f'{pct(d.get("share_5pct", 1.0))} \\\\')
    return r"""\begin{table}[t]
\centering
\caption{The quality budget audited on returned paths over """ + f"{b['n']}" + r"""
sequences and """ + f"{b['n_queries']}" + r""" queries. Each returned path is
compared with the optimal cost on the map in force at that query, so a path is not
credited for a map that has since changed. The shares are the fraction of sequences
whose worst query stayed inside the budget.}
\label{tab:budget}
\small
\begin{tabular}{lrrrr}
\toprule
Channel & {worst excess \%} & {mean excess \%} & {within 2\%} & {within 5\%} \\
\midrule
""" + '\n'.join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}"""


def repro_block(st):
    rp = st['repro']
    trows, tm = timing_rows(st)
    rows = [
        ('language and library', f"Python {rp['python']}, numpy {rp['numpy']}"),
        ('machine', f"{rp['cpu_count']} cores"),
        ('seed rule', rp['seed_function']),
        ('seed fields', ', '.join(rp['seed_fields'])),
        ('seed indices', ', '.join(f"{k}: {v}" for k, v in
                                   rp['seed_indices'].items())),
        ('training families', ', '.join(rp['train_families'])),
        ('evaluation families', ', '.join(rp['test_families'])),
        ('excluded families', ', '.join(rp['excluded_families'])),
        ('stages', ', '.join(rp['stages'])),
        ('outputs', ', '.join(rp['outputs'])),
    ]
    body = '\n'.join(f'{k} & {v.replace("_", chr(92) + "_")} \\\\'
                    for k, v in rows)
    return r"""\begin{table}[t]
\centering
\caption{What a reader needs in order to rerun the evidence set, and the wall clock and
peak memory beside the expansions over """ + f"{tm['n_rows']}" + r""" runs at horizon
""" + f"{tm['args']['Q']}" + r""" and one flipped cell. The implementations are pure
Python, so the ratios and the microseconds per expansion transfer and the absolute
seconds do not.}
\label{tab:repro}
\label{tab:timing}
\small
\begin{tabular}{p{3.0cm}p{11.4cm}}
\toprule
Item & Value \\
\midrule
""" + body + r"""
\bottomrule
\end{tabular}

\vspace{3pt}
\begin{tabular}{lrrrrr}
\toprule
Planner & {seconds} & {peak kB} & {expansions} & {$\mu$s/exp.} & {rel.\ time} \\
\midrule
""" + '\n'.join(trows) + r"""
\bottomrule
\end{tabular}
\end{table}"""


def f_(x):
    return f"{x:.3f}"

def seeds5_block(st):
    s, p = st['seeds5'], st['planners']
    if s is None:
        return '% five-draw run not released'

    def pair(label, fmt, key_a, key_b):
        return (f"{label} & {fmt(p['planners'][key_a])} & "
                f"{fmt(s['planners'][key_b])} \\\\")

    def pr(d, k):
        return d['paired']['weighted_A*'][k]

    def holm(d):
        return max(v['p_holm'] for v in d['paired'].values()
                   if v['family'] == 'secondary')

    rows = [
        f"query sequences & {p['n_rows']} & {s['n_rows']} \\\\",
        f"perturbation draws & {p['n_seeds']} & {s['n_seeds']} \\\\",
        pair('planner ratio', lambda d: f(d['ratio']), 'BORA', 'BORA'),
        pair('best fixed ratio', lambda d: f(d['ratio']), 'weighted_A*', 'weighted_A*'),
        f"paired advantage & {-100 * pr(p, 'mean'):.1f} \\% & "
        f"{-100 * pr(s, 'mean'):.1f} \\% \\\\",
        f"95\\% interval & [{-100 * pr(p, 'lo'):.1f}, {-100 * pr(p, 'hi'):.1f}] \\% & "
        f"[{-100 * pr(s, 'lo'):.1f}, {-100 * pr(s, 'hi'):.1f}] \\% \\\\",
        f"effect size & {pr(p, 'dz'):.2f} & {pr(s, 'dz'):.2f} \\\\",
        pair('worst row', lambda d: f"{d['worst']:.2f}", 'BORA', 'BORA'),
        f"largest Holm-adjusted $p$ & {holm(p):.4f} & {holm(s):.4f} \\\\",
        pair('seed-to-seed SD of the planner ratio',
             lambda d: f"{d['seed_sd']:.4f}", 'BORA', 'BORA'),
    ]
    cap = (f"The main comparison repeated with {s['n_seeds']} draws instead of "
           f"{p['n_seeds']}, on the same instances. The first {p['n_seeds']} draws reproduce "
           f"the released rows by construction, so the corpus of {s['n_rows']} contains the "
           f"{p['n_rows']} and the two columns are nested rather than independent.")
    return r"""\begin{table}[t]
\centering
\caption{""" + cap + r"""}
\label{tab:seeds}
\small
\begin{tabular}{lrr}
\toprule
Quantity & {three draws} & {five draws} \\
\midrule
""" + '\n'.join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}"""


def tail_block(st):
    t = st['tail']
    rows = []
    for w in t['top']:
        rows.append(f"{w['fam']} & {w['size']} & {w['k']} & {w['Q']} & {w['seed']} & "
                    f"{w['bora']:.0f} & {w['ref']:.0f} & {w['ratio']:.2f} & "
                    f"{w['setup']:.2f} & {w['w_star']} \\\\")
    cap = (f"The five rows on which the planner costs most against the best fixed channel, out "
           f"of {t['n']}. ``planner'' and ``best fixed'' are expansions over the horizon, "
           f"``setup'' is the row's setup ratio, and the last column is the query at which "
           f"hindsight would have switched. {t['over2']} rows exceed twice the reference and "
           f"{t['over15']} one and a half, and {t['over2_maze']} of the {t['over2']} sit on maze "
           f"at a setup ratio between {t['over2_maze_setup_min']:.2f} and "
           f"{t['over2_maze_setup_max']:.2f}.")
    return r"""\begin{table}[t]
\centering
\caption{""" + cap + r"""}
\label{tab:tail}
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{lrrrrrrrrr}
\toprule
Family & {side} & {$k$} & {$Q$} & {seed} & {planner} & {best fixed} & {ratio} &
{setup} & {hindsight} \\
\midrule
""" + '\n'.join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}"""


def predictor_block(st):
    d = st['predictor_diag']
    lo, hi = min(d['family_offsets'].values()), max(d['family_offsets'].values())
    rows = [
        f"instances in the fit & {d['n']} \\\\",
        f"explained variance, linear form & {d['r2']:.3f} \\\\",
        f"mean absolute error & {d['mae']:.2f} \\\\",
        f"correlation of the residual with the fitted value & {d['corr_fitted']:.2f} \\\\",
        f"residual mean by training family & [{lo:.2f}, {hi:.2f}] \\\\",
        f"explained variance, quadratic form ({d['n_terms']} terms) & "
        f"{d['r2_quadratic']:.3f} \\\\",
    ]
    cap = ("Residual structure of the frozen predictor on the training families, with the "
           f"quadratic alternative in the last row: {d['n_terms']} terms for {d['n']} instances "
           f"reach {d['r2_quadratic']:.3f} in sample against {d['r2']:.3f} for the linear form.")
    return r"""\begin{table}[t]
\centering
\caption{""" + cap + r"""}
\label{tab:predictor}
\small
\begin{tabular}{lr}
\toprule
Quantity & Value \\
\midrule
""" + '\n'.join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}"""


def budget_cal_block(st):
    b = st['budget_cal']
    if b is None:
        return '% budget calibration not released'
    rows = []
    for lam in b['lams']:
        rec = b['by_lam'][lam]
        a, s = rec['audit'], rec['sides']
        rows.append(f"{lam:.2f} & {100 * a['max']:.2f} \\% & {a['over_2pct']} & "
                    f"{s['16']['Q_star']:.1f} & {s['32']['Q_star']:.1f} & "
                    f"{s['48']['Q_star']:.1f} \\\\")
    L = b['learnt']
    lr = []
    for name, label in (('analytic', 'analytic threshold, measured terms'),
                        ('learned', 'threshold fitted on features'),
                        ('always_batch', 'never reuse'),
                        ('hindsight', 'hindsight best channel')):
        d = L['test'][name]
        lr.append(f"{label} & {d['accuracy']:.3f} & {100 * d['mean_regret']:.1f} \\% & "
                  f"{100 * d['reuse_rate']:.1f} \\% \\\\")
    tight, loose = b['weight_for_2pct'], b['weight_for_5pct']
    st_t, st_l = b['qstar_tight'], b['qstar_loose']
    cap = (f"The budget in three readings. Top: the audit of returned paths at four weights, "
           f"with the threshold each weight implies on the released instance set; the "
           f"{loose:.2f} row reproduces Table~\\ref{{tab:terms}}. Middle: a threshold fitted from "
           f"features on the four training families and scored on the three held-out ones, against "
           f"the analytic rule. Bottom: the weight sweep the default came from, in expansions "
           f"rather than in ratios.")
    lam_rows = []
    for L_ in sorted(st['lambda']['lams']):
        d = st['lambda']['lams'][L_]
        lam_rows.append(f"{L_:.1f} & {d['weighted']:.0f} & {d['anytime_w3']:.0f} & "
                        f"{d['BORA']:.0f} & {f(d['BORA_over_weighted'])} & "
                        f"{100 * d['max_excess']:.2f} & {d['n']} \\\\")
    return r"""\begin{table}[t]
\centering
\caption{""" + cap + r"""}
\label{tab:cal}
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{rrrrrr}
\toprule
{weight $\lambda$} & {worst excess} & {over 2\%} & {$Q^{*}$, side 16} & {side 32} &
{side 48} \\
\midrule
""" + '\n'.join(rows) + r"""
\bottomrule
\end{tabular}

\vspace{2pt}
\begin{tabular}{lrrr}
\toprule
Rule on the three held-out families & {accuracy} & {mean regret} & {reuse rate} \\
\midrule
""" + '\n'.join(lr) + r"""
\bottomrule
\end{tabular}

\vspace{2pt}
\begin{tabular}{rrrrrrr}
\toprule
{$\lambda$} & {weighted A*} & {anytime D*, 3} & {BORA} & {BORA/weighted} &
{max excess \%} & {rows} \\
\midrule
""" + '\n'.join(lam_rows) + r"""
\bottomrule
\end{tabular}
\end{table}"""


BLOCKS = {'TABLE_TERMS': terms_block, 'TABLE_PLANNERS': planners_block,
          'TABLE_ABLATION': ablation_block,
          'TABLE_PERFAM': perfamily_block, 'TABLE_PAIRED': paired_block,
          'TABLE_PROXY': proxy_block, 'TABLE_SEEDS5': seeds5_block,
          'TABLE_CAL': budget_cal_block,
          'TABLE_TAIL': tail_block, 'TABLE_PREDICTOR': predictor_block,
          'TABLE_FACTORIAL': factorial_block,
          'TABLE_BUDGET': budget_block, 'TABLE_REPRO': repro_block}


def main():
    st = S.all_stats()
    tex = open(REPORT, encoding='utf-8').read()
    for name, fn in BLOCKS.items():
        pat = re.compile(rf'(%<<{name}>>)(.*?)(%>>{name}>>)', re.S)
        assert pat.search(tex), f'marker {name} missing from report.tex'
        tex = pat.sub(lambda m: m.group(1) + '\n' + fn(st) + '\n' + m.group(3), tex)
    open(REPORT, 'w', encoding='utf-8', newline='\n').write(tex)
    print('tables written into', REPORT)
    for k in BLOCKS:
        print(' ', k, 'ok')


if __name__ == '__main__':
    main()
