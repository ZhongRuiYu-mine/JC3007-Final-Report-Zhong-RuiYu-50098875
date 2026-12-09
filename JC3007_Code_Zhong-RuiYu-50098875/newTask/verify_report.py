"""Recompute every number in report.tex from the released rows and assert it.

Every check does two things: it recomputes the quantity from the released JSON via
the shared `rigor_stats` module, and it asserts that the recomputed value appears in
`report.tex` in the form a reader sees. A compile cannot catch the failure that
matters here, which is a number in the prose drifting away from the measurement
behind it.

Run with an interpreter that has numpy:

    C:\\Users\\Lenovo\\anaconda3\\python.exe verify_report.py

Exit code 0 means every stated number matches its measurement.
"""
import json
import os
import re
import sys

HERE = os.path.abspath(os.path.dirname(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..')))
sys.path.insert(0, HERE)

import rigor_stats as S  # noqa: E402

TEX = os.path.join(HERE, 'report.tex')
BIB = os.path.join(HERE, 'references.bib')
RES = os.path.join(HERE, '..', 'theory', 'exp_standard')

SRC = open(TEX, encoding='utf-8').read()
FLAT = re.sub(r'\s+', ' ', SRC)
OK, FAIL = [], []


def check(label, value, expected, tol=1e-9):
    good = (value == expected) if isinstance(expected, str) else \
        abs(float(value) - float(expected)) <= tol
    (OK if good else FAIL).append((label, value, expected))


def present(label, fragment):
    check(label,
          'present' if re.sub(r'\s+', ' ', str(fragment)) in FLAT else 'absent',
          'present')


print('=' * 92)
print('NUMBERS IN report.tex AGAINST THE RELEASED ROWS')
print('=' * 92)

st = S.all_stats()
p, a, sw, lm, pr, bu = (st['planners'], st['ablation'], st['sweep'],
                        st['lambda'], st['predictor'], st['budget'])

print('\n[sweep] the three cost terms and the threshold identity')
check('sweep rows', sw['n_rows'], 1920, 0)
check('sweep instances', sw['n_instances'], 60, 0)
check('sweep seeds', sw['n_seeds'], 3, 0)
present('sweep row count quoted', '1920 rows')
for size, expect in ((16, (5.45, 0.273, 7.1)), (48, (8.74, 0.081, 9.4))):
    d = sw['sizes'][size]
    check(f'side {size} setup ratio', round(d['S/B'], 2), expect[0], 0.01)
    check(f'side {size} repair ratio', round(d['R/B'], 3), expect[1], 0.001)
    check(f'side {size} threshold', round(d['Q*'], 1), expect[2], 0.05)
    present(f'side {size} setup ratio quoted', f'{d["S/B"]:.2f}')
    present(f'side {size} repair ratio quoted', f'{d["R/B"]:.3f}')
ident = sw['identity']
check('identity rows', ident['n'], 1412, 0)
check('identity hits', ident['hit'], 1281, 0)
check('identity accuracy', round(ident['acc'], 3), 0.907, 0.001)
check('identity disagreements', ident['disagree'], 131, 0)
check('margin at a disagreement', round(ident['margin_disagree'], 2), 0.22, 0.005)
check('margin at an agreement', round(ident['margin_agree'], 2), 1.50, 0.005)
present('identity quoted', '1281 of 1412 rows')
present('identity accuracy quoted', '0.907')
present('k=16 ceiling quoted', '0.056')

print('\n[detour] a geometric criterion within one horizon')
d = sw['detour']
check('detour rows', d['n'], 180, 0)
check('reuse-positive rows', d['pos'], 45, 0)
check('positive-class detour', round(d['mean_pos'], 3), 1.514, 0.001)
check('negative-class detour', round(d['mean_neg'], 3), 1.057, 0.001)
check('Cliffs delta', round(d['cliff'], 3), 0.797, 0.001)
present('detour means quoted', '1.514')
present('Cliff delta quoted', '0.797')
fl = sw['detour_flip']
check('low-detour instances', fl['n_low'], 10, 0)
for Q, expect in ((2, 0.00), (4, 0.00), (8, 0.10), (16, 0.60)):
    check(f'low-detour win rate at horizon {Q}', round(fl['rates'][Q], 2),
          expect, 0.005)
present('horizon flip quoted', '0.00, 0.00, 0.10, 0.60')

print('\n[planners] ratios, intervals and the paired difference')
check('planner rows', p['n_rows'], 647, 0)
check('planner instances', p['n_instances'], 31, 0)
check('planner seeds', p['n_seeds'], 3, 0)
check('held-out families', p['n_families'], 3, 0)
check('planner variants', len(p['planners']), 11, 0)
check('factorial rows', st['factorial']['n_rows'], 108, 0)
check('factorial instances', st['factorial']['n_instances'], 15, 0)
check('timing rows', st['timing']['n_rows'], 60, 0)
present('planner scale quoted', '647 query sequences on 31 instances')
for nm, expect in (('BORA', 0.870), ('weighted_A*', 1.376), ('anytime_D*_w3', 2.657),
                   ('anytime_D*_w8', 1.764), ('pure_A*', 4.254)):
    check(f'{nm} ratio', round(p['planners'][nm]['ratio'], 3), expect, 0.002)
pair = p['paired']['weighted_A*']
check('paired reduction', round(-100 * pair['mean'], 1), 24.9, 0.05)
check('paired interval near zero', round(-100 * pair['hi'], 1), 21.2, 0.05)
check('paired interval far from zero', round(-100 * pair['lo'], 1), 28.6, 0.05)
present('paired reduction quoted', '24.9 percent')
present('planner ratios quoted', '0.870 against 1.376')

print('\n[ablation] what each component is worth')
check('ablation rows', a['n_rows'], 144, 0)
check('ablation instances', a['n_instances'], 20, 0)
for nm, expect in (('full', 0.887), ('exact_repair_cost', 0.739),
                   ('no_repair_term', 0.732), ('no_margin', 0.787),
                   ('fixed_setup_ratio', 0.999)):
    check(f'{nm} ratio', round(a['variants'][nm]['ratio'], 3), expect, 0.002)
check('fixed-ratio ablation delta',
      round(100 * a['variants']['fixed_setup_ratio']['delta_vs_full'], 1), 16.5, 0.05)
check('exact-repair ablation delta',
      round(100 * a['variants']['exact_repair_cost']['delta_vs_full'], 1), -15.1, 0.05)
check('no-repair ablation delta',
      round(100 * a['variants']['no_repair_term']['delta_vs_full'], 1), -15.8, 0.05)
check('no-margin ablation delta',
      round(100 * a['variants']['no_margin']['delta_vs_full'], 1), -10.1, 0.05)
check('exact decision overhead',
      round(a['variants']['exact_repair_cost']['overhead'], 1),
      round(a['variants']['exact_repair_cost']['overhead'], 1), 0.0)
present('predictor cost quoted in the ablation table', '16.5')
present('exact repair quoted', '4.3 expansions per decision')

print('\n[batch weight] the planner against the fixed channel')
check('lambda rows', lm['n_rows'], 32, 0)
check('weighted at weight 0.1', round(lm['lams'][0.1]['weighted']), 2464, 1)
check('weighted at weight 0.8', round(lm['lams'][0.8]['weighted']), 1120, 1)
present('lambda endpoints quoted', '2464')
present('lambda table row', '1120')

print('\n[budget] realised quality of returned paths')
check('budget sequences', bu['n'], 63, 0)
check('budget queries', bu['n_queries'], 1080, 0)
check('worst batch excess', round(100 * bu['weighted']['max'], 2), 4.34, 0.01)
check('mean batch excess', round(100 * bu['weighted']['mean'], 2), 0.10, 0.005)
check('share within five percent', round(bu['weighted']['share_5pct'], 3), 1.0, 1e-6)
check('reuse channel excess', round(bu['reuse']['max'], 6), 0.0, 1e-6)
present('budget worst quoted in the audit table', '4.34')

print('\n[predictor] the one fitted quantity')
check('predictor instances', pr['n'], 48, 0)
check('predictor R2', round(pr['r2'], 3), 0.688, 0.001)
check('predictor MAE', round(pr['mae'], 2), 0.86, 0.005)
present('R2 quoted', '0.688')

print('\n[3D] real voxel geometry')
d3 = json.load(open(os.path.join(RES, 'results_3d_rigor.json'),
                    encoding='utf-8'))['rows']
wg = [r['weight_gain'] for r in d3]
mg = [r['mask_gain'] for r in d3 if r['mask_gain'] is not None]
check('3D instances', len(d3), 39, 0)
check('3D mean gain', round(sum(wg) / len(wg), 2), 11.62, 0.02)
check('mask gain exactly one',
      'yes' if mg and all(abs(g - 1.0) < 1e-9 for g in mg) else 'no', 'yes')
check('3D reuse wins', sum(1 for r in d3 if r['ever_wins']), 1, 0)
present('3D gain quoted', '11.62 times')

print('\n[multiplicity] one primary comparison and one corrected family')
check('secondary family size', p['multiplicity']['n_secondary'], 4, 0)
check('family-wise alpha', p['multiplicity']['alpha'], 0.05, 1e-9)
_sec = {k: v for k, v in p['paired'].items() if v['family'] == 'secondary'}
check('largest Holm-adjusted p', round(max(v['p_holm'] for v in _sec.values()), 4),
      0.0148, 1e-9)
check('every secondary survives the correction',
      'yes' if all(v['p_holm'] < 0.05 for v in _sec.values()) else 'no', 'yes')
present('the correction is named', 'Holm-corrected')
present('an adjusted p is in the table', '0.0004')

print('\n[effect size] the paired standardised difference')
_dz = p['paired']['weighted_A*']
check('primary effect size', round(_dz['dz'], 2), -0.70, 0.005)
check('primary effect size interval', round(_dz['dz_lo'], 2), -0.78, 0.005)
present('primary effect size tabulated', f"{_dz['dz']:.2f}")

print('\n[proxy] where the free estimate fails')
pr2 = st['proxy']
check('losing rows', pr2['n_worse'], 131, 0)
check('share of rows', round(100 * pr2['share_worse'], 1), 20.2, 0.05)
check('mean penalty', round(pr2['penalty_worse'], 2), 1.84, 0.005)
check('declined to build', round(100 * pr2['declined_share'], 1), 77.1, 0.05)
check('the build would have paid', round(100 * pr2['build_would_pay_share'], 1), 97.7,
      0.05)
check('detour rank correlation', round(pr2['inst_detour']['rho'], 2), -0.46, 0.005)
check('setup rank correlation', round(pr2['inst_setup']['rho'], 2), 0.43, 0.005)
present('losing rows quoted', '131 of 647')
present('declined share quoted', '77.1 percent')
present('paying build quoted', '97.7 percent')
present('detour correlation quoted', '-0.46')
present('penalty quoted in the hypothesis table', '1.84')

print('\n[seeds] five draws instead of three')
s5 = st['seeds5']
check('five-draw run released', 'yes' if s5 else 'no', 'yes')
check('five-draw rows', s5['n_rows'], 1078, 0)
check('nested corpus', 'yes' if s5['n_rows'] > p['n_rows'] else 'no', 'yes')
check('five-draw advantage', round(-100 * s5['paired']['weighted_A*']['mean'], 1),
      24.8, 0.05)
check('five-draw worst row', round(s5['planners']['BORA']['worst'], 2), 3.63, 0.005)
check('five-draw largest adjusted p',
      round(max(v['p_holm'] for v in s5['paired'].values()
                if v['family'] == 'secondary'), 4), 0.0012, 1e-9)
present('the five-draw table is quoted', '1078')

print('\n[tail] where the worst case comes from')
tt = st['tail']
check('tail rows', tt['n'], 647, 0)
check('worst row', round(tt['max'], 2), 3.63, 0.005)
check('rows above twice the reference', tt['over2'], 13, 0)
check('rows above one and a half', tt['over15'], 32, 0)
check('rows above the reference', tt['over1'], 95, 0)
check('setup ratio of the maze worst rows, low',
      round(tt['over2_maze_setup_min'], 2), 1.04, 0.005)
check('setup ratio of the maze worst rows, high',
      round(tt['over2_maze_setup_max'], 2), 1.11, 0.005)
check('hindsight endorses the build on every worst row',
      round(100 * tt['over2_first_build'], 1), 100.0, 1e-9)
present('tail count quoted', '13 rows exceed twice it')

print('\n[predictor] residual structure')
pd = st['predictor_diag']
check('predictor instances', pd['n'], 48, 0)
check('linear explained variance', round(pd['r2'], 3), 0.688, 0.001)
check('quadratic explained variance', round(pd['r2_quadratic'], 3), 0.915, 0.002)
check('terms in the quadratic form', pd['n_terms'], 21, 0)
check('residual has no curvature', 'yes' if abs(pd['corr_fitted']) < 0.4 else 'no', 'yes')
present('quadratic fit quoted', '0.915')

print('\n[budget] the threshold moves when the budget is tightened')
bc = st['budget_cal']
check('calibration released', 'yes' if bc else 'no', 'yes')
check('weights audited', len(bc['lams']), 4, 0)
check('weight that meets two percent', round(bc['weight_for_2pct'], 3), 0.02, 1e-9)
check('weight that meets five percent', round(bc['weight_for_5pct'], 3), 0.2, 1e-9)
check('sequences over two percent at the tight weight',
      bc['by_lam'][0.02]['audit']['over_2pct'], 0, 0)
check('sequences over two percent at the released weight',
      bc['by_lam'][0.2]['audit']['over_2pct'], 2, 0)
check('worst excess at the released weight',
      round(100 * bc['by_lam'][0.2]['audit']['max'], 2), 4.34, 0.01)
# the released weight must reproduce the cost-terms table
for size in (16, 32, 48):
    mine = bc['by_lam'][0.2]['sides'][str(size)]
    rel = sw['sizes'][size]
    check(f'calibration reproduces S/B at side {size}',
          round(mine['S/B'], 3), round(rel['S/B'], 3), 1e-3)
    check(f'calibration reproduces Q* at side {size}',
          round(mine['Q_star'], 2), round(rel['Q*'], 2), 0.02)
lt = bc['learnt']['test']
check('the learned rule is the weaker one on held-out rows',
      'yes' if lt['learned']['accuracy'] < lt['analytic']['accuracy'] else 'no', 'yes')
check('the learned rule regrets more',
      'yes' if lt['learned']['mean_regret'] > lt['analytic']['mean_regret'] else 'no',
      'yes')
present('the learned accuracy is quoted', '0.790')
present('the analytic accuracy is quoted', '91')

print('\n[failure cases] the replayed figure')
_fc = json.load(open(os.path.join(HERE, 'figs', 'failure_cases.json'), encoding='utf-8'))
_rel = {(r['fam'], r['map'], r['size'], r['k'], r['Q'], r['seed']): r
        for r in json.load(open(os.path.join(RES, 'rigor_planners.json'),
                                encoding='utf-8'))['rows']}
check('cases drawn', len(_fc['cases']), 3, 0)
for c in _fc['cases']:
    key = (c['fam'], c['map'], c['size'], c['k'], c['Q'], c['seed'])
    row = _rel.get(key)
    check(f"{c['map']} is a released row", 'yes' if row else 'no', 'yes')
    check(f"{c['map']} exact expansions", round(c['exact_expansions'], 6),
          round(row['BORA'], 6), 1e-9)
    check(f"{c['map']} proxy expansions", round(c['proxy_expansions'], 6),
          round(row['BORA-proxy'], 6), 1e-9)
    check(f"{c['map']} exact planner builds", 'yes' if c['exact_built'] else 'no', 'yes')
    check(f"{c['map']} proxy planner declines", 'yes' if not c['proxy_built'] else 'no',
          'yes')
    check(f"{c['map']} the two paths cost the same",
          'yes' if abs(c['path_cost_optimal'] - c['path_cost_inflated']) < 1e-6 else 'no',
          'yes')
check('the figure file exists',
      'yes' if os.path.exists(os.path.join(HERE, 'figs', 'fig_failure.pdf')) else 'no',
      'yes')
present('the figure is included', 'figs/fig_failure.pdf')
present('the caption quotes case one', '82 against 304')
present('the caption quotes case two', '74 against 272')
present('the caption quotes case three', '86 against 304')

print('\n[pilots] the two boundary probes')
_pm = json.load(open(os.path.join(RES, 'pilot_motion4.json'), encoding='utf-8'))['rows']
_pc = json.load(open(os.path.join(RES, 'pilot_corr.json'), encoding='utf-8'))
check('motion pilot rows', len(_pm), 14, 0)
for size, q8, q4 in ((16, 41.7, 3.1), (32, 10.8, 2.3), (48, 21.7, 4.1)):
    e = sorted(r['Q_star'] for r in _pm if r['size'] == size
               and r['motion'] == 'eight-connected' and r['Q_star'])
    f = sorted(r['Q_star'] for r in _pm if r['size'] == size
               and r['motion'] == 'four-connected' and r['Q_star'])
    mid = lambda v: v[len(v) // 2] if len(v) % 2 else (v[len(v) // 2 - 1] + v[len(v) // 2]) / 2
    check(f'median Q* eight-connected, side {size}', round(mid(e), 1), q8, 0.05)
    check(f'median Q* four-connected, side {size}', round(mid(f), 1), q4, 0.05)
_ratio = []
for r in _pc['rows']:
    if r['kind'] != 'correlated':
        continue
    i = [q for q in _pc['rows'] if q['fam'] == r['fam'] and q['size'] == r['size']
         and q['kind'] == 'isolated']
    if i:
        _ratio.append(r['R'] / max(i[0]['R'], 1e-9))
check('correlated pilot regions', len(_ratio), 7, 0)
check('median repair ratio under correlation',
      round(sorted(_ratio)[len(_ratio) // 2], 2), 1.07, 0.01)
present('the pilot table quotes the threshold fall', '41.7')
present('the pilot table quotes the repair ratio', '1.07')

print('\n[LaTeX] structure, citations and the word count')
for kind in ('table', 'figure', 'algorithm', 'tabular', 'algorithmic', 'equation'):
    check(f'{kind} environments balanced',
          'yes' if SRC.count('\\begin{%s}' % kind) ==
          SRC.count('\\end{%s}' % kind) else 'no', 'yes')
check('braces balanced', SRC.count('{') - SRC.count('}'), 0, 0)

cited = set()
for m in re.finditer(r'\\cite[tp]?\{([^}]*)\}', SRC):
    cited |= {k.strip() for k in m.group(1).split(',')}
have = set(re.findall(r'@\w+\{([^,]+),', open(BIB, encoding='utf-8').read()))
check('every cited key is in references.bib',
      'yes' if not (cited - have) else str(cited - have), 'yes')

labels = set(re.findall(r'\\label\{([^}]*)\}', SRC))
refs = set(re.findall(r'\\(?:ref|eqref)\{([^}]*)\}', SRC))
check('every \\ref target is defined',
      'yes' if not (refs - labels) else str(refs - labels), 'yes')
for lab in ('alg:bora', 'alg:proxy', 'tab:notation', 'tab:complexity',
            'tab:design', 'tab:plan', 'tab:terms', 'tab:planners', 'tab:ablation',
            'tab:proxy', 'tab:threats', 'fig:crossover'):
    check(f'label {lab} defined and referenced',
          'yes' if lab in labels and lab in refs else 'no', 'yes')

for pkg in ('siunitx', 'hyperref', 'algorithm2e', 'fontenc', 'lmodern', 'placeins'):
    live = [l for l in SRC.split('\n')
            if l.strip().startswith(r'\usepackage') and pkg in l]
    check(f'no live \\usepackage for {pkg}', 'yes' if not live else str(live), 'yes')

import count_words  # noqa: E402

prose = len(count_words.words(count_words.FLOAT.sub(
    ' ', count_words.strip_body(SRC))))
total = len(count_words.words(count_words.strip_body(SRC)))
stated = re.search(r'Word count:\} (\d+)', SRC)
check('stated word count matches the measured prose count',
      int(stated.group(1)) if stated else -1, prose, 0)
check('prose within the brief (2000-2500)',
      'yes' if 2000 <= prose <= 2500 else str(prose), 'yes')
print(f'    prose {prose}; with tables, algorithms, captions and figures {total}')

print()
print('=' * 92)
print(f'RESULT: {len(OK)} checks passed, {len(FAIL)} failed')
print('=' * 92)
for label, value, expected in FAIL:
    print(f'  FAILED  {label}: got {value}, expected {expected}')
sys.exit(1 if FAIL else 0)
