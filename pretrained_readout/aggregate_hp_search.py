"""
Aggregate the tuned-readout HP searches and put them next to the matched-HP
results, to answer: does tuning close the ON/OFF gap to the single mask?

Reads, per (monkey, readout):
    <OUTPUT_DIR>/V1_top50_<layer>_<tag>_tuned_seed42<suffix>/study.json
and the matched-HP comparison:
    <OUTPUT_DIR>/klindt_vs_baseline_readout/summary_V1.json

Writes <OUTPUT_DIR>/klindt_vs_baseline_readout/hpsearch_summary_<area>.json and
prints a combined table.
"""
import os
import argparse
import json
import numpy as np
from train_encoding_cnn import OUTPUT_DIR

TAGS = {'single': 'klindtreadout', 'onoff': 'klindtreadout_onoff', 'threeway': 'klindtreadout_threeway'}
LABELS = {'single': 'Factorized single', 'onoff': 'Factorized ON/OFF', 'threeway': 'ON/OFF/Mixed (#2)'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--area', default='V1')
    ap.add_argument('--n-neurons', type=int, default=50)
    ap.add_argument('--layer', default='Conv2d_4a_3x3')
    ap.add_argument('--monkeys', nargs='+', default=['monkeyN', 'monkeyF'])
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()

    cmp_dir = os.path.join(OUTPUT_DIR, 'klindt_vs_baseline_readout')
    matched = {}
    mpath = os.path.join(cmp_dir, f'summary_{args.area}.json')
    if os.path.exists(mpath):
        with open(mpath) as f:
            matched = json.load(f)

    out = {}
    for monkey in args.monkeys:
        suffix = f"_{monkey}" if monkey != "monkeyN" else ""
        out[monkey] = {}
        m_models = matched.get(monkey, {}).get('models', {})
        ceiling = matched.get(monkey, {}).get('ceiling_corr_mean', None)

        rows = []
        # baseline (matched only, no tuning)
        if 'Gaussian (baseline)' in m_models:
            rows.append(('Gaussian (baseline)', m_models['Gaussian (baseline)']['mean'], None, {}))

        for ro in ['single', 'onoff', 'threeway']:
            tag = TAGS[ro]
            matched_test = m_models.get(LABELS[ro], {}).get('mean', None)
            tuned_test, best_params = None, {}
            sj = os.path.join(OUTPUT_DIR,
                              f"{args.area}_top{args.n_neurons}_{args.layer}_{tag}_tuned_seed{args.seed}{suffix}",
                              'study.json')
            if os.path.exists(sj):
                with open(sj) as f:
                    s = json.load(f)
                tuned_test = s.get('final_test_corr')
                best_params = s.get('best_params', {})
            rows.append((LABELS[ro], matched_test, tuned_test, best_params))

        out[monkey] = {'ceiling': ceiling, 'rows': [
            {'model': r[0], 'matched_test': r[1], 'tuned_test': r[2], 'best_params': r[3]} for r in rows]}

        print(f"\n===== {args.area} {monkey}  (noise ceiling r = {ceiling}) =====")
        print(f"{'model':22s} {'matched':>9s} {'tuned':>9s} {'Δ(tuned-matched)':>17s}")
        for r in rows:
            label, mt, tt, _ = r
            mt_s = f"{mt:.4f}" if mt is not None else "   -   "
            tt_s = f"{tt:.4f}" if tt is not None else "   -   "
            d_s = f"{tt - mt:+.4f}" if (mt is not None and tt is not None) else "    -   "
            print(f"{label:22s} {mt_s:>9s} {tt_s:>9s} {d_s:>17s}")
        # winner among tuned (fall back to matched)
        best_label, best_val = None, -1
        for r in rows:
            v = r[2] if r[2] is not None else r[1]
            if v is not None and v > best_val:
                best_val, best_label = v, r[0]
        print(f"  -> best (tuned where available): {best_label} = {best_val:.4f}")

    with open(os.path.join(cmp_dir, f'hpsearch_summary_{args.area}.json'), 'w') as f:
        json.dump(out, f, indent=2)
    print(f"\nsaved -> {os.path.join(cmp_dir, f'hpsearch_summary_{args.area}.json')}")


if __name__ == '__main__':
    main()
