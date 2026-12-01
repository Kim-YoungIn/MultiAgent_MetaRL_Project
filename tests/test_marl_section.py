"""Artifact and evidence checks for the multi-agent report handoff."""
import csv
import os
from pathlib import Path
import re
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
SECTION = ROOT / 'handoff/marl_section/section.tex'
BIB = ROOT / 'handoff/marl_section/references_ma.bib'

def row(path, **filters):
    with (ROOT / path).open(newline='') as f:
        rows = [r for r in csv.DictReader(f) if all(r[k] == v for k, v in filters.items())]
    if len(rows) != 1:
        raise AssertionError((filters, len(rows)))
    return rows[0]

class MultiAgentSectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tex = SECTION.read_text()

    def test_figures_regenerate_and_paths_exist(self):
        env = dict(os.environ, MPLCONFIGDIR='/tmp/mpl')
        subprocess.run([sys.executable, str(ROOT / 'scripts/plot_marl_section.py')], cwd=ROOT, env=env, check=True)
        paths = re.findall(r'\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}', self.tex)
        self.assertEqual(len(paths), 2)
        for path in paths:
            p = (SECTION.parent / path) if (SECTION.parent / path).exists() else (ROOT / path)
            self.assertTrue(p.is_file())
            self.assertTrue(0 < p.stat().st_size < 80000)
            self.assertEqual(p.read_bytes()[:5], b'%PDF-')

    def test_citations_bibliography(self):
        citations = set()
        for group in re.findall(r'\\citep?\{([^}]+)\}', self.tex):
            citations.update(s.strip() for s in group.split(','))
        keys = set(re.findall(r'@\w+\s*\{\s*([^,]+),', BIB.read_text()))
        self.assertTrue(citations)
        self.assertTrue(all(k.startswith('ma_') for k in citations))
        self.assertEqual(citations, keys)

    def test_no_tracking_jargon(self):
        banned = r'Exp [1246]|Exp 3B|D-031|\bU[124]\b|U3-A|\bP[123]\b|Stage [12]|Layer 2|Gate 0|TASK-|SUPPORTED_POS|SUPPORTED_NEG|RESOLVED_NULL|INCONCLUSIVE'
        self.assertIsNone(re.search(banned, self.tex))

    def test_balanced_structure(self):
        stack = []
        for kind, name in re.findall(r'\\(begin|end)\{([^}]+)\}', self.tex):
            if kind == 'begin': stack.append(name)
            else:
                self.assertTrue(stack)
                self.assertEqual(stack.pop(), name)
        self.assertFalse(stack)
        depth = 0
        for m in re.finditer(r'(?<!\\)[{}]', self.tex):
            depth += 1 if m.group() == '{' else -1
            self.assertGreaterEqual(depth, 0)
        self.assertEqual(depth, 0)

    def test_selected_numbers_against_sealed_tables(self):
        r = row('results/ccs_followup/tables/r3_n10_methods.csv', method='r3_drqn_aux_yr')
        for field, number in [('native_mean', '17.15'), ('oracle_post_k_mean', '18.04'), ('native_median', '16.90')]:
            self.assertEqual(f'{float(r[field]):.2f}', number)
            self.assertIn(number, self.tex)
        p = row('results/ccs_utilization/tables/ccs_exp4_methods.csv', method='exp4_structural_planner')
        self.assertEqual(f"{float(p['total_mean']):.1f}", '114.4')
        self.assertIn('114.4', self.tex)
        f = row('results/ccs_followup/tables/f1_audit_summary.csv', deployment='continuous', method='exp6_vanilla')
        self.assertEqual(f"{float(f['total_median']):.2f}", '17.15')
        a = row('results/equiv_untie_maml/tables/untie_maml_selfplay_methods.csv', condition='baseline_shared_labels', method='equiv_untie_head_maml2', K='4')
        self.assertEqual(f"{float(a['welfare_mean']):.2f}", '20.08')
        self.assertIn('20.08', self.tex)

if __name__ == '__main__': unittest.main()
