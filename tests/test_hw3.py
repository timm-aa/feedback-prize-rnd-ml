import unittest
import numpy as np
import pandas as pd
from src.data import candidates
from src.metrics import score_spans
from src.hw3_diagnostics import typo_text, nested_group_ids, span_error_inventory


class HW3Tests(unittest.TestCase):
    def test_typos_preserve_words_and_candidate_boundaries(self):
        text = 'Important arguments support another position.\n\nStudents sometimes disagree!'
        changed, stats = typo_text("a", text, 1, 1001)
        self.assertEqual(len(text), len(changed))
        self.assertEqual(len(text.split()), len(changed.split()))
        self.assertEqual([(r['start'], r['end'], r['paragraph']) for r in candidates('a', text)],
                         [(r['start'], r['end'], r['paragraph']) for r in candidates('a', changed)])
        self.assertEqual(stats['changed_words'], stats['eligible_words'])
        self.assertGreater(stats['changed_words'], 0)

    def test_zero_noise_is_identity_and_rates_are_nested(self):
        text = ' '.join(['important argument student another position'] * 100)
        zero, _ = typo_text('x', text, 0, 10)
        low, _ = typo_text('x', text, .05, 10)
        high, _ = typo_text('x', text, .10, 10)
        self.assertEqual(zero, text)
        for a, b, c in zip(text.split(), low.split(), high.split()):
            if b != a:
                self.assertEqual(b, c)
        self.assertEqual(typo_text('x', text, .05, 10)[0], low)

    def test_training_subsets_are_nested_and_duplicate_groups_stay_together(self):
        docs = pd.DataFrame({'id': list('abcdefghij'), 'group': ['dup', 'dup'] + list('cdefghij')})
        a = nested_group_ids(docs, .2, 42)
        b = nested_group_ids(docs, .5, 42)
        c = nested_group_ids(docs, 1, 42)
        self.assertTrue(a <= b <= c)
        for selected in [a, b, c]:
            self.assertEqual('a' in selected, 'b' in selected)

    def test_diagnostic_matching_matches_scoring_with_duplicates_and_half_overlap(self):
        g = pd.DataFrame([('a', 'Claim', '0 1'), ('a', 'Claim', '2 3'), ('b', 'Lead', '0 1 2 3')],
                         columns=['id', 'discourse_type', 'predictionstring'])
        p = pd.DataFrame([('a', 'Claim', '0 1 2 3'), ('a', 'Claim', '0 1 2 3'), ('b', 'Lead', '2 3 4 5')],
                         columns=['id', 'class', 'predictionstring'])
        _, totals = span_error_inventory(g, p)
        _, counts, _ = score_spans(g, p)
        np.testing.assert_array_equal(totals, counts.sum(axis=0))


if __name__ == '__main__':
    unittest.main()
