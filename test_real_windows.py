import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tools import validate_auto_windows as windows


class RealWindowTests(unittest.TestCase):
    def setUp(self):
        self.label = dict(id='switch', size=100, mtime_ns=230, profile='live', start=10., end=15.,
                          mode='spectator', expected=[11., 11.6])
        self.result = dict(window=dict(id='switch', profile='live', start=10., end=15.),
                           identity=dict(size=100, mtime_ns=230), status='complete', coverage=[10., 15.],
                           hits=[11.3, 11.4], events=[dict(ts=t, view_id='a') for t in (11.3, 11.4)],
                           perspective=dict(views=[dict(id='a', mode='spectator')]),
                           review=[dict(reason='counter_change_unconfirmed', ts=11.6)])

    def test_scoring_pairs_each_observation_once_and_keeps_pending_separate(self):
        for n, matches, misses in [(2, 2, 0), (1, 1, 1), (0, 0, 2)]:
            result = dict(self.result, hits=self.result['hits'][:n], events=self.result['events'][:n])
            score = windows.score_windows([self.label], [result])
            self.assertEqual((score['tp'], score['fn'], score['fp']), (matches, misses, 0))
            self.assertEqual(score['review_count'], 1)
            self.assertEqual(score['recall'], matches / 2)
        wrong = dict(self.result, perspective=dict(views=[dict(id='a', mode='personal')]))
        for label, result, misses in [(self.label, wrong, 2), (dict(self.label, expected=[]), self.result, 0)]:
            score = windows.score_windows([label], [result])
            self.assertEqual((score['tp'], score['fn'], score['fp']), (0, misses, 2))
            self.assertEqual(score['precision'], 0)

    def test_partial_stale_duplicate_and_truncated_windows_cannot_pass(self):
        for records in ([], [dict(self.result, status='failed')], [dict(self.result, coverage=[10., 14.])],
                        [dict(self.result, identity=dict(size=99, mtime_ns=230))],
                        [dict(self.result, hits=[])], [self.result, self.result]):
            with self.assertRaises(ValueError):
                windows.score_windows([self.label], records)

    def test_offline_cli_writes_scores_and_returns_nonzero_for_misses(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            labels, records = root / 'labels.json', root / 'input.json'
            labels.write_text(json.dumps([self.label]), encoding='utf8')
            for n, code in [(1, 3), (2, 0)]:
                result = dict(self.result, hits=self.result['hits'][:n], events=self.result['events'][:n])
                records.write_text(json.dumps([result]), encoding='utf8')
                run = subprocess.run([sys.executable, windows.__file__, '--results', str(records),
                                      '--labels', str(labels), '--output', str(root)], capture_output=True)
                self.assertEqual(run.returncode, code, run.stderr)
                score = json.loads((root / 'score.json').read_text(encoding='utf8'))
                self.assertEqual(score['tp'], n)
                self.assertEqual(score['fn'], 2 - n)
            records.write_text('[]', encoding='utf8')
            run = subprocess.run(run.args, capture_output=True)
            self.assertEqual(run.returncode, 1)
            self.assertEqual(json.loads((root / 'score.json').read_text(encoding='utf8'))['status'], 'invalid')
