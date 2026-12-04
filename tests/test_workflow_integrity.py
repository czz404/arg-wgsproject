"""Offline regression tests with synthetic sample IDs and feature values."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import train_ipm_logistic as trainer


class WorkflowIntegrityTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def cli(self, name, *args, env=None, check=True):
        return subprocess.run(
            [sys.executable, SCRIPTS / name, *args], cwd=self.root,
            env=env, text=True, capture_output=True, check=check,
        )

    def test_scoring_distinguishes_absence_and_missing_data(self):
        model = DummyClassifier(strategy="prior").fit([[0, 1], [1, 0], [0, 0]], [0, 1, 0])
        joblib.dump({"model": model, "feature_columns": ["x", "y"]}, self.root / "logistic_l1_model.joblib")

        def score(matrix, *flags):
            (self.root / "matrix").write_text(matrix)
            self.cli("predict_drug_logistic_model.py", "--model-dir", ".", "--presence-tsv", "matrix",
                     "--out", "calls", "--threshold", "0.5", *flags)
            return pd.read_csv(self.root / "calls", sep="\t")

        calls = score("strain_id\tx\ty\na\t0\t1\nb\tbad\t0\nc\t1\t\nd\t2\t1\n")
        self.assertEqual(calls.predicted_phenotype.tolist(), ["S", "no_call", "no_call", "no_call"])
        self.assertTrue(calls.loc[1:, "score"].isna().all())
        self.assertTrue(calls.loc[1:, "no_call_reason"].notna().all())
        self.assertEqual(score("strain_id\tx\na\t0\n").predicted_phenotype[0], "no_call")
        self.assertEqual(score("strain_id\tx\na\t0\n", "--sparse-zero").predicted_phenotype[0], "S")
        self.assertEqual(score("strain_id\na\n", "--sparse-zero").predicted_phenotype[0], "no_call")

    def test_split_requires_exact_sample_identity_and_preserves_metadata(self):
        a, b = self.root / "matrix", self.root / "split"
        a.write_text("strain_id\tphenotype\tx\na\tS\t0\nb\tR\t1\n")
        header = "strain_id\tsplit\tsource\n"
        for rows, error in [
            ("a\ttrain\tX\na\ttest\tX\n", "Duplicate"),
            ("a\ttrain\tX\nc\ttest\tY\n", "Sample IDs differ"),
            ("a\ttrain\tX\nb\tother\tY\n", "Unexpected split"),
        ]:
            b.write_text(header + rows)
            with self.assertRaisesRegex(ValueError, error):
                trainer.prepare_model_table(a, b, "phenotype", ("source",))
        b.write_text(header + "b\ttest\tY\na\ttrain\tX\n")
        table, features, _ = trainer.prepare_model_table(a, b, "phenotype", ("source",))
        self.assertEqual(features, ["x"])
        self.assertEqual(table.source.tolist(), ["X", "Y"])
        a.write_text("strain_id\tphenotype\tx\na\tS\t0\na\tR\t1\n")
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            trainer.prepare_model_table(a, b, "phenotype")
        a.write_text("strain_id\tphenotype\tx\na\tS\t0\nb\tR\t1\n")
        b.write_text("strain_id\tsplit\tphenotype\nb\ttest\tS\na\ttrain\tS\n")
        with self.assertRaisesRegex(ValueError, "Conflicting metadata"):
            trainer.prepare_model_table(a, b, "phenotype")

    def test_nested_cv_uses_independent_group_columns(self):
        x = pd.DataFrame({"x": list(range(48))})
        y = x.x % 2
        inner = x.x // 4
        outer = (x.x // 2) % 6
        for outer_groups, inner_groups in [(outer, inner), (None, inner), (outer, None)]:
            fitted = []

            def fit(x_fit, y_fit, folds, seed, groups):
                if inner_groups is None:
                    self.assertIsNone(groups)
                else:
                    pd.testing.assert_series_equal(groups, inner_groups.loc[x_fit.index])
                fitted.append(x_fit.index)
                return DummyClassifier(strategy="prior").fit(x_fit, y_fit)

            with patch.object(trainer, "fit_l1_logistic_cv", side_effect=fit):
                scores = trainer.out_of_fold_scores(x, y, 3, 2, 42, outer_groups, inner_groups)
            self.assertTrue(np.isfinite(scores).all())
            self.assertEqual(len(fitted), 3)
            if outer_groups is not None:
                for fit_ids in fitted:
                    self.assertTrue(set(outer[fit_ids]).isdisjoint(outer[x.index.difference(fit_ids)]))

    def test_cache_commits_only_successful_output_and_checks_inputs(self):
        stub = self.root / "blastn"
        stub.write_text('#!/bin/sh\nprintf "%s" "$STUB_TEXT"\nexit "$STUB_STATUS"\n')
        stub.chmod(0o755)
        env = dict(os.environ, PATH=str(self.root) + os.pathsep + os.environ["PATH"])
        (self.root / "input").write_text("strain_id\tassembly_path\tpass_basic_qc\na\tquery\t1\n")
        (self.root / "query").write_text("synthetic input")
        for suffix in ["nhr", "nin", "nsq"]:
            (self.root / ("ref." + suffix)).touch()

        def run(*flags, status=0, text="", check=True):
            return self.cli("run_arg_blast.py", "--input-tsv", "input", "--blast-db", "ref", "--outdir", "out",
                            *flags, env=dict(env, STUB_STATUS=str(status), STUB_TEXT=text), check=check)

        output = self.root / "out/a.blast.tsv"
        self.assertNotEqual(run(status=1, text="partial", check=False).returncode, 0)
        self.assertFalse(output.exists())
        output.write_text("legacy partial")
        self.assertNotEqual(run("--reuse-only", check=False).returncode, 0)
        run()
        self.assertEqual(output.read_bytes(), b"")
        self.assertIn("reused: 1", run("--reuse-only").stdout)
        self.assertNotEqual(run("--overwrite", status=1, text="partial", check=False).returncode, 0)
        self.assertEqual(output.read_bytes(), b"")
        output.write_text("truncated")
        self.assertNotEqual(run("--reuse-only", check=False).returncode, 0)
        run(text="complete")
        (self.root / "ref.nin").write_text("new reference")
        self.assertNotEqual(run("--reuse-only", check=False).returncode, 0)
        run()
        (self.root / "query").write_text("new input")
        self.assertNotEqual(run("--reuse-only", check=False).returncode, 0)


if __name__ == "__main__":
    unittest.main()
