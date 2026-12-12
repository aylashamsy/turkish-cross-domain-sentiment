"""Filesystem regression tests with simulated fits. Run tensorflow_smoke separately."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd

from src import lstm_tuning as t

CONFIG = Path(t.__file__).resolve().parents[1] / "configs"


def fixture():
    baseline = t.read_json(CONFIG / "movie_lstm_config.json")
    baseline.pop("actual_vocabulary_size")
    search = t.read_json(CONFIG / "lstm_tuning_config.json")

    def frame(split, texts, start):
        return pd.DataFrame(dict(ReviewId=range(start, start + len(texts)), Type="Movie Review",
                                 experiment_split=split, cleaned_content=texts,
                                 label=[1, 0] * (len(texts) // 2)))

    train = frame("train", ["great story", "bad ending", "nice film", "boring plot",
                            "excellent acting", "terrible script", "good fun", "awful waste"], 0)
    valid = frame("validation", ["great film", "bad plot", "good acting", "terrible ending"], 10)
    return baseline, search, train, valid


def tensorflow_smoke():
    """Four real tiny fits, isolated from every production directory."""
    base, search, train, valid = fixture()
    base.update(max_vocabulary_size=8, max_sequence_length=5, embedding_dim=4,
                lstm_units=3, batch_size=4, max_epochs=2)
    search["space"].update(max_vocabulary_size=[5, 6, 7, 8], max_sequence_length=[5],
                           embedding_dim=[4], lstm_units=[3], batch_size=[4])
    # Keras interprets braces in some Windows system temp paths as format fields.
    with tempfile.TemporaryDirectory(dir=CONFIG.parent, prefix="smoke-") as tmp, patch.dict(
            t.EXPECTED_SIZES, movie_train=len(train), movie_validation=len(valid)):
        args = (Path(tmp), base, search, train, valid)
        run = t.prepare_run(*args, "new", {})
        import weakref
        models = []
        build = t.build_lstm_model

        def fresh(*args, **kwargs):
            model = build(*args, **kwargs)
            assert all(ref() is not model for ref in models)
            models.append(weakref.ref(model))
            return model

        with patch.object(t, "build_lstm_model", fresh), patch.object(
                t.tf.keras.backend, "clear_session", wraps=t.tf.keras.backend.clear_session) as clear:
            assert t.run_stage(run, "A") and t.run_stage(run, "B")
            assert len(models) == 4 and clear.call_count >= 8
        assert len(list((Path(tmp) / "checkpoints").glob("*.keras"))) == 3
        resumed = t.prepare_run(*args, "resume", {})
        with patch.object(t, "fit_trial", side_effect=AssertionError("Repeated fit")):
            assert t.run_stage(resumed, "B")
        t.prune(resumed)
        t.verify_retained(resumed)
        path = t.checkpoint_path(resumed, next(iter(t.retained(resumed))))
        path.write_bytes(b"damaged")
        with unittest.TestCase().assertRaisesRegex(ValueError, "required checkpoint"):
            t.prepare_run(*args, "resume", {})
        print("TensorFlow smoke passed", run["runtime"])


def simulated_fit(run, item, checkpoint):
    checkpoint.write_bytes(item["trial_id"].encode())
    metrics = t.calculate_metrics([0, 1], [0, 1])
    score = int(item["config_id"][:6], 16) / 2**24
    metrics["Macro F1"] = score if item["config"]["random_seed"] == 42 else 1 - score
    metrics["ROC-AUC"] = 1.
    record = dict(item, **metrics, status="completed", parameters=20, seconds=1.,
                  loss=.2, best_epoch=1, completed_epochs=2)
    return record, pd.DataFrame(dict(epoch=[1, 2], val_loss=[.2, .3]))


class TuningTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.base, self.search, self.train, self.valid = fixture()
        self.enterContext(patch.dict(t.EXPECTED_SIZES, movie_train=8, movie_validation=4))
        self.enterContext(patch.object(t, "fit_trial", simulated_fit))
        self.enterContext(patch.object(t.tf.keras.backend, "clear_session"))
        self.enterContext(patch.object(t.gc, "collect"))

        class Vocabulary:
            def __init__(self, texts, *, max_vocab_size, **kwargs):
                self.size = max_vocab_size

            def get_vocabulary(self):
                return ["word"] * self.size

        self.enterContext(patch.object(t, "build_text_vectorizer", Vocabulary))
        self.enterContext(patch("builtins.print"))
        self.run = self.prepare("new")

    def prepare(self, mode="resume"):
        return t.prepare_run(self.root, self.base, self.search, self.train, self.valid, mode, {})

    def test_identity_and_equivalent_caps(self):
        self.run["vocabularies"][50000] = (50000, "same")
        a = t.candidate(self.run, self.base)
        self.run["vocabularies"][75000] = self.run["vocabularies"][50000]
        b = t.candidate(self.run, dict(self.base, max_vocabulary_size=75000))
        self.assertEqual(a["trial_id"], b["trial_id"])
        c = t.candidate(self.run, dict(self.base, random_seed=123))
        self.assertEqual(c["config_id"], a["config_id"])
        self.assertNotEqual(c["trial_id"], a["trial_id"])

    def test_ties_and_seeds(self):
        rows = [dict(config_id=k, config=self.base, parameters=p, loss=l, **{"Macro F1": .8})
                for k, p, l in [("d", 1, 2), ("b", 2, 1), ("a", 2, 1), ("c", 1, 1)]]
        self.assertEqual([r["config_id"] for r in t.ranked(rows)], list("cabd"))
        for group in (rows[:1], [rows[0]] * 3):
            with self.assertRaises(ValueError):
                t.finalist_summary(group)

    def test_resume_search_and_export(self):
        self.search["trial_budget"] = 3
        self.assertTrue(t.run_stage(self.run, "A"))
        self.assertEqual(len(self.run["records"]), 1)
        self.assertFalse(t.run_stage(self.run, "B"))
        self.assertEqual(len(self.run["records"]), 3)
        self.search["trial_budget"] = 37
        run = self.prepare()
        self.assertFalse(t.run_stage(run, "C"))
        for stage, count, total in zip(t.STAGES[1:], [6, 4, 9, 9, 9, 3, 9], [6, 9, 13, 21, 29, 31, 37]):
            self.assertTrue(t.run_stage(run, stage))
            self.assertEqual(len(run["stages"][stage]["rows"]), count)
            self.assertEqual(len(run["records"]), total)
        run = self.prepare()
        self.assertTrue(t.run_stage(run, "H", restore_only=True))
        self.assertEqual(run["stages"]["H"]["winner"]["trial_id"],
                         t.ranked(run["records"].values())[2]["trial_id"])
        dest = t.finalize(run, self.root)
        original = dest.read_bytes()
        dest.unlink()
        self.assertEqual(t.finalize(run, self.root).read_bytes(), original)
        dest.write_bytes(b"wrong")
        with self.assertRaises(ValueError):
            t.finalize(run, self.root)
        dest.unlink()
        key = run["stages"]["H"]["winner"]["trial_id"]
        t.checkpoint_path(run, key).unlink()
        with self.assertRaises(ValueError):
            t.finalize(run, self.root)

    def test_incompatible_run(self):
        with patch.object(t, "implementation_hash", return_value="changed"):
            self.assertRaises(ValueError, self.prepare)
        self.train.loc[0, "cleaned_content"] = "different"
        self.assertRaises(ValueError, self.prepare)

    def test_partial_evaluation(self):
        from sklearn.metrics import f1_score
        from src.evaluation import sentiment_confusion_matrix, sentiment_report

        for stage in t.STAGES:
            self.assertTrue(t.run_stage(self.run, stage))
        t.finalize(self.run, self.root)
        out = self.run["out"]
        tables = out / "tables"
        notebook = t.read_json(next((CONFIG.parent / "notebooks").glob("06_lstm*.ipynb")))
        cell = next("".join(c["source"]) for c in notebook["cells"]
                    if "".join(c["source"]).startswith("def evaluate_selected"))
        plot = MagicMock()
        plot.subplots.return_value = (MagicMock(), [MagicMock(), MagicMock()])
        model = MagicMock()
        model.evaluate.return_value = {"loss": .2}
        scores = t.np.array([.9, .5, .7, .1])
        model.predict.side_effect = [scores, InterruptedError(), scores]
        frames = {d: self.valid.assign(ReviewId=range(i, i + 4), experiment_split="test",
                                      cleaned_content=self.valid.cleaned_content + d)
                  for i, d in [(20, "movie_test"), (30, "hotel_test")]}
        env = dict(tuning=t, tf=t.tf, pd=pd, np=t.np, run=self.run, out=out, tables=tables,
                   storage=self.root, directory=self.root, SOURCE="Movie", slug="movie",
                   train=self.train, validation=self.valid, partition=frames.__getitem__,
                   validate_partition_overlap=t.validate_partition_overlap,
                   separate_features=t.separate_features, create_tf_dataset=MagicMock(),
                   calculate_metrics=t.calculate_metrics, roc_auc_score=t.roc_auc_score,
                   f1_score=f1_score, sentiment_report=sentiment_report,
                   sentiment_confusion_matrix=sentiment_confusion_matrix,
                   plt=plot, sns=MagicMock(), display=MagicMock(), runtime={},
                   results=lambda name: pd.read_csv(tables / (name + ".csv")),
                   figure=lambda fig, name: (out / "figures" / (name + ".png")).write_bytes(b"plot"),
                   EVALUATE_TESTS=False)
        exec(cell, env)
        with patch.object(t.tf.keras.models, "load_model", return_value=model):
            evaluate = env["evaluate_selected"]
            self.assertRaises(InterruptedError, evaluate)
            status = t.read_json(out / "metadata/evaluation.json")
            self.assertEqual(status["targets"]["Movie"]["state"], "completed")
            self.assertEqual(status["targets"]["Hotel"]["state"], "in_progress")
            self.assertRaises(ValueError, t.evaluation_status, out, {"model_hash": "changed"})
            evaluate()
            evaluate()
            self.assertEqual(model.predict.call_count, 3)
            prediction = out / "predictions/movie_to_movie.csv"
            self.assertEqual(pd.read_csv(prediction)["Predicted Label"].tolist(), [1, 0, 1, 0])
            prediction.write_bytes(b"changed")
            self.assertRaises(ValueError, evaluate)

    def test_corruption(self):
        t.run_stage(self.run, "A")
        key = next(iter(self.run["records"]))
        out = self.run["out"]
        for path in [out / "histories" / (key + ".csv"), t.checkpoint_path(self.run, key)]:
            data = path.read_bytes()
            path.unlink()
            self.assertRaises(ValueError, self.prepare)
            path.write_bytes(b"changed")
            self.assertRaises(ValueError, self.prepare)
            path.write_bytes(data)
        path = out / "metadata/trials" / (key + ".json")
        record = t.read_json(path)
        for field, bad in [("best_epoch", 2), ("loss", .3), ("Macro F1", None),
                           ("vocabulary_hash", "wrong"), ("config_id", "wrong")]:
            t.save_json(path, dict(record, **{field: bad}))
            self.assertRaises(ValueError, self.prepare)
