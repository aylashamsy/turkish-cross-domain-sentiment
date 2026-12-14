"""Tiny synthetic Day 8 fixtures. No production checkpoints or test data."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import pandas as pd
import tensorflow as tf

from src import domain_adaptation as da
from src.models import build_lstm_model


def fixture(root):
    data = root/"data/processed"
    data.mkdir(parents=True)
    sizes = {}
    for index, domain in enumerate(("movie", "hotel")):
        fingerprints = {}
        for i, split in enumerate(("train", "validation", "test")):
            n = 200 if not i else 8
            name = domain+"_"+split
            start = index*1000 + i*250
            frame = pd.DataFrame(dict(ReviewId=range(start, start+n), Type=domain.title()+" Review",
                                      cleaned_content=[f"{['bad', 'good'][j%2]} {start+j}" for j in range(n)],
                                      experiment_split=split, label=[0,1]*(n//2)))
            frame.to_csv(data/(name+".csv"), index=False)
            fingerprints[split] = da.fingerprint(frame)
            sizes[name] = n
        meta = root/f"results/lstm_tuning/{domain}/metadata"
        meta.mkdir(parents=True)
        da.save_json(meta/"run.json", dict(identity=dict(fingerprints=fingerprints)))
    tf.keras.utils.set_random_seed(777)
    (root/"models").mkdir()
    (root/"configs").mkdir()
    for domain, dim, units, drop in [("movie",4,3,.2), ("hotel",3,2,.5)]:
        vector = tf.keras.layers.TextVectorization(max_tokens=6, output_sequence_length=3,
                                                   standardize=None, split="whitespace")
        vector.set_vocabulary(["good", "bad", "a", "b"])
        model = build_lstm_model(vector, embedding_dim=dim, lstm_units=units, dropout_rate=drop)
        model(tf.constant(["good"]))
        path = root/f"models/{domain}_lstm_optimized.keras"
        model.save(path)
        base = root/f"results/lstm_tuning/{domain}"
        meta = base/"metadata"
        filename = f"{domain}_lstm_optimized_config.json"
        cfg = da.read_json(da.CONFIG_DIR/filename)
        cfg.update(max_vocabulary_size=6, actual_vocabulary_size=6, max_sequence_length=3,
                   embedding_dim=dim, lstm_units=units, learning_rate=.001)
        da.save_json(root/"configs"/filename, cfg)
        selected = dict(config=cfg, model_hash=da.checksum(path), trial_id=cfg["config_id"]+"-42",
                        identity=da.digest(da.read_json(meta/"run.json")["identity"]))
        da.save_json(meta/"selection.json", selected)
        for folder in ("tables", "figures", "predictions"):
            (base/folder).mkdir()
        targets, scores = {}, []
        for target in ("movie","hotel"):
            test = da.load_partition(data/f"{target}_test.csv")
            key = f"{domain}_to_{target}"
            prob = np.where(test.label, .8, .5)
            da.save_table(base/f"predictions/{key}.csv", {"ReviewId": test.ReviewId,
                          "True Label": test.label, "Predicted Label": (prob>.5).astype(int),
                          "Probability": prob})
            scores.append({"Source Domain":domain.title(), "Target Domain":target.title(),
                           "Model":"Optimized LSTM", "Partition":"Test", "Evaluation Samples":len(test),
                           "Vocabulary Size":6, "Macro F1":1.})
            da.save_table(base/f"tables/{key}_scores.csv", scores[-1:])
            for suffix in ("counts.csv", "percent.csv", "report.txt"):
                (base/f"tables/{key}_{suffix}").write_text("fixture")
            files = {p.relative_to(base).as_posix():da.checksum(p) for p in base.glob(f"*/{key}*")}
            targets[target.title()] = dict(state="completed", artifacts=files,
                                           fingerprint=da.fingerprint(test))
        da.save_table(base/"tables/test.csv", scores)
        (base/"figures/test_confusion.png").write_bytes(b"fixture")
        da.save_json(meta/"evaluation.json", dict(selection=selected, targets=targets))
        da.save_json(meta/"test.json", dict(selection=selected, sizes=dict(Movie=8,Hotel=8),
                     fingerprints={k:v["fingerprint"] for k,v in targets.items()},
                     table_hash=da.checksum(base/"tables/test.csv"),
                     figure_hash=da.checksum(base/"figures/test_confusion.png")))
    return sizes, root/"models/movie_lstm_optimized.keras"


class AdaptationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="day8-smoke-", dir=da.PROJECT_ROOT)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        sizes, self.path = fixture(self.root)
        config = da.read_json(da.CONFIG)
        config["max_epochs"] = 1
        da.save_json(self.root/"smoke.json", config)
        self.sha = da.checksum(self.path)
        for p in (patch.object(da, "PROJECT_ROOT", self.root),
                  patch.object(da, "CONFIG", self.root/"smoke.json"),
                  patch.object(da, "CONFIG_DIR", self.root/"configs"),
                  patch.dict(da.EXPECTED_SIZES, sizes),
                  patch.dict(da.SPECS, movie=(6,4,3,.2,.001,3), hotel=(6,3,2,.5,.001,3)),
                  patch.dict(da.COUNTS, movie=(4,100,124), hotel=(3,51,69))):
            p.start()
            self.addCleanup(p.stop)

    def test_sampling_and_oov(self):
        self.assertEqual(da.DIRECTIONS, {"movie_to_hotel": ("movie","hotel"),
                                        "hotel_to_movie": ("hotel","movie")})
        run = da.Runner(self.root)
        prev = set()
        for ratio, frame in da.nested(run.train, run.cfg["ratios"], 42).items():
            self.assertTrue(prev < set(frame.ReviewId) <= set(run.train.ReviewId))
            self.assertTrue(frame.equals(run.subsets[42,ratio]))
            self.assertEqual(frame.label.mean(), .5)
            prev = set(frame.ReviewId)
        with self.assertRaises(ValueError):
            da.nested(run.valid, [.1], 42)
        v = da.layers(tf.keras.models.load_model(self.path, compile=False))[0]
        stats = da.oov(v, pd.DataFrame(dict(cleaned_content=["good", "a x x z"])))
        self.assertEqual(stats, dict(eligible=4, oov=2, truncated=1, token_rate=.5,
                                     unique_rate=1/3, reviews_percent=50))
        self.assertEqual(da.metrics([0,1], np.array([.5,.6]))["Accuracy"], 1)
        with self.assertRaises(PermissionError):
            run.evaluate()

    def test_real_smoke(self):
        run = da.Runner(self.root, budget=4)
        original = da.weight_hashes(tf.keras.models.load_model(self.path, compile=False))
        for strategy, count in zip((*da.STRATEGIES, "scratch"), (4,100,124,124)):
            model, actual = da.initialize(self.path, "movie", strategy, .001, 42, self.sha, run.vocab)
            self.assertEqual(actual, count)
            self.assertEqual(int(model.optimizer.iterations.numpy()), 0)
            initial = da.weight_hashes(model)
            if strategy == "scratch":
                self.assertTrue(all(initial[k] != v for k,v in original.items()))
            else:
                self.assertEqual(initial, original)
            row = run.trial(strategy, .001, .1, 42)
            self.assertEqual(row["trainable"], count)
            self.assertTrue(0 <= row["Macro F1"] <= 1)
            self.assertEqual(row["epochs"], 1)
            for change in row["weight_changes"].values():
                self.assertEqual(change["changed"], change["trainable"])
            self.assertEqual(da.checksum(self.path), self.sha)
        self.assertEqual(len({r["subset"] for r in run.records.values()}), 1)
        restored = da.Runner(self.root)
        self.assertEqual(restored.trial("scratch", .001, .1, 42), row)
        run.final = dict(run_id=run.run_id, winner="full",
                         trials={k:v["checkpoint"] for k,v in run.records.items()})
        da.save_json(run.meta/"final.json", run.final)
        run.evaluate(enabled=True)
        self.assertEqual(len(pd.read_csv(run.tables/"evaluation.csv")), 8)
        with patch.object(tf.keras.Model, "predict", side_effect=AssertionError("Repeated inference")):
            run.evaluate(enabled=True)
        next((run.out/"predictions").glob("*.csv")).write_bytes(b"changed")
        with self.assertRaises(ValueError):
            run.evaluate(enabled=True)
        (run.out/"tables/token.txt").write_text("secret")
        (run.out/"tables/data.keras").write_bytes(b"model")
        with ZipFile(da.export(run.out)) as archive:
            self.assertIn("tables/oov.csv", archive.namelist())
            self.assertFalse(any(n.endswith((".keras",".txt")) for n in archive.namelist()))

    def test_metrics_and_ties(self):
        g = da.gains(.8,.6,.5,.75,.7)
        for key, value in dict(adaptation=.3, transfer_pp=10, forgetting=.15, retention_percent=80).items():
            self.assertAlmostEqual(g[key], value)
        best = {"Macro F1": .7, "Loss": .2, "trainable": 4, "config_id": "a"}
        for k,v in zip(best, [.6,.3,5,"b"]):
            self.assertLess(da.rank(best), da.rank({**best, k:v}))

    def test_resume_and_budget(self):
        def fake(spec, frame, path):
            path.write_bytes(b"tiny")
            return {"Macro F1": .6, "Loss": .3, "trainable": 4, "seconds": 1}, {"loss":[.3]}
        run = da.Runner(self.root, budget=10)
        run.fit = fake
        self.assertFalse(run.run())
        self.assertEqual(len(run.records), 10)
        (run.meta/"stage_A.json").unlink()
        resumed = da.Runner(self.root, budget=40)
        resumed.fit = fake
        self.assertTrue(resumed.run())
        self.assertEqual(len(resumed.records), 50)
        self.assertEqual(len(resumed.final["trials"]), 42)
        self.assertTrue((run.meta/"stage_A.json").exists())
        self.assertEqual(resumed.remaining, 0)
        self.assertTrue(da.Runner(self.root).run())
        next(run.models.glob("*.keras")).write_bytes(b"changed")
        with self.assertRaises(ValueError):
            da.Runner(self.root).run()

    def test_incompatible(self):
        run = da.Runner(self.root)
        run.cfg["max_epochs"] += 1
        with self.assertRaises(ValueError):
            run.run()
        with self.assertRaises(ValueError):
            da.initialize(self.path, "movie", "full", .001, 42, self.sha, "changed")
        subset = next(run.meta.glob("subset_*.json"))
        da.save_json(subset, {})
        with self.assertRaises(ValueError):
            da.Runner(self.root)
        with self.assertRaises(ValueError):
            da.initialize(self.path, "movie", "full", .001, 42, "bad", run.vocab)
        run.valid.to_csv(run.data/"hotel_train.csv", index=False)
        with self.assertRaises(ValueError):
            da.Runner(self.root)

    def test_reverse_and_diagnostics(self):
        run = da.Runner(self.root, "hotel_to_movie", budget=1)
        row = run.trial("partial", .001, .1, 42)
        self.assertEqual((row["trainable"], row["total"]), (51,69))
        self.assertTrue(run.train.Type.eq("Movie Review").all())
        model, _ = da.initialize(run.path, "hotel", "partial", .001, 42, run.sha, run.vocab)
        before = da.weight_hashes(model)
        with self.assertWarnsRegex(RuntimeWarning, "All learnable"):
            da.weight_changes(model, before, before)
        embedding = da.layers(model)[1]
        embedding.embeddings.assign_add(tf.ones_like(embedding.embeddings))
        with self.assertRaisesRegex(ValueError, "Frozen layer changed"):
            da.weight_changes(model, before, da.weight_hashes(model))

    def test_preflight(self):
        with patch.object(da, "metrics", side_effect=AssertionError("Scoring in preflight")):
            self.assertEqual(len(da.preflight(self.root)["sizes"]), 6)
        path = self.root/"data/processed/movie_test.csv"
        original = path.read_bytes()
        frame = da.load_partition(path)
        frame.loc[0, "cleaned_content"] = "changed"
        frame.to_csv(path, index=False)
        with patch.object(da.Runner, "fit") as fit, self.assertRaisesRegex(ValueError, "evaluation mismatch"):
            da.Runner(self.root, budget=1).run()
        fit.assert_not_called()
        path.write_bytes(original)
        base = self.root/"results/lstm_tuning/hotel"
        name = "predictions/hotel_to_movie.csv"
        pred = pd.read_csv(base/name)
        pred.loc[0, "ReviewId"] = -1
        pred.to_csv(base/name, index=False)
        with self.assertRaisesRegex(ValueError, "Changed baseline"):
            da.preflight(self.root)
        status = da.read_json(base/"metadata/evaluation.json")
        status["targets"]["Movie"]["artifacts"][name] = da.checksum(base/name)
        da.save_json(base/"metadata/evaluation.json", status)
        with self.assertRaisesRegex(ValueError, "Wrong baseline"):
            da.preflight(self.root)

    def test_cached_corruption_and_incomplete_combination(self):
        run = da.Runner(self.root, budget=1)
        def fake(spec, frame, path):
            path.write_bytes(b"tiny")
            return {"Macro F1": .6, "Loss": .3, "trainable": 4, "seconds": 1}, {"loss":[.3]}
        run.fit = fake
        args = ("full", .001, .1, 42)
        key = run.trial(*args)["trial_id"]
        for path in (run.models/f"{key}.keras", run.out/f"histories/{key}.csv"):
            original = path.read_bytes()
            path.write_bytes(b"damaged")
            with self.assertRaisesRegex(ValueError, "Corrupt trial"):
                run.trial(*args)
            path.write_bytes(original)
        for direction in da.DIRECTIONS:
            tables = run.out.parent/direction/"tables"
            tables.mkdir(parents=True, exist_ok=True)
            for name in ("evaluation_summary","gains_summary","oov"):
                (tables/f"{name}.csv").write_text("stale")
        with self.assertRaisesRegex(ValueError, "Incomplete evaluation"):
            da.combine(self.root)
