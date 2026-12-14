"""Day 8. Validation drives all selection. Only evaluate() opens test labels."""
import hashlib
import platform
import warnings
from itertools import product
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import pandas as pd
import sklearn
import tensorflow as tf
from sklearn.metrics import f1_score, roc_auc_score, log_loss

from .config import PROJECT_ROOT, CONFIG_DIR
from .data_loader import EXPECTED_SIZES, load_partition, validate_partition, separate_features
from .data_splitting import validate_partition_overlap
from .evaluation import calculate_metrics, sentiment_report, sentiment_confusion_matrix
from .lstm import create_tf_dataset, create_lstm_callbacks, train_lstm_model
from .lstm_tuning import (checksum, digest, fingerprint, implementation_hash, read_json,
                          save_json, save_table)
from .models import compile_lstm_model

DIRECTIONS = {"movie_to_hotel": ("movie", "hotel"), "hotel_to_movie": ("hotel", "movie")}
SPECS = {"movie": (50000, 128, 64, .2, .0005, 512),
         "hotel": (30000, 64, 32, .5, .001, 512)}
COUNTS = {"movie": (65, 49473, 6449473), "hotel": (33, 12449, 1932449)}
STRATEGIES = ("head_only", "partial", "full")
CONFIG = CONFIG_DIR / "domain_adaptation_config.json"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def freeze(path, value):
    if path.exists():
        require(read_json(path) == value, f"Incompatible or corrupt {path}")
    else:
        save_json(path, value)


def partitions(directory, *, tests=False):
    """Audit test IDs/text without loading test labels during search."""
    frames = {}
    for name, size in EXPECTED_SIZES.items():
        domain, split = name.split("_")
        path = directory / f"{name}.csv"
        if split == "test" and not tests:
            frame = pd.read_csv(path, keep_default_na=False,
                                usecols=["ReviewId", "cleaned_content", "Type", "experiment_split"])
            require(len(frame) == size and frame.ReviewId.is_unique
                    and frame.experiment_split.eq(split).all()
                    and frame.cleaned_content.str.strip().ne("").all(), name)
        else:
            frame = load_partition(path)
            validate_partition(frame, size=size, split=split)
            require(frame.label.nunique() == 2, name)
        require(frame.Type.eq(domain.title() + " Review").all()
                and frame.ReviewId.astype(str).str.strip().ne("").all(), name)
        frames[name] = frame
    validate_partition_overlap(frames)
    return frames


def nested(train, ratios, seed):
    """Round totals and positive quotas half up, taking fixed shuffled class prefixes."""
    require(train.experiment_split.eq("train").all() and train.ReviewId.is_unique
            and set(train.label) == {0, 1}, "Expected binary training partition")
    rng = np.random.default_rng(seed)
    neg, pos = [rng.permutation(np.flatnonzero(train.label == c)) for c in (0, 1)]
    result = {}
    for ratio in ratios:
        n = min(len(train), max(2, int(len(train) * ratio + .5)))
        k = min(len(pos), n - 1, max(1, n - len(neg), int(n * len(pos) / len(train) + .5)))
        result[ratio] = train.iloc[np.sort(np.r_[neg[:n-k], pos[:k]])]
    return result


def layers(model):
    L = tf.keras.layers

    def leaves(parent):
        for layer in parent.layers:
            if isinstance(layer, tf.keras.Model):
                yield from leaves(layer)
            elif not isinstance(layer, L.InputLayer):
                yield layer

    parts = list(leaves(model))
    require([type(x) for x in parts] == [L.TextVectorization, L.Embedding, L.LSTM,
                                        L.Dropout, L.Dense], "Unexpected Day 7 layer structure")
    return parts


def vocabulary(vector):
    cfg = vector.get_config()
    return digest([cfg, vector.get_vocabulary()])


def inspect_model(model, domain):
    v, e, r, d, h = layers(model)
    size, dim, units, drop, _, length = SPECS[domain]
    cfg = v.get_config()
    require((cfg["max_tokens"], v.vocabulary_size(), cfg["output_sequence_length"],
             cfg["standardize"], cfg["split"], cfg["output_mode"], cfg["ngrams"],
             e.input_dim, e.output_dim, e.mask_zero, r.units, r.return_sequences,
             r.dropout, r.recurrent_dropout, d.rate, h.units, h.activation.__name__,
             model.count_params()) ==
            (size, size, length, None, "whitespace", "int", None, size, dim, True,
             units, False, 0., 0., drop, 1, "sigmoid", COUNTS[domain][-1])
            and v.get_vocabulary()[:2] == ["", "[UNK]"]
            and model.input_shape == (None,) and model.output_shape == (None, 1)
            and model.inputs[0].dtype == "string" and not r.go_backwards
            and r.activation.__name__ == "tanh" and r.recurrent_activation.__name__ == "sigmoid",
            f"Unexpected serialized architecture for {domain}")
    return vocabulary(v)


def oov(vector, frame):
    """Measure only visible tokens. Whitespace splitting matches Day 7."""
    eligible = unknown = affected = truncated = 0
    unique = set()
    length = vector.get_config()["output_sequence_length"]
    for start in range(0, len(frame), 256):
        texts = tf.constant(frame.cleaned_content.iloc[start:start+256].tolist())
        ids = vector(texts).numpy()
        eligible += int((ids != 0).sum())
        unknown += int((ids == 1).sum())
        affected += int((ids == 1).any(axis=1).sum())
        tokens = tf.strings.split(texts)
        truncated += int(tf.reduce_sum(tf.maximum(tokens.row_lengths() - length, 0)))
        unique.update(tokens[:, :length].flat_values.numpy().tolist())
    known = {s.encode() for s in vector.get_vocabulary()[2:]}
    return dict(eligible=eligible, oov=unknown, truncated=truncated,
                token_rate=unknown / max(1, eligible),
                unique_rate=len(unique - known) / max(1, len(unique)),
                reviews_percent=100 * affected / len(frame))


def initialize(path, domain, strategy, rate, seed, expected_hash, vocab):
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed)
    require(checksum(path) == expected_hash, "Day 7 checkpoint SHA-256 mismatch")
    model = tf.keras.models.load_model(path, compile=False)
    require(inspect_model(model, domain) == vocab, "Source vocabulary changed")
    if strategy == "scratch":
        # Clone topology only. Copy the one non-learned lookup table explicitly.
        source_weights = weight_hashes(model)
        words = layers(model)[0].get_vocabulary()
        model = tf.keras.models.clone_model(model)
        layers(model)[0].set_vocabulary(words)
        require(inspect_model(model, domain) == vocab, "Scratch vocabulary mismatch")
        require(all(source_weights[k] != value for k, value in weight_hashes(model).items()),
                "Scratch layer duplicates pretrained weights")
    vector_trainable = layers(model)[0].trainable
    model.trainable = True
    v, e, r, _, h = layers(model)
    v.trainable = vector_trainable
    e.trainable = strategy in ("full", "scratch")
    r.trainable = strategy != "head_only"
    h.trainable = True
    count = sum(int(np.prod(w.shape)) for w in model.trainable_weights)
    index = STRATEGIES.index(strategy) if strategy != "scratch" else 2
    require(count == COUNTS[domain][index], f"Unexpected trainable count {count}")
    return compile_lstm_model(model, learning_rate=rate), count


def weight_hashes(model):
    return {type(layer).__name__: hashlib.sha256(b"".join(
        w.tobytes() for w in layer.get_weights())).hexdigest()
        for layer in layers(model) if layer.weights}


def weight_changes(model, before, after):
    changes = {}
    for layer in layers(model):
        name = type(layer).__name__
        if name not in before:
            continue
        changed = before[name] != after[name]
        changes[name] = dict(trainable=layer.trainable, changed=changed)
        require(layer.trainable or not changed, f"Frozen layer changed: {name}")
        if layer.trainable and not changed:
            warnings.warn(f"Trainable {name} unchanged at best epoch", RuntimeWarning)
    if not any(item["changed"] for item in changes.values()):
        warnings.warn(f"All learnable weights unchanged: {changes}", RuntimeWarning)
    return changes


def metrics(y, p):
    pred = (p > .5).astype(int)
    return {**calculate_metrics(y, pred), "Weighted F1": f1_score(y, pred, average="weighted"),
            "ROC-AUC": roc_auc_score(y, p), "Loss": log_loss(y, p.astype(float))}


def gains(target, source, zero, original, scratch):
    require(original > 0, "Undefined source retention")
    values = dict(adaptation=target-zero, transfer=target-scratch, forgetting=original-source)
    return {**values, **{k+"_pp": 100*v for k, v in values.items()},
            "retention_percent": 100*source/original}


def rank(row):
    return (-row["Macro F1"], row["Loss"], row["trainable"], row["config_id"])


def summarize(rows, keys):
    frame = pd.DataFrame(rows)
    columns = frame.select_dtypes("number").columns.difference([*keys, "seed"])
    grouped = frame.groupby(keys)[columns]
    return grouped.mean().join(grouped.std().add_suffix("_sd")).reset_index()


def selection(domain):
    base = PROJECT_ROOT / "results/lstm_tuning" / domain / "metadata"
    item = read_json(base / "selection.json")
    cfg = read_json(CONFIG_DIR / f"{domain}_lstm_optimized_config.json")
    size, dim, units, drop, lr, length = SPECS[domain]
    expected = dict(max_vocabulary_size=size, actual_vocabulary_size=size, embedding_dim=dim,
                    lstm_units=units, dropout_rate=drop, learning_rate=lr, max_sequence_length=length,
                    batch_size=64, source_domain=domain.title(), classification_threshold=.5,
                    random_seed=42, mask_zero=True, return_sequences=False, standardize=None,
                    split="whitespace", optimizer="Adam", loss="BinaryCrossentropy")
    require(item["config"] == cfg and item["trial_id"] == cfg["config_id"] + "-42"
            and all(cfg[k] == v for k, v in expected.items())
            and digest(read_json(base / "run.json")["identity"]) == item["identity"],
            f"Day 7 selection/config mismatch for {domain}")
    return item


def verified_file(path, expected):
    # Git on Windows may convert tracked Day 7 text files to CRLF.
    require(checksum(path) == expected or (path.suffix in (".csv", ".txt") and
            hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() == expected),
            f"Changed baseline {path.name}")


def baseline(domain, target, frame, selected, *, integrity_only=False):
    base = PROJECT_ROOT / "results/lstm_tuning" / domain
    audit = read_json(base / "metadata/test.json")
    status = read_json(base / "metadata/evaluation.json")
    entry = status["targets"][target.title()]
    require(status["selection"] == audit["selection"] == selected
            and audit["fingerprints"][target.title()] == entry["fingerprint"] == fingerprint(frame)
            and audit["sizes"][target.title()] == len(frame)
            and entry["state"] == "completed", f"Day 7 evaluation mismatch for {domain} → {target}")
    key = f"{domain}_to_{target}"
    names = {f"tables/{key}_{suffix}" for suffix in
             ("report.txt", "scores.csv", "counts.csv", "percent.csv")}
    names.add(f"predictions/{key}.csv")
    require(set(entry["artifacts"]) == names, "Incomplete Day 7 evaluation")
    for name in names:
        verified_file(base/name, entry["artifacts"][name])
    verified_file(base/"tables/test.csv", audit["table_hash"])
    verified_file(base/"figures/test_confusion.png", audit["figure_hash"])
    pred = pd.read_csv(base/f"predictions/{key}.csv")
    scores = pd.read_csv(base/f"tables/{key}_scores.csv")
    require(len(scores) == 1, "Expected one baseline row")
    score = scores.iloc[0]
    require(score["Source Domain"] == domain.title() and score["Target Domain"] == target.title()
            and score["Model"] == "Optimized LSTM" and score["Partition"] == "Test"
            and np.array_equal(pred.ReviewId, frame.ReviewId)
            and score["Evaluation Samples"] == len(frame)
            and score["Vocabulary Size"] == selected["config"]["actual_vocabulary_size"]
            and pred.Probability.between(0, 1).all()
            and np.array_equal(pred["True Label"], frame.label)
            and np.array_equal(pred["Predicted Label"], pred.Probability > .5),
            f"Wrong baseline {key}")
    if integrity_only:
        return
    require(np.isclose(score["Macro F1"], metrics(frame.label, pred.Probability)["Macro F1"]),
            f"Inconsistent baseline metric {key}")
    return float(score["Macro F1"])


def preflight(storage):
    """Integrity only. Return hashes and sizes, never labels, predictions or scores."""
    storage = Path(storage)
    data = storage/"data/processed"
    frames = partitions(data, tests=True)
    audit = dict(sizes={k: len(v) for k,v in frames.items()}, models={}, vocabularies={},
                 datasets={k: checksum(data/(k+".csv")) for k in frames})
    for domain in SPECS:
        selected = selection(domain)
        reference = read_json(PROJECT_ROOT / f"results/lstm_tuning/{domain}/metadata/run.json")
        for split in ("train", "validation"):
            require(reference["identity"]["fingerprints"][split] ==
                    fingerprint(frames[domain+"_"+split]), f"Changed {domain} {split}. Check pandas version.")
        for target in SPECS:
            baseline(domain, target, frames[target+"_test"], selected, integrity_only=True)
        path = storage/"models"/f"{domain}_lstm_optimized.keras"
        require(checksum(path) == selected["model_hash"], f"Invalid Day 7 model {path}")
        model = tf.keras.models.load_model(path, compile=False)
        audit["models"][domain] = selected["model_hash"]
        audit["vocabularies"][domain] = inspect_model(model, domain)
        del model
    return audit


class Runner:
    """Single writer per direction. Budget counts new fits in this session."""

    def __init__(self, storage, direction=None, budget=None):
        cfg = read_json(CONFIG)
        default_direction = cfg.pop("direction")
        self.direction = direction or default_direction
        self.source, self.target = DIRECTIONS[self.direction]
        self.evaluate_test = cfg.pop("evaluate_test")
        default = cfg.pop("budget")
        self.remaining = default if budget is None else budget
        require(type(self.remaining) is int and 0 <= self.remaining <= 50, "Invalid trial budget")
        self.cfg = cfg
        self.config_hash = digest(cfg)
        self.storage = Path(storage)
        self.data = self.storage / "data/processed"
        self.out = self.storage / "results/domain_adaptation" / self.direction
        self.meta = self.out / "metadata"
        self.tables = self.out / "tables"
        self.models = self.storage / "models/domain_adaptation" / self.direction
        self.path = self.storage / "models" / f"{self.source}_lstm_optimized.keras"
        audit = preflight(self.storage)
        self.selected = selection(self.source)
        self.sha = self.selected["model_hash"]
        require(checksum(self.path) == self.sha, f"Invalid Day 7 model {self.path}")
        self.frames = partitions(self.data)
        self.train = self.frames[self.target+"_train"]
        self.valid = self.frames[self.target+"_validation"]
        tf.keras.utils.set_random_seed(42)
        tf.config.experimental.enable_op_determinism()
        model = tf.keras.models.load_model(self.path, compile=False)
        self.vocab = inspect_model(model, self.source)
        require(self.vocab == audit["vocabularies"][self.source], "Source changed after preflight")
        env = dict(python=platform.python_version(), tensorflow=tf.__version__,
                   keras=tf.keras.__version__, numpy=np.__version__, pandas=pd.__version__,
                   sklearn=sklearn.__version__, devices=[
                       tf.config.experimental.get_device_details(d).get("device_name", d.name)
                       for d in tf.config.list_physical_devices()])
        identity = dict(direction=self.direction, config=cfg, source=self.selected,
                        vocabulary=self.vocab, implementation=digest([implementation_hash(),
                        checksum(Path(__file__))]), environment=env, environment_hash=digest(env),
                        config_hash=self.config_hash,
                        datasets={k: checksum(self.data / (k+".csv")) for k in self.frames})
        require(identity["datasets"] == audit["datasets"], "Data changed during preflight")
        self.run_id = digest(identity)
        manifest = self.meta / "run.json"
        if not manifest.exists():
            require(not list(self.meta.glob("trial_*.json")) and not list(self.models.glob("*.keras")),
                    "Missing run identity for existing trials")
        for folder in (self.meta, self.tables, self.models, self.out/"histories",
                       self.out/"predictions", self.out/"figures"):
            folder.mkdir(exist_ok=True, parents=True)
        freeze(manifest, dict(identity=identity, run_id=self.run_id))
        self.subsets = {}
        for seed in cfg["seeds"]:
            for ratio, frame in nested(self.train, cfg["ratios"], seed).items():
                ids = frame.ReviewId.tolist()
                freeze(self.meta / f"subset_{seed}_{ratio}.json",
                       dict(ids=ids, fingerprint=digest(ids), n=len(ids), positive=int(frame.label.sum()),
                            negative=int(len(ids)-frame.label.sum())))
                self.subsets[seed, ratio] = frame
        vector = layers(model)[0]
        self.analysis = [dict(split=s, **oov(vector, f)) for s, f in
                         (("train", self.train), ("validation", self.valid))]
        if not (self.tables/"oov.csv").exists():
            save_table(self.tables/"oov.csv", self.analysis)
        self.records = {}
        self.final = None

    def fit(self, spec, frame, path):
        model, count = initialize(self.path, self.source, spec["strategy"], spec["rate"],
                                  spec["seed"], self.sha, self.vocab)
        before = weight_hashes(model)
        train = create_tf_dataset(*separate_features(frame), shuffle=True, seed=spec["seed"],
                                  batch_size=self.cfg["batch_size"])
        valid = create_tf_dataset(*separate_features(self.valid), batch_size=self.cfg["batch_size"])
        temp = path.with_suffix(".pending.keras")
        history, seconds = train_lstm_model(
            model, train, valid, epochs=self.cfg["max_epochs"], verbose=0,
            callbacks=create_lstm_callbacks(temp, patience=self.cfg["patience"]))
        require(vocabulary(layers(model)[0]) == self.vocab, "Vocabulary changed during fit")
        best = tf.keras.models.load_model(temp, compile=False)
        require(inspect_model(best, self.source) == self.vocab and checksum(self.path) == self.sha,
                "Checkpoint integrity failure")
        changes = weight_changes(model, before, weight_hashes(best))
        losses = history.history["val_loss"]
        require(np.isfinite(losses).all(), "Non-finite validation loss")
        scores = metrics(self.valid.label, best.predict(valid, verbose=0).ravel())
        scores["Loss"] = float(min(losses))
        temp.replace(path)
        total = model.count_params()
        return dict(**scores, weight_changes=changes, trainable=count, total=total, frozen=total-count, seconds=seconds,
                    best_epoch=int(np.argmin(losses))+1, epochs=len(losses)), history.history

    def trial(self, strategy, rate, ratio, seed, *, stage="direct"):
        require(digest(self.cfg) == self.config_hash, "Settings changed after initialization")
        frame = self.subsets[seed, ratio]
        ids = frame.ReviewId.tolist()
        manifest = read_json(self.meta / f"subset_{seed}_{ratio}.json")
        require(manifest["ids"] == ids and manifest["fingerprint"] == digest(ids)
                and frame.equals(self.train.loc[frame.index]), "Changed training subset")
        spec = dict(strategy=strategy, rate=rate, seed=seed, ratio=ratio,
                    config_id=digest([strategy, rate])[:16], run_id=self.run_id,
                    subset=digest(ids), samples=len(ids), positive=int(frame.label.sum()),
                    negative=len(ids)-int(frame.label.sum()))
        key = digest(spec)[:24]
        path = self.models / f"{key}.keras"
        history = self.out / f"histories/{key}.csv"
        marker = self.meta / f"trial_{key}.json"
        reused = marker.exists()
        require(reused or key not in self.records, f"Missing completed record {key}")
        label = (f"{self.direction} {stage} {strategy} lr={rate:g} ratio={ratio:g} "
                 f"n={len(ids)} seed={seed}")
        if reused:
            row = read_json(marker)
            signature = row.pop("signature")
            require(digest(row) == signature and row["trial_id"] == key
                    and all(row[k] == v for k, v in spec.items())
                    and (key not in self.records or row == self.records[key])
                    and checksum(path) == row["checkpoint"] and checksum(history) == row["history"],
                    f"Corrupt trial {key}")
        else:
            if not self.remaining:
                return None
            require(len(list(self.meta.glob("trial_*.json"))) < 50, "Production cap reached")
            if path.exists() or history.exists():
                raise ValueError(f"Uncommitted artifacts for {key}. Inspect and archive before retry.")
            self.remaining -= 1
            print(f"{label} starting new fit, budget left={self.remaining}", flush=True)
            scores, values = self.fit(spec, frame, path)
            save_table(history, values)
            row = dict(**spec, **scores, trial_id=key, checkpoint=checksum(path), history=checksum(history))
            save_json(marker, dict(row, signature=digest(row)))
        self.records[key] = row
        completed = len(list(self.meta.glob("trial_*.json")))
        print(f"{label} {'reused' if reused else 'new'} completed={completed}/50 "
              f"budget={self.remaining} val_macro_f1={row['Macro F1']:.5f} "
              f"val_loss={row['Loss']:.5f} time={row['seconds']:.2f}s", flush=True)
        return row

    def stage(self, name, specs):
        rows = []
        for spec in specs:
            row = self.trial(*spec, stage=name)
            if row is None:
                save_table(self.tables/f"stage_{name}.csv", rows)
                return None
            rows.append(row)
        save_table(self.tables/f"stage_{name}.csv", rows)
        return rows

    def run(self, through="D"):
        """Replay prerequisites from committed trials, even if stage summaries disappeared."""
        require(through in ("A", "B", "C", "D"), "Unknown stage")
        cfg = self.cfg
        strategies, seeds, ratios = cfg["strategies"], cfg["seeds"], cfg["ratios"]
        a = self.stage("A", product(strategies, cfg["learning_rates"], [.1], [42]))
        if not a:
            return False
        rates = {s: min((r for r in a if r["strategy"] == s), key=rank)["rate"] for s in strategies}
        save_json(self.meta/"stage_A.json", rates)
        if through == "A":
            return True
        b = self.stage("B", ((s, rates[s], .1, seed) for s, seed in product(strategies, seeds)))
        if not b:
            return False
        summary = summarize(b, ["strategy", "rate", "config_id"])
        save_table(self.tables/"strategies.csv", summary)
        winner = min(summary.to_dict("records"), key=rank)
        s = winner["strategy"]
        save_json(self.meta/"stage_B.json", dict(strategy=s, rate=rates[s]))
        if through == "B":
            return True
        c = self.stage("C", product([s], [rates[s]], ratios, seeds))
        if not c or through == "C":
            return bool(c)
        search = self.stage("D_search", product(["scratch"], cfg["scratch_rates"], [.1], [42]))
        if not search:
            return False
        rate = min(search, key=rank)["rate"]
        save_json(self.meta/"stage_D.json", dict(rate=rate))
        d = self.stage("D", product(["scratch"], [rate], ratios, seeds))
        if not d:
            return False
        chosen = {r["trial_id"]: r for r in b+c+d}
        require(len(self.records) == 50 and len(chosen) == 42, "Unexpected experiment count")
        manifest = dict(run_id=self.run_id, winner=s, trials={k: r["checkpoint"] for k,r in chosen.items()})
        freeze(self.meta/"final.json", manifest)
        self.final = manifest
        save_table(self.tables/"training.csv", summarize(list(chosen.values()), ["strategy", "ratio"]))
        validation_plots(self.out, a, summary, list(chosen.values()))
        return True

    def evaluate(self, enabled=None):
        """Commit one prediction file per checkpoint and domain before reporting."""
        if (self.evaluate_test if enabled is None else enabled) is not True:
            raise PermissionError("Explicitly enable Stage E after validation")
        require(self.final and read_json(self.meta/"final.json") == self.final, "Run A–D first")
        identity = read_json(self.meta/"run.json")["identity"]
        require(digest(identity) == self.run_id and all(
            checksum(self.data/(k+".csv")) == h for k,h in identity["datasets"].items()),
            "Data or experiment identity changed")
        require(checksum(self.path) == self.sha, "Changed Day 7 checkpoint")
        frames = partitions(self.data, tests=True)
        src, tgt = self.source, self.target
        tests = {d:frames[d+"_test"] for d in (src,tgt)}
        refs = dict(zero=baseline(src,tgt,tests[tgt],self.selected),
                    original=baseline(src,src,tests[src],self.selected),
                    target_only=baseline(tgt,tgt,tests[tgt],selection(tgt)))
        freeze(self.meta/"references.json", refs)
        rows = []
        for key, sha in self.final["trials"].items():
            spec = self.records[key]
            path = self.models/f"{key}.keras"
            require(checksum(path) == sha, f"Changed checkpoint {key}")
            model = None
            for domain, frame in tests.items():
                stem = f"{key}_{domain}"
                dest = self.out/f"predictions/{stem}.csv"
                marker = self.meta/f"evaluation_{stem}.json"
                identity = digest([self.final, key, domain, fingerprint(frame)])
                if marker.exists():
                    require(read_json(marker) == dict(identity=identity, sha=checksum(dest)),
                            f"Invalid evaluation {stem}")
                else:
                    if model is None:
                        tf.keras.backend.clear_session()
                        model = tf.keras.models.load_model(path, compile=False)
                        require(inspect_model(model, src) == self.vocab, "Changed evaluation vocabulary")
                    data = create_tf_dataset(*separate_features(frame), batch_size=64)
                    prob = model.predict(data, verbose=0).ravel().astype(float)
                    save_table(dest, {"ReviewId": frame.ReviewId, "True Label": frame.label,
                                      "Predicted Label": (prob > .5).astype(int), "Probability": prob})
                    save_json(marker, dict(identity=identity, sha=checksum(dest)))
                pred = pd.read_csv(dest, float_precision="round_trip")
                require(np.array_equal(pred.ReviewId, frame.ReviewId)
                        and np.array_equal(pred["True Label"], frame.label)
                        and np.array_equal(pred["Predicted Label"], pred.Probability > .5),
                        "Prediction mismatch")
                y, labels = frame.label, pred["Predicted Label"]
                cm = sentiment_confusion_matrix(y, labels)
                save_json(self.meta/f"report_{stem}.json",
                          dict(confusion=cm.tolist(), report=sentiment_report(y, labels)))
                if spec["seed"] == 42 and spec["ratio"] == .1:
                    confusion_plot(self.out, spec["strategy"], domain, cm)
                rows.append(dict(trial_id=key, domain=domain, strategy=spec["strategy"],
                                 ratio=spec["ratio"], seed=spec["seed"], rate=spec["rate"],
                                 **metrics(y, pred.Probability.to_numpy())))
        model = tf.keras.models.load_model(self.path, compile=False)
        require(checksum(self.path) == self.sha and inspect_model(model, src) == self.vocab,
                "Changed source")
        save_table(self.tables/"oov.csv", self.analysis+[dict(split="test", **oov(layers(model)[0], tests[tgt]))])
        report(self.out, rows, refs, src, tgt, self.final["winner"])
        save_json(self.meta/"complete.json", evaluation_receipt(self.out, self.final))


def report(out, rows, refs, src, tgt, winner):
    tables = out/"tables"
    save_table(tables/"evaluation.csv", rows)
    summary = summarize(rows, ["domain","strategy","ratio","rate"])
    save_table(tables/"evaluation_summary.csv", summary)
    scores = {(r["domain"],r["strategy"],r["ratio"],r["seed"]):r["Macro F1"] for r in rows}
    changes = []
    for (domain,s,ratio,seed), score in scores.items():
        if domain == tgt and s != "scratch":
            changes.append(dict(strategy=s, ratio=ratio, seed=seed, **gains(
                score, scores[src,s,ratio,seed], refs["zero"], refs["original"],
                scores[tgt,"scratch",ratio,seed])))
    save_table(tables/"gains.csv", changes)
    means = summarize(changes, ["strategy","ratio"])
    save_table(tables/"gains_summary.csv", means)
    target = summary[(summary.domain == tgt) & summary.strategy.isin([winner,"scratch"])]
    curve(out, target, "Macro F1", "efficiency", refs)
    for name in ("adaptation_pp","transfer_pp","retention_percent","forgetting_pp"):
        curve(out, means[means.strategy == winner], name, name)


def save_plot(out, name, ax):
    import matplotlib.pyplot as plt
    path = out/f"figures/{name}.png"
    temp = path.with_suffix(".tmp.png")
    ax.figure.savefig(temp, bbox_inches="tight", dpi=150)
    plt.close(ax.figure)
    temp.replace(path)


def curve(out, frame, value, name, refs=None):
    import matplotlib.pyplot as plt
    _, ax = plt.subplots()
    for s, group in frame.groupby("strategy"):
        ax.errorbar(group.ratio*100, group[value], yerr=group[value+"_sd"], marker="o",
                    capsize=3, label="Fixed-vocabulary scratch" if s=="scratch" else s)
    if refs:
        ax.axhline(refs["zero"], ls="--", color="gray", label="Zero-shot")
        ax.axhline(refs["target_only"], ls=":", color="black", label="Day 7 target-only")
    ax.set(xscale="log", xlabel="Target training data (%)", ylabel=value.replace("_"," "),
           title=out.name.replace("_"," ")+" · mean ± sample SD")
    ax.legend()
    save_plot(out, name, ax)


def confusion_plot(out, strategy, domain, cm):
    from sklearn.metrics import ConfusionMatrixDisplay
    ax = ConfusionMatrixDisplay(cm, display_labels=["Negative","Positive"]).plot(cmap="Blues").ax_
    ax.set_title(f"{strategy} · {domain} · 10% · seed 42")
    save_plot(out, f"confusion_{strategy}_{domain}", ax)


def validation_plots(out, a, summary, rows):
    search = pd.DataFrame(a).pivot(index="strategy", columns="rate", values="Macro F1")
    save_plot(out, "search", search.plot.bar(ylabel="Validation Macro F1", rot=0))
    save_plot(out, "strategies", summary.plot.bar(x="strategy", y="Macro F1",
              yerr="Macro F1_sd", rot=0, ylabel="Validation Macro F1", legend=False))
    common = pd.DataFrame(rows)
    common = common[common.ratio == .1].groupby("strategy")
    for col in ("trainable", "seconds"):
        save_plot(out, col, common[col].mean().plot.bar(rot=0, ylabel=f"Mean {col} at 10%",
                                                       logy=col=="trainable"))


def evaluation_receipt(out, final):
    """Bind every domain prediction, report and summary to the frozen manifest."""
    files = ["metadata/references.json", "tables/oov.csv", "tables/evaluation.csv",
             "tables/evaluation_summary.csv", "tables/gains.csv", "tables/gains_summary.csv"]
    for key in final["trials"]:
        for domain in SPECS:
            stem = f"{key}_{domain}"
            marker = f"metadata/evaluation_{stem}.json"
            pred = f"predictions/{stem}.csv"
            require(read_json(out/marker)["sha"] == checksum(out/pred), f"Changed prediction {stem}")
            files.extend([marker, f"metadata/report_{stem}.json"])
    return dict(manifest=digest(final), artifacts={name: checksum(out/name) for name in files})


def verify_evaluation(out):
    meta = out/"metadata"
    require((meta/"complete.json").is_file(), f"Incomplete evaluation for {out.name}")
    final = read_json(meta/"final.json")
    run = read_json(meta/"run.json")
    identity = run["identity"]
    src, tgt = DIRECTIONS[out.name]
    require(identity["direction"] == out.name and identity["source"] == selection(src)
            and digest(identity) == run["run_id"] == final["run_id"]
            and len(final["trials"]) == 42 and final["winner"] in STRATEGIES,
            f"Invalid final manifest for {out.name}")
    for key, sha in final["trials"].items():
        trial = read_json(meta/f"trial_{key}.json")
        signature = trial.pop("signature")
        require(signature == digest(trial) and trial["run_id"] == run["run_id"]
                and trial["trial_id"] == key and trial["checkpoint"] == sha,
                f"Incompatible evaluation trial {key}")
    require(read_json(meta/"complete.json") == evaluation_receipt(out, final),
            f"Stale evaluation for {out.name}")
    rows = pd.read_csv(out/"tables/evaluation.csv")
    require(len(rows) == 84 and set(zip(rows.trial_id, rows.domain)) ==
            set(product(final["trials"], (src, tgt))), "Missing evaluation rows")
    return {k: identity[k] for k in ("datasets", "config", "implementation")}


def combine(storage):
    root = Path(storage)/"results/domain_adaptation"
    first, second = [verify_evaluation(root/d) for d in DIRECTIONS]
    require(first == second, "Incompatible datasets, configuration or implementation")
    out = root/"combined"
    for folder in ("tables","figures"):
        (out/folder).mkdir(parents=True, exist_ok=True)
    for name in ("evaluation_summary","gains_summary","oov"):
        frame = pd.concat([pd.read_csv(root/d/f"tables/{name}.csv").assign(direction=d)
                           for d in DIRECTIONS], ignore_index=True)
        save_table(out/f"tables/{name}.csv", frame)
    save_plot(out, "oov", frame.pivot(index="split", columns="direction",
              values="token_rate").plot.bar(rot=0, ylabel="OOV token fraction"))
    return out


def export(out):
    """Allow only pipeline-generated files. No recursive archive of storage."""
    import re
    allowed = {
        "tables": r"(stage_[ABCD](_search)?|strategies|training|evaluation(_summary)?|gains(_summary)?|oov)\.csv",
        "metadata": r"(run|complete|stage_[ABD]|final|references|subset_\d+_[.\d]+|trial_[a-f0-9]{24}|(report|evaluation)_[a-f0-9]{24}_(hotel|movie))\.json",
        "histories": r"[a-f0-9]{24}\.csv",
        "predictions": r"[a-f0-9]{24}_(hotel|movie)\.csv",
        "figures": r"(oov|search|strategies|trainable|seconds|efficiency|adaptation_pp|transfer_pp|retention_percent|forgetting_pp|confusion_(head_only|partial|full|scratch)_(hotel|movie))\.png"
    }
    dest = out.with_suffix(".zip")
    temp = dest.with_suffix(".tmp.zip")
    with ZipFile(temp, "w", ZIP_DEFLATED) as archive:
        for folder, pattern in allowed.items():
            for path in (out/folder).glob("*"):
                if path.is_file() and not path.is_symlink() and re.fullmatch(pattern, path.name):
                    archive.write(path, path.relative_to(out))
    temp.replace(dest)
    return dest
