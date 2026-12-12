"""Validation-only Day 7 search. Each run directory belongs to one source domain."""

import gc
import hashlib
import json
import shutil
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import roc_auc_score

from .data_loader import EXPECTED_SIZES, separate_features, validate_partition
from .data_splitting import validate_partition_overlap
from .evaluation import calculate_metrics
from .lstm import (build_text_vectorizer, create_lstm_callbacks, create_tf_dataset,
                   train_lstm_model)
from .models import build_lstm_model, compile_lstm_model

STAGES = "ABCDEFGH"
VOCAB, LENGTH = "max_vocabulary_size", "max_sequence_length"
AXES = {"A": (), "B": (VOCAB,), "C": (LENGTH,), "D": (VOCAB, LENGTH),
        "E": ("embedding_dim", "lstm_units"), "F": ("dropout_rate", "learning_rate"),
        "G": ("batch_size",)}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def fingerprint(frame):
    """Include row order, sample IDs, split, cleaned text and labels."""
    columns = ["ReviewId", "experiment_split", "cleaned_content", "label"]
    return hashlib.sha256(frame[columns].to_csv(index=False, lineterminator="\n").encode()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path, value):
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def save_table(path, rows):
    temp = path.with_suffix(".csv.tmp")
    pd.DataFrame(rows).to_csv(temp, index=False)
    temp.replace(path)


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def implementation_hash():
    modules = ("lstm_tuning", "lstm", "models", "evaluation", "data_loader", "data_splitting")
    return digest({name: checksum(Path(__file__).with_name(name + ".py")) for name in modules})


def prepare_run(directory, baseline, search, train, validation, mode, runtime):
    """Validate source splits and restore only compatible committed trial records."""
    domain = baseline["source_domain"]
    if domain not in ("Movie", "Hotel") or mode not in ("new", "resume"):
        raise ValueError("Choose Movie or Hotel and new or resume")
    if search["seeds"] != [42, 123, 2026] or baseline["random_seed"] != 42:
        raise ValueError("Unexpected seed protocol")
    splits = {"train": train, "validation": validation}
    for split, frame in splits.items():
        validate_partition(frame, size=EXPECTED_SIZES[f"{domain.lower()}_{split}"], split=split)
        if not frame.Type.eq(domain + " Review").all() or frame.label.nunique() != 2:
            raise ValueError("Wrong source domain or missing class")
    validate_partition_overlap(splits)
    settings = {k: v for k, v in search.items() if k != "trial_budget"}
    runtime = dict(runtime, tensorflow=tf.__version__, keras=tf.keras.__version__,
                   gpu=[tf.config.experimental.get_device_details(d).get("device_name", d.name)
                        for d in tf.config.list_physical_devices("GPU")])
    identity = dict(domain=domain, implementation=implementation_hash(),
                    tensorflow=runtime["tensorflow"], keras=runtime["keras"], baseline=baseline, search=settings,
                    fingerprints={k: fingerprint(v) for k, v in splits.items()},
                    sizes={k: len(v) for k, v in splits.items()})
    directory = Path(directory)
    out = directory / "results/lstm_tuning"
    manifest = out / "metadata/run.json"
    if mode == "new" and directory.exists() and any(directory.iterdir()):
        raise FileExistsError("Run already exists. Use resume.")
    if mode == "resume" and read_json(manifest)["identity"] != identity:
        raise ValueError("Source, data, protocol, code or TensorFlow/Keras version changed. Restore the original environment or start a separate run.")
    for folder in ("tables", "histories", "metadata", "figures", "predictions", "metadata/trials"):
        (out / folder).mkdir(parents=True, exist_ok=True)
    (directory / "checkpoints").mkdir(exist_ok=True)
    if mode == "new":
        save_json(manifest, dict(identity=identity, runtime=runtime))

    run = dict(directory=directory, out=out, baseline=baseline, search=search, runtime=runtime,
               identity=digest(identity), train=train, validation=validation,
               records={}, stages={}, vocabularies={})
    for path in (out / "metadata/trials").glob("*.json"):
        record = read_json(path)
        history = out / "histories" / (path.stem + ".csv")
        validate_record(run, record, path.stem, history)
        run["records"][path.stem] = record
    verify_retained(run)
    print(len(run["records"]), "completed. Default day7-v1 upper bound 37. Budget", search["trial_budget"])
    return run


def candidate(run, cfg):
    """Hash the actual ordered vocabulary, including padding and OOV, once per cap."""
    cap = cfg[VOCAB]
    cache = run["vocabularies"]
    if cap not in cache:
        vectorizer = build_text_vectorizer(run["train"].cleaned_content, max_vocab_size=cap,
                                            max_sequence_length=cfg[LENGTH])
        words = vectorizer.get_vocabulary()
        cache[cap] = (len(words), digest(words))
    size, vocab_hash = cache[cap]
    effective = dict(cfg, max_vocabulary_size=size, vocabulary_hash=vocab_hash)
    seed = effective.pop("random_seed")
    config_id = digest([run["identity"], effective])[:20]
    return dict(config=cfg, actual_vocabulary_size=size, vocabulary_hash=vocab_hash,
                config_id=config_id, trial_id=f"{config_id}-{seed}", identity=run["identity"])


def validate_record(run, record, key, history):
    cfg = record["config"]
    baseline, search = run["baseline"], run["search"]
    allowed = dict(search["space"], random_seed=search["seeds"])
    if (record["status"] != "completed" or record["identity"] != run["identity"]
            or set(cfg) != set(baseline)
            or any(cfg[k] not in allowed.get(k, [v]) for k, v in baseline.items())
            or record["trial_id"] != key or not history.is_file()
            or checksum(history) != record["history_hash"]):
        raise ValueError(f"Inconsistent trial record or history: {key}")
    # candidate rechecks the ordered training vocabulary once per distinct cap per run.
    expected = candidate(run, cfg)
    if any(record.get(k) != v for k, v in expected.items()):
        raise ValueError(f"Invalid trial or vocabulary identity: {key}")
    metrics = ("Accuracy", "Precision", "Recall", "F1-score", "Macro Precision",
               "Macro Recall", "Macro F1", "ROC-AUC", "seconds", "parameters", "loss")
    if any(type(record.get(k)) not in (float, int) or not np.isfinite(record[k]) for k in metrics):
        raise ValueError(f"Missing or invalid trial metrics: {key}")
    epochs = pd.read_csv(history, converters={"val_loss": float})
    losses = epochs["val_loss"]
    if (not 0 < len(epochs) == record["completed_epochs"] <= cfg["max_epochs"]
            or epochs["epoch"].tolist() != list(range(1, len(epochs) + 1))
            or not np.isfinite(losses).all() or record["best_epoch"] != losses.idxmin() + 1
            or not np.isclose(record["loss"], losses.min(), rtol=1e-4, atol=1e-6)
            or len(record["checkpoint_hash"]) != 64
            or any(c not in "0123456789abcdef" for c in record["checkpoint_hash"])):
        raise ValueError(f"Inconsistent checkpoint or best epoch: {key}")


def fit_trial(run, item, checkpoint):
    cfg = item["config"]
    seed = cfg["random_seed"]
    tf.keras.utils.set_random_seed(seed)
    x, y = separate_features(run["train"])
    vec = build_text_vectorizer(x, max_vocab_size=cfg[VOCAB], max_sequence_length=cfg[LENGTH])
    if digest(vec.get_vocabulary()) != item["vocabulary_hash"]:
        raise ValueError("Training vocabulary changed")
    model = build_lstm_model(vec, embedding_dim=cfg["embedding_dim"], lstm_units=cfg["lstm_units"],
                             dropout_rate=cfg["dropout_rate"], model_name=cfg["model_name"])
    compile_lstm_model(model, learning_rate=cfg["learning_rate"])
    batch = cfg["batch_size"]
    train = create_tf_dataset(x, y, batch_size=batch, shuffle=True, seed=seed)
    vx, vy = separate_features(run["validation"])
    valid = create_tf_dataset(vx, vy, batch_size=batch)
    callbacks = create_lstm_callbacks(checkpoint, patience=cfg["early_stopping_patience"])
    history, seconds = train_lstm_model(model, train, valid, epochs=cfg["max_epochs"],
                                        callbacks=callbacks, verbose=2)
    epochs = pd.DataFrame(history.history)
    epochs.insert(0, "epoch", np.arange(1, len(epochs) + 1))
    best = int(epochs.val_loss.idxmin())
    restored = tf.keras.models.load_model(checkpoint)
    loss = float(restored.evaluate(valid, verbose=0, return_dict=True)["loss"])
    np.testing.assert_allclose(loss, epochs.val_loss.iloc[best], rtol=1e-4, atol=1e-6)
    probabilities = restored.predict(valid, verbose=0).ravel()
    metrics = calculate_metrics(vy, probabilities > cfg["classification_threshold"])
    metrics["ROC-AUC"] = float(roc_auc_score(vy, probabilities))
    record = dict(item, **metrics, loss=loss, seconds=seconds, best_epoch=best + 1,
                  completed_epochs=len(epochs), runtime=run["runtime"], status="completed",
                  parameters=sum(int(np.prod(w.shape)) for w in restored.trainable_weights))
    return record, epochs


def checkpoint_path(run, key):
    return run["directory"] / "checkpoints" / (key + ".keras")


def execute_trial(run, item):
    """Commit the JSON last. Uncommitted checkpoints and histories are retryable."""
    key = item["trial_id"]
    if key in run["records"]:
        return run["records"][key]
    path = checkpoint_path(run, key)
    temp = path.with_suffix(".partial.keras")
    tf.keras.backend.clear_session()
    try:
        record, epochs = fit_trial(run, item, temp)
        temp.replace(path)
        record["checkpoint_hash"] = checksum(path)
        history = run["out"] / "histories" / (key + ".csv")
        save_table(history, epochs)
        record["history_hash"] = checksum(history)
        save_json(run["out"] / "metadata/trials" / (key + ".json"), record)
        run["records"][key] = record
        return record
    finally:
        tf.keras.backend.clear_session()
        gc.collect()


def ranked(records):
    distinct = {r["config_id"]: r for r in records if r["config"]["random_seed"] == 42}
    return sorted(distinct.values(), key=lambda r: (-r["Macro F1"], r["loss"],
                                                    r["parameters"], r["config_id"]))


def stage_configs(run, stage):
    stages, search = run["stages"], run["search"]
    if stage == "H":
        finalists = ranked(run["records"].values())[:search["finalists"]]
        if len(finalists) != search["finalists"]:
            raise ValueError("Too few distinct finalists")
        return [dict(r["config"], random_seed=s) for r in finalists for s in search["seeds"]]
    base = run["baseline"] if stage == "A" else stages[chr(ord(stage)-1)]["winner"]["config"]
    keys = AXES[stage]
    options = [search["space"][k] for k in keys]
    if stage == "D":
        options = [[r["config"][k] for r in ranked(stages[s]["rows"])[:3]]
                   for k, s in zip(keys, "BC")]
    return [dict(base, **dict(zip(keys, values))) for values in product(*options)]


def finalist_summary(rows):
    summaries = []
    for key in sorted({r["config_id"] for r in rows}):
        group = [r for r in rows if r["config_id"] == key]
        if sorted(r["config"]["random_seed"] for r in group) != [42, 123, 2026]:
            raise ValueError("Incomplete seed verification")
        summary = dict(config_id=key, parameters=group[0]["parameters"])
        for metric in ("Macro F1", "Accuracy", "loss", "ROC-AUC", "seconds"):
            summary[metric] = float(np.mean([r[metric] for r in group]))
        summary["std"] = float(np.std([r["Macro F1"] for r in group], ddof=1))
        summaries.append(summary)
    return sorted(summaries, key=lambda r: (-r["Macro F1"], r["loss"], r["parameters"], r["config_id"]))


def flat(record):
    return {**record["config"], **{k: v for k, v in record.items() if k not in ("config", "runtime")}}

def retained(run):
    keep = {r["trial_id"] for r in ranked(run["records"].values())[:run["search"]["finalists"]]}
    selection = run["out"] / "metadata/selection.json"
    if selection.exists():
        frozen = read_json(selection)
        key = frozen["trial_id"]
        if (key not in keep or frozen["identity"] != run["identity"]
                or frozen["model_hash"] != run["records"][key]["checkpoint_hash"]):
            raise ValueError("Frozen selection no longer matches the retained finalists")
    return keep


def verify_retained(run):
    for key in retained(run):
        path = checkpoint_path(run, key)
        if not path.is_file() or checksum(path) != run["records"][key]["checkpoint_hash"]:
            raise ValueError(f"Missing or corrupt required checkpoint {key}. Restore the original file.")


def prune(run):
    keep = retained(run)
    for key in run["records"].keys() - keep:
        checkpoint_path(run, key).unlink(missing_ok=True)


def run_stage(run, stage, *, restore_only=False):
    """Reconstruct earlier decisions from committed trials without implicitly training."""
    if stage not in tuple(STAGES):
        raise ValueError(stage)
    for previous in STAGES[:STAGES.index(stage)]:
        if previous not in run["stages"] and not run_stage(run, previous, restore_only=True):
            print("Incomplete. Finish stage", previous, "first.")
            return False
    items = [candidate(run, cfg) for cfg in stage_configs(run, stage)]
    records, out = run["records"], run["out"]
    pending = {i["trial_id"]: i for i in items if i["trial_id"] not in records}
    if pending and (out / "metadata/selection.json").exists():
        raise ValueError("Missing trial evidence in a frozen run. Restore the original records.")
    print(stage, len(items), "candidates,", len(pending), "new trials pending,", len(records), "completed overall")
    if restore_only and pending:
        return False
    for item in pending.values():
        if len(records) >= run["search"]["trial_budget"]:
            break
        try:
            execute_trial(run, item)
        except (tf.errors.ResourceExhaustedError, MemoryError) as error:
            print("Resource limit. Resume on a larger runtime.", error)
            break
        prune(run)
        save_table(out / "tables/trials.csv", [flat(r) for r in records.values()])
        print(len(records), "completed overall,", sum(k not in records for k in pending), "pending in", stage)
    rows = [dict(records[i["trial_id"]], requested_cap=i["config"][VOCAB])
            for i in items if i["trial_id"] in records]
    if rows:
        save_table(out / f"tables/stage_{stage}.csv", [flat(r) for r in rows])
    decision = dict(stage=stage, pending=[k for k in pending if k not in records],
                    candidates=[i["trial_id"] for i in items])
    path = out / f"metadata/stage_{stage}.json"
    if decision["pending"]:
        save_json(path, dict(decision, status="incomplete"))
        print("Incomplete stage", stage, "remaining", len(decision["pending"]))
        return False
    if stage == "H":
        verify_retained(run)
        summary = finalist_summary(rows)
        save_table(out / "tables/finalists.csv", summary)
        winner = next(r for r in ranked(rows) if r["config_id"] == summary[0]["config_id"])
    else:
        winner = ranked(rows)[0]
    run["stages"][stage] = dict(rows=rows, winner=winner)
    save_json(path, dict(decision, status="completed", selected=winner["trial_id"]))
    save_table(out / "tables/trials.csv", [flat(r) for r in records.values()])
    print("Stage", stage, "selected", winner["trial_id"], "total trials", len(records))
    return True


def finalize(run, storage):
    """Freeze the validation winner. Never substitute another seed for a missing model."""
    if "H" not in run["stages"]:
        raise RuntimeError("Complete all stages including seed verification first")
    verify_retained(run)
    winner = run["stages"]["H"]["winner"]
    key = winner["trial_id"]
    if (winner["config"]["random_seed"] != 42 or candidate(run, winner["config"])["trial_id"] != key
            or key not in retained(run) or winner["checkpoint_hash"] != run["records"][key]["checkpoint_hash"]):
        raise ValueError("Expected the verified seed-42 finalist")
    domain = winner["config"]["source_domain"].lower()
    config = dict(winner["config"], actual_vocabulary_size=winner["actual_vocabulary_size"],
                  config_id=winner["config_id"])
    dest = Path(storage) / "models" / f"{domain}_lstm_optimized.keras"
    selection = run["out"] / "metadata/selection.json"
    frozen = dict(trial_id=key, config=config, identity=run["identity"],
                  model_hash=winner["checkpoint_hash"])
    if selection.exists() and read_json(selection) != frozen:
        raise ValueError("Frozen selection or model checksum changed")
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        temp = dest.with_suffix(".keras.tmp")
        shutil.copyfile(checkpoint_path(run, key), temp)
        if checksum(temp) != frozen["model_hash"]:
            raise ValueError("Checkpoint changed during export")
        temp.replace(dest)
    if checksum(dest) != frozen["model_hash"]:
        raise ValueError("Export differs from the selected seed-42 checkpoint")
    configs = run["directory"] / "configs"
    configs.mkdir(exist_ok=True)
    save_json(configs / f"{domain}_lstm_optimized_config.json", config)
    if not selection.exists():
        save_json(selection, frozen)
    return dest


def evaluation_status(out, selection):
    """Validate completed targets before opening any test partition."""
    path = out / "metadata/evaluation.json"
    targets = ("Movie", "Hotel")
    if not path.exists():
        if (out / "metadata/test.json").exists():
            raise ValueError("Completed test audit without evaluation status")
        save_json(path, dict(selection=selection, targets={t: {"state": "pending"} for t in targets}))
    status = read_json(path)
    if status["selection"] != selection or set(status["targets"]) != set(targets):
        raise ValueError("Test evaluation identity mismatch")
    for entry in status["targets"].values():
        if entry["state"] == "completed":
            if not entry["artifacts"] or any(checksum(out / name) != value
                                              for name, value in entry["artifacts"].items()):
                raise ValueError("Completed test artifacts changed")
        elif entry["state"] not in ("pending", "in_progress"):
            raise ValueError("Invalid evaluation status")
    return status
