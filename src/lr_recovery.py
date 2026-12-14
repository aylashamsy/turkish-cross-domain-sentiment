"""Opt-in recovery of Day 4 hard labels and class-1 probabilities. No training."""
import hashlib
import io
import json
import platform
import tempfile
import warnings
from copy import copy
from itertools import product
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix

from . import comprehensive_analysis as ca
from .baseline import create_logistic_model, create_vectorizer
from .comprehensive_analysis import DOMAINS, LR, key, require
from .data_loader import load_config
from .evaluation import calculate_metrics

# Current local recovery candidates only. No hashes were recorded on Day 4.
CANDIDATES = {
    "movie_model": "1e9cc33cfaf491bb2fef7b91e2a3a198a40808bd3140f7ad9d8ce75c58a074be",
    "movie_vectorizer": "bf109802789c8de99471fe5cb8b9084ddb27e426a15b762a55050050d7ad15b5",
    "hotel_model": "f1cf3cf0f0dda738ba1a6b8f26f596dffb145b141c0991b776dd46333222d999",
    "hotel_vectorizer": "8485c6d4ec1eb4b760cb25868f4c0987f3adf5fe8729705898938d572db9e0c8",
}
SERIALIZED_VERSION = "1.9.1"
LIMITATION = ("Historical model hashes were unavailable. Current hashes identify recovery "
              "candidates only. Matching aggregate metrics cannot prove historical identity.")
SCENARIOS = tuple(product(DOMAINS, repeat=2))
PROBABILITY = "predict_proba[:, 1] for classes [0, 1]"


def versions():
    return dict(python=platform.python_version(), sklearn=sklearn.__version__, joblib=joblib.__version__,
                numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__)


def inventory(storage):
    """Hash only. Reading candidate bytes does not execute pickle instructions."""
    rows = []
    for name, expected in CANDIDATES.items():
        path = Path(storage)/"models/baseline"/(name+".joblib")
        sha = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
        rows.append(dict(artifact=path.name, exists=sha is not None, sha256=sha,
                         matches_candidate=sha==expected))
    return pd.DataFrame(rows)


def _config(source):
    return load_config(ca.CONFIG_DIR/f"baseline_{source}_final.json")


def _load(storage, trusted):
    """Check the entire allowlist before deserializing the exact bytes checked."""
    if trusted is not True:
        raise PermissionError("Confirm trusted joblib provenance before deserialization.")
    require(sklearn.__version__==SERIALIZED_VERSION, "Use scikit-learn "+SERIALIZED_VERSION)
    require(load_config(ca.CONFIG_DIR/"preprocessing_config.json")["label_mapping"]==
            {"Negative":0, "Positive":1}, "Unexpected sentiment encoding")
    raw = {}
    for name, expected in CANDIDATES.items():
        path = Path(storage)/"models/baseline"/(name+".joblib")
        require(path.is_file(), f"Missing candidate {name}")
        raw[name] = path.read_bytes()
        require(hashlib.sha256(raw[name]).hexdigest()==expected, f"Changed candidate {name}")
    pairs, checks = {}, []
    for s in DOMAINS:
        cfg = _config(s)
        with warnings.catch_warnings():
            warnings.simplefilter("error", InconsistentVersionWarning)
            model, vector = [joblib.load(io.BytesIO(raw[f"{s}_{kind}"])) for kind in ("model","vectorizer")]
        require(type(model) is LogisticRegression and type(vector) is TfidfVectorizer,
                f"Unexpected estimator types for {s}")
        require(model.get_params()==create_logistic_model(cfg).get_params() and
                vector.get_params()==create_vectorizer(cfg).get_params(), f"Day 4 configuration mismatch: {s}")
        n = cfg["tfidf"]["max_features"]
        require(len(vector.vocabulary_)==n and set(vector.vocabulary_.values())==set(range(n))
                and vector.idf_.shape==(n,) and np.isfinite(vector.idf_).all()
                and model.n_features_in_==n and model.coef_.shape==(1,n)
                and model.intercept_.shape==(1,) and np.isfinite(model.coef_).all()
                and np.isfinite(model.intercept_).all(), f"Incompatible feature dimensions: {s}")
        require(np.array_equal(model.classes_,[0,1]), f"Expected binary class order [0, 1]: {s}")
        pairs[s] = model,vector
        checks.append(dict(source=s, model=type(model).__name__, vectorizer=type(vector).__name__,
                           features=n, classes=[0,1], config_hash=ca.digest(cfg),
                           vocabulary_hash=ca.digest({k:int(v) for k,v in vector.vocabulary_.items()}),
                           decision="predict: score > 0, tie negative", probability=PROBABILITY))
    return pairs,checks


def preflight(catalog, storage, *, trusted=False):
    """Inspect model state and verify both test partitions without prediction calls."""
    _,checks = _load(storage,trusted)
    _,status = ca.preflight(catalog,storage)
    return pd.DataFrame(checks),status


def _verification(catalog,s,t,frame):
    """Compare the saved Day 4 confusion counts and all seven classification scores."""
    name = key(LR,s,t)
    ca.align(catalog.labels[t],frame)
    matrix = confusion_matrix(frame.y,frame.pred,labels=[0,1])
    require(np.array_equal(matrix,catalog.cm[name]),f"Day 4 confusion mismatch: {s} → {t}")
    scores = {k:float(v) for k,v in calculate_metrics(frame.y,frame.pred).items()}
    reference = {k:float(catalog.rows[name][k]) for k in scores}
    require(all(np.isclose(v,reference[k],rtol=0,atol=1e-10) for k,v in scores.items()),
            f"Day 4 classification metric mismatch: {s} → {t}")
    return dict(confusion=matrix.tolist(),exact_confusion=True,metrics=scores,
                historical_metrics=reference,absolute_tolerance=1e-10,passed=True)


def _write_scenario(catalog, directory, source, target, pair, test, check):
    model,vector = pair
    matrix = vector.transform(test.cleaned_content)
    labels = model.predict(matrix)
    proba = model.predict_proba(matrix)
    require(proba.shape==(len(test),2) and np.isfinite(proba).all() and
            ((proba>=0)&(proba<=1)).all() and np.allclose(proba.sum(axis=1),1,rtol=0,atol=1e-12)
            and np.array_equal(labels,proba[:,1]>.5),"Hard label or class probability mismatch")
    path = directory/f"baseline_{source}_to_{target}.csv"
    pd.DataFrame({"ReviewId":test.ReviewId,"True Label":test.label,"Predicted Label":labels,
                  "Probability":proba[:,1]}).to_csv(path,index=False,lineterminator="\n")
    frame = ca.predictions(path,len(test),recovered=True)
    verified = _verification(catalog,source,target,frame)
    cfg = _config(source)
    info = dict(source=source,target=target,partition="Test",origin="recovered",
                test_fingerprint=catalog.test_hashes[target],config_hash=ca.digest(cfg),configuration=cfg,
                model_sha256=CANDIDATES[source+"_model"],vectorizer_sha256=CANDIDATES[source+"_vectorizer"],
                prediction_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),versions=versions(),
                verification=verified,model_preflight=check,probability=PROBABILITY,
                provenance="User-trusted local Day 4 candidates or byte-identical copies.",
                historical_hashes_available=False,limitation=LIMITATION)
    path.with_suffix(".json").write_text(json.dumps(info,indent=2,allow_nan=False),encoding="utf8")


def _verified_catalog(base, directory):
    """Attach all four validated pairs to a copy, leaving the 22-pair fallback intact."""
    candidate = copy(base)
    candidate.rows, candidate.frames, candidate.cm = base.rows.copy(),base.frames.copy(),base.cm.copy()
    names = {key(LR,s,t) for s,t in SCENARIOS}
    require(names.isdisjoint(base.frames),"Refusing to replace existing LR predictions")
    candidate.skips = [r for r in base.skips if r["analysis"] not in names]
    for s,t in SCENARIOS:
        path = ca.lr_prediction(base.results,s,t,recovery_dir=directory)
        cfg = _config(s)
        require(path is not None and ca.lr_provenance(path,s,t,base.test_hashes[t],cfg)=="recovered",
                f"Missing verified recovery for {s} → {t}")
        info = load_config(path.with_suffix(".json"))
        frame = ca.predictions(path,ca.EXPECTED_SIZES[t+"_test"],recovered=True)
        require(info["configuration"]==cfg and info["probability"]==PROBABILITY and frame.p.notna().all()
                and info["model_sha256"]==CANDIDATES[s+"_model"]
                and info["vectorizer_sha256"]==CANDIDATES[s+"_vectorizer"]
                and info["model_preflight"]["classes"]==[0,1]
                and info["versions"]["sklearn"]==SERIALIZED_VERSION
                and info["historical_hashes_available"] is False
                and info["verification"]==_verification(base,s,t,frame),"Inconsistent LR provenance")
        old = candidate.rows.pop(key(LR,s,t))
        scores = {k:old[k] for k in ca.METRICS[:7]}
        candidate.add(LR,s,t,scores,path,matrix=base.cm[key(LR,s,t)],samples=old["samples"],
                      config=ca.digest(cfg),seed=old["seed"],checkpoint=info["model_sha256"],
                      prediction_origin="recovered",probability_verified=True)
    pairs = ca.manifest(candidate)
    require(len(pairs)==26 and pairs.status.eq("eligible").all(),"Expected 26 eligible comparisons")
    return candidate


def recover(catalog, storage, *, enabled=False, trusted=False, reuse=False):
    """Opt in to inference or read verified exports. Never overwrite earlier recovery files."""
    if enabled is not True and reuse is not True:
        return catalog
    require(not (enabled and reuse),"Select recovery or reuse, not both")
    storage = Path(storage)
    dest = storage/"results/predictions/day9_lr"
    if reuse is True:
        return _verified_catalog(catalog,dest)
    if enabled is not True or trusted is not True:
        raise PermissionError("Recovery requires explicit enablement and trusted artifacts")
    require(not dest.exists(),"Existing recovery directory. Use reuse=True for verified files.")
    require(all(key(LR,s,t) not in catalog.frames for s,t in SCENARIOS),"LR predictions already present")
    tests = {t:ca.test_data(catalog,storage,t) for t in DOMAINS}
    pairs,checks = _load(storage,trusted)
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent,prefix="lr-stage-") as tmp:
        batch = Path(tmp)/"day9_lr"
        batch.mkdir()
        for check in checks:
            s = check["source"]
            for t in DOMAINS:
                _write_scenario(catalog,batch,s,t,pairs[s],tests[t],check)
        _verified_catalog(catalog,batch)
        batch.rename(dest)
    return _verified_catalog(catalog,dest)
