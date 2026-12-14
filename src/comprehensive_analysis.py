"""Day 9. Read-only analysis of frozen predictions. No fitting or model inference."""
import hashlib
import json
import platform
from itertools import product
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.stats import binomtest, spearmanr
from sklearn.metrics import (confusion_matrix, f1_score, log_loss,
                             precision_recall_fscore_support, roc_auc_score)

from .config import PROJECT_ROOT, CONFIG_DIR
from .data_loader import EXPECTED_SIZES, load_config, load_partition, validate_partition
from .evaluation import calculate_metrics

CFG = load_config(CONFIG_DIR/"comprehensive_analysis_config.json")
DESIGN = load_config(CONFIG_DIR/"domain_adaptation_config.json")
RATIOS, SEEDS = DESIGN["ratios"], DESIGN["seeds"]
DIRECTIONS = {"movie_to_hotel": ("movie", "hotel"), "hotel_to_movie": ("hotel", "movie")}
DOMAINS = ("movie", "hotel")
LR, INITIAL, OPT, FT, SCRATCH = ("Optimized LR", "Initial LSTM", "Optimized LSTM",
                                 "Fine-tuned LSTM", "Matched scratch LSTM")
METRICS = ["Accuracy", "Precision", "Recall", "F1-score", "Macro Precision",
           "Macro Recall", "Macro F1", "Weighted F1", "ROC-AUC", "Loss"]
OOV_LABELS = ["0%", "(0,10]%", "(10,25]%", "(25,50]%", "(50,75]%", "(75,100]%"]
LENGTH_LABELS = ["Empty", "1–20", "21–50", "51–100", "101–200", ">200"]
TRANSITIONS = ["Still correct", "Fixed errors", "New errors", "Still wrong"]
PRIMARY = CFG["primary_seed"]
REF = CFG["reference_ratio"]


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def verify(path, expected):
    """Day 7/8 text artifacts may have passed through Git autocrlf."""
    require(path.is_file(), f"Missing required historical artifact: {path.name}")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        require(path.suffix in (".csv", ".json", ".txt") and
                hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest() == expected,
                f"Checksum mismatch: {path.name}")


def lr_prediction(results, source, target, *, recovery_dir=None):
    """Optional, explicitly identified Day 4 exports. Never deserialize sklearn models."""
    scenario = f"{source}_to_{target}"
    if recovery_dir is not None:
        path = Path(recovery_dir)/f"baseline_{scenario}.csv"
        return path if path.is_file() else None
    paths = [results/"baseline/predictions"/f"{scenario}{suffix}.csv"
             for suffix in ("", "_predictions")]
    paths += [results/"predictions"/f"baseline_{scenario}{suffix}.csv"
              for suffix in ("", "_predictions")]
    found = [p for p in paths if p.is_file()]
    require(len(found)<=1, f"Ambiguous LR predictions for {scenario}")
    return found[0] if found else None


def lr_provenance(path, s, t, fingerprint, config):
    if path is None:
        return "unavailable"
    info = load_config(path.with_suffix(".json"))
    require(info["source"]==s and info["target"]==t and info["partition"]=="Test"
            and info["test_fingerprint"]==fingerprint and info["config_hash"]==digest(config)
            and info["origin"] in ("original","recovered"), "LR prediction identity mismatch")
    verify(path,info["prediction_sha256"])
    if info["origin"]=="recovered":
        for kind in ("model","vectorizer"):
            artifact = next(p for p in path.parents if p.name=="results").parent/f"models/baseline/{s}_{kind}.joblib"
            verify(artifact,info[kind+"_sha256"])
    return info["origin"]


def inventory(root=PROJECT_ROOT, storage=None):
    root = Path(root)
    results = root/"results"
    storage = Path(storage or root)
    rows = []

    def count(name, paths, expected, purpose):
        n = sum(p.is_file() for p in paths)
        rows.append(dict(input=name, found=n, expected=expected, enables=purpose,
                         status="present, validation required" if n == expected else
                         "unavailable" if not n else "check inventory"))

    count("LR scores", [results/"baseline/tables/final_baseline_test_results.csv"], 1, "aggregate")
    count("LR confusion", (results/"baseline/tables").glob("*_confusion_matrix.csv"), 4, "per-class")
    count("LR predictions", [p for s,t in product(DOMAINS,repeat=2)
          if (p := lr_prediction(results,s,t))], 4, "LR pairs require ID-level labels and provenance")
    count("Optional LR recovery", (storage/"results/predictions/day9_lr").glob("baseline_*.csv"),
          4, "Explicit reuse only. Requires verified sidecars and source artifacts.")
    for kind in ("model","vectorizer"):
        count("Day 4 "+kind,[storage/f"models/baseline/{s}_{kind}.joblib" for s in DOMAINS],
              2,"Recovery candidates only. No historical SHA.")
    count("Initial LSTM", (results/"lstm/predictions").glob("*_predictions.csv"), 4, "pairs")
    count("Optimized LSTM", (results/"lstm_tuning").glob("*/predictions/*.csv"), 4, "pairs")
    count("Day 7 trials", (results/"lstm_tuning").glob("*/metadata/trials/*.json"), 74, "selection")
    for direction, (s,t) in DIRECTIONS.items():
        base = results/"domain_adaptation"/direction
        count(direction, base.rglob("*"), 406, "Day 8 archive reference count")
        count(direction+" predictions", (base/"predictions").glob("*.csv"), 84, "paired evaluations")
        count(direction+" trials", (base/"metadata").glob("trial_*.json"), 50, "cost and subsets")
        count(t+" test", [storage/f"data/processed/{t}_test.csv"], 1, "length and private review")
        count(s+" source model", [storage/f"models/{s}_lstm_optimized.keras"], 1, "review OOV")
    count("combined", (results/"domain_adaptation/combined").rglob("*"), 4, "Day 8 summaries")
    return pd.DataFrame(rows)


def predictions(path, n=None, *, recovered=False):
    if not path.is_file():
        return None
    # Preserve round trips at the 0.5 boundary without changing historical parsing.
    options = {"converters":{"Probability":float}} if recovered else {}
    frame = pd.read_csv(path,**options).rename(columns={"ReviewId":"id", "True Label":"y",
                                             "Predicted Label":"pred", "Probability":"p"})
    require({"id","y","pred"} <= set(frame) and (n is None or len(frame)==n)
            and frame.id.notna().all() and frame.id.is_unique and frame.id.astype(str).str.strip().ne("").all()
            and frame[["y","pred"]].isin([0,1]).all().all(), f"Invalid IDs or labels: {path.name}")
    if "p" in frame:
        require(frame.p.between(0,1).all() and np.array_equal(frame.pred, frame.p > .5),
                f"Probability/threshold mismatch: {path.name}")
    else:
        frame["p"] = np.nan
    return frame.set_index("id")[["y","pred","p"]].sort_index()


def align(a,b):
    require(a.index.is_unique and b.index.is_unique and len(a)==len(b)
            and a.index.isin(b.index).all(), "Unmatched or duplicate sample IDs")
    b = b.reindex(a.index)
    require(np.array_equal(a.y,b.y), "Inconsistent true labels")
    return b


def gap(inside, cross):
    delta = inside-cross
    return dict(gap=delta, gap_pp=100*delta,
                relative_percent=100*delta/inside if inside else np.nan)


def key(variant, s, t, strategy="", ratio=None, seed=None, domain=None):
    if ratio is None:
        return f"{variant}/{s}_to_{t}"
    return f"{variant}/{s}_to_{t}/{strategy}/{ratio:g}/{seed}/{domain or t}"


def paired_key(s,t,strategy="full",ratio=REF,seed=PRIMARY,domain=None):
    return key(SCRATCH if strategy=="scratch" else FT,s,t,strategy,ratio,seed,domain)


def plan():
    for s,t in DIRECTIONS.values():
        for d in (s,t):
            for code, variant in [("A",LR),("B",INITIAL)]:
                yield code,key(variant,s,d),key(OPT,s,d)
        yield "C",key(OPT,s,t),paired_key(s,t)
        for ratio in RATIOS:
            yield "D",paired_key(s,t,"full",ratio),paired_key(s,t,"scratch",ratio)
        for strategy in ("head_only","partial"):
            yield "E",paired_key(s,t),paired_key(s,t,strategy)


def confusion_scores(cm):
    tn,fp,fn,tp = cm.ravel()
    n = cm.sum()
    def div(a,b):
        return a/b if b else 0.
    p,r = div(tp,tp+fp), div(tp,tp+fn)
    f,g = div(2*tp,2*tp+fp+fn), div(2*tn,2*tn+fp+fn)
    return dict(zip(METRICS[:8], [(tp+tn)/n,p,r,f,(p+div(tn,tn+fn))/2,
                                 (r+div(tn,tn+fp))/2,(f+g)/2,((tp+fn)*f+(tn+fp)*g)/n]))


def per_class(cm):
    tn,fp,fn,tp = cm.ravel()
    rows = []
    for label, (hits, misses, false) in enumerate([(tn,fp,fn),(tp,fn,fp)]):
        rows.append(dict(label=label, support=hits+misses, precision=hits/max(1,hits+false),
                         recall=hits/max(1,hits+misses), f1=2*hits/max(1,2*hits+misses+false),
                         TN=tn, FP=fp, FN=fn, TP=tp, correct=tn+tp, errors=fn+fp))
    return rows


def one(table, **filters):
    for col,value in filters.items():
        table = table[table[col]==value]
    require(len(table)==1, f"Missing or duplicate row {filters}")
    return table.iloc[0]


def checked_table(actual, expected, keys):
    a,b = [v.set_index(keys).sort_index() for v in (actual,expected)]
    require(a.index.is_unique and a.index.equals(b.index), f"Wrong summary keys {keys}")
    for col in b:
        require(col in a and np.allclose(a[col], b[col], rtol=1e-7, atol=1e-10, equal_nan=True),
                f"Inconsistent {col} summary")


class Catalog:
    """One metadata row per evaluation and one ID-indexed frame per prediction file."""
    def __init__(self, root=PROJECT_ROOT):
        self.root = Path(root)
        self.results = self.root/"results"
        self.rows, self.frames, self.cm, self.labels = {}, {}, {}, {}
        self.skips, self.trials, self.identities, self.test_hashes = [], {}, {}, {}

    def skip(self, phase, reason):
        self.skips.append(dict(analysis=phase, status="unavailable", reason=reason))

    def add(self, variant, s, t, scores, path, *, domain=None, strategy="", ratio=None,
            seed=None, matrix=None, **meta):
        d = domain or t
        name = key(variant,s,t,strategy,ratio,seed,domain)
        require(name not in self.rows, f"Duplicate evaluation {name}")
        n = EXPECTED_SIZES[d+"_test"]
        frame = predictions(path,n,recovered=meta.get("prediction_origin")=="recovered") if path else None
        if variant!=LR:
            require(frame is not None, f"Missing required historical predictions: {name}")
            require(frame.p.notna().all(), f"Missing required probabilities: {name}")
        if frame is not None:
            if d in self.labels:
                frame = align(self.labels[d],frame)
            else:
                self.labels[d] = frame[["y"]]
            self.frames[name] = frame
            observed = confusion_matrix(frame.y,frame.pred,labels=[0,1])
            require(matrix is None or np.array_equal(matrix,observed), f"Confusion mismatch {name}")
            matrix = observed
        else:
            self.skip(name, "Missing ID-level predictions. Aggregate results only.")
        computed = {}
        if matrix is not None:
            require(matrix.shape==(2,2) and (matrix>=0).all() and matrix.sum()==n, name)
            self.cm[name] = matrix
            computed = confusion_scores(matrix)
        has_p = frame is not None and frame.p.notna().all()
        if has_p:
            computed["ROC-AUC"] = roc_auc_score(frame.y,frame.p)
            computed["Loss"] = log_loss(frame.y,frame.p.to_numpy(float))
        origin = {}
        row = dict(model=name, family="LR" if variant==LR else "LSTM", variant=variant,
                   source=s,target=t,domain=d,partition="Test",strategy=strategy,ratio=ratio,seed=seed,
                   evaluation_samples=n,probabilities=has_p, **meta)
        row["experiment"] = ("in-domain" if s==t else "zero-shot") if ratio is None else (
            "target supervised" if d==t else "source diagnostic")
        row["access"] = ("source train + validation" if ratio is None else
                         ("source vocabulary only + target subset + validation" if variant==SCRATCH
                          else "source pretrained + target subset + validation"))
        for metric in METRICS:
            value = scores.get(metric,np.nan)
            if pd.notna(value):
                if metric in computed and metric!="Loss":
                    require(np.isclose(value,computed[metric],atol=2e-6), f"{name} {metric} mismatch")
                origin[metric] = "stored"
            elif metric in computed:
                value = computed[metric]
                origin[metric] = "predictions" if frame is not None else "confusion matrix"
            else:
                origin[metric] = "unavailable"
            row[metric] = value
        row["loss_definition"] = ("unavailable" if pd.isna(row["Loss"]) else
            "sklearn log_loss" if ratio is not None or origin["Loss"]=="predictions" else "Keras BCE")
        row["provenance"] = json.dumps(origin)
        self.rows[name] = row

    def historical(self):
        from .domain_adaptation import selection
        lr = self.results/"baseline/tables"
        initial = self.results/"lstm"
        for s in DOMAINS:
            base = self.results/"lstm_tuning"/s
            meta = base/"metadata"
            selected = selection(s)
            trial = load_config(meta/f"trials/{selected['trial_id']}.json")
            require(trial["checkpoint_hash"]==selected["model_hash"] and
                    trial["identity"]==selected["identity"] and trial["status"]=="completed"
                    and trial["trial_id"]==selected["trial_id"], "Day 7 selected trial mismatch")
            verify(base/f"histories/{selected['trial_id']}.csv",trial["history_hash"])
            self.trials[s] = trial
            audit,status = [load_config(meta/f"{f}.json") for f in ("test","evaluation")]
            require(audit["selection"]==status["selection"]==selected, "Wrong Day 7 selection")
            verify(base/"tables/test.csv",audit["table_hash"])
            verify(base/"figures/test_confusion.png",audit["figure_hash"])
            info = load_config(initial/f"{s}_experiment_metadata.json")
            cfg = load_config(CONFIG_DIR/f"{s}_lstm_config.json")
            require(cfg["source_domain"].lower()==s and cfg["classification_threshold"]==.5
                    and info["model_name"]==cfg["model_name"], "Initial checkpoint identity")
            lr_cfg = load_config(CONFIG_DIR/f"baseline_{s}_final.json")
            for t in DOMAINS:
                prefix = f"{s}_to_{t}"
                entry = status["targets"][t.title()]
                fp = audit["fingerprints"][t.title()]
                require(entry["state"]=="completed" and entry["fingerprint"]==fp==
                        self.test_hashes.setdefault(t,fp) and audit["sizes"][t.title()]==
                        EXPECTED_SIZES[t+"_test"], "Day 7 partition mismatch")
                files = entry["artifacts"]
                require(set(files)=={f"predictions/{prefix}.csv"} |
                        {f"tables/{prefix}_{f}" for f in ("counts.csv","percent.csv","report.txt","scores.csv")},
                        "Incomplete Day 7 audit")
                for relative,h in files.items():
                    verify(base/relative,h)
                for variant, table, expected in [
                    (LR,lr/"final_baseline_test_results.csv","Logistic Regression"),
                    (INITIAL,initial/"tables/all_lstm_test_results.csv","LSTM"),
                    (OPT,base/f"tables/{prefix}_scores.csv","Optimized LSTM")]:
                    scores = one(pd.read_csv(table), **{"Source Domain":s.title(),"Target Domain":t.title()})
                    require(scores.Model==expected and scores.Partition=="Test" and
                            scores["Evaluation Samples"]==EXPECTED_SIZES[t+"_test"] and
                            scores["Experiment Type"]==("In-domain" if s==t else "Cross-domain"),prefix)
                    matrix = None
                    if variant!=OPT:
                        folder = lr if variant==LR else initial/"tables"
                        matrix = pd.read_csv(folder/f"{prefix}_confusion_matrix.csv",index_col=0).to_numpy()
                    if variant==LR:
                        path = lr_prediction(self.results,s,t)
                        origin = lr_provenance(path,s,t,fp,lr_cfg)
                        details = dict(prediction_origin=origin,seed=lr_cfg["logistic_regression"].get("random_state"),
                                       checkpoint=None, config=digest(lr_cfg))
                    elif variant==INITIAL:
                        path = initial/f"predictions/{prefix}_predictions.csv"
                        details = dict(prediction_origin="metadata and metric compatibility only",
                            seed=cfg.get("random_seed"), checkpoint=None,
                            config=digest(cfg), commit=info["source_commit"], seconds=info["training_time_seconds"],
                            trainable=info["trainable_parameters"], total=info["trainable_parameters"],
                            best_epoch=info["best_epoch"], epochs=info["completed_epochs"])
                    else:
                        path = base/f"predictions/{prefix}.csv"
                        details = dict(seed=selected["config"]["random_seed"], checkpoint=selected["model_hash"],
                            config=selected["config"]["config_id"], seconds=trial["seconds"],
                            total=trial["parameters"],trainable=trial["parameters"],
                            best_epoch=trial["best_epoch"],epochs=trial["completed_epochs"])
                    self.add(variant,s,t,scores,path,matrix=matrix,samples=EXPECTED_SIZES[s+"_train"],**details)

    def adaptation(self, direction):
        from .domain_adaptation import selection
        s,t = DIRECTIONS[direction]
        base = self.results/"domain_adaptation"/direction
        meta = base/"metadata"
        run,final,receipt = [load_config(meta/f"{x}.json") for x in ("run","final","complete")]
        ident = run["identity"]
        protocol = {k:v for k,v in DESIGN.items() if k not in ("direction","budget","evaluate_test")}
        require(ident["direction"]==direction and ident["source"]==selection(s)
                and digest(ident)==run["run_id"]==final["run_id"] and ident["config"]==protocol
                and final["winner"]=="full" and len(final["trials"])==42
                and receipt["manifest"]==digest(final), f"Invalid Day 8 identity {direction}")
        rates = load_config(meta/"stage_A.json")
        rates["scratch"] = load_config(meta/"stage_D.json")["rate"]
        require(rates["scratch"]==(.0005 if s=="movie" else .001) and rates["full"]==.0005
                and load_config(meta/"stage_B.json")==dict(strategy="full", rate=.0005), "Changed choices")
        files = {"metadata/references.json"} | {f"tables/{f}.csv" for f in
                  ("evaluation","evaluation_summary","gains","gains_summary","oov")}
        files.update(f"metadata/{kind}_{k}_{d}.json" for k,d,kind in
                     product(final["trials"], DOMAINS, ("evaluation","report")))
        require(set(receipt["artifacts"])==files,"Incomplete Day 8 receipt")
        for name,h in receipt["artifacts"].items():
            verify(base/name,h)
        self.identities[direction] = ident
        rows = pd.read_csv(base/"tables/evaluation.csv")
        require(len(rows)==84 and set(zip(rows.trial_id,rows.domain))==
                set(product(final["trials"],DOMAINS)), "Incomplete evaluation matrix")
        # Include the eight eliminated search candidates in the archive audit.
        expected = set(product(DESIGN["strategies"],DESIGN["learning_rates"],[REF],[PRIMARY]))
        expected.update(product(["scratch"],DESIGN["scratch_rates"],[REF],[PRIMARY]))
        for st,rate in rates.items():
            expected.update(product([st],[rate],RATIOS if st in ("full","scratch") else [REF],SEEDS))
        records = {}
        for path in meta.glob("trial_*.json"):
            record = load_config(path)
            signature = record.pop("signature")
            k = record["trial_id"]
            spec = tuple(record[x] for x in ("strategy","rate","ratio","seed"))
            require(path.name==f"trial_{k}.json" and record["run_id"]==run["run_id"]
                    and digest(record)==signature and spec in expected, f"Invalid Day 8 trial {path.name}")
            expected.remove(spec)
            verify(base/f"histories/{k}.csv",record["history"])
            records[k] = record
        require(not expected and len(records)==50 and set(final["trials"])<=records.keys(),
                f"Incomplete Day 8 trial archive {direction}")
        grid = set(product(("full","scratch"),RATIOS,SEEDS)) | set(product(("head_only","partial"),[REF],SEEDS))
        for k,h in final["trials"].items():
            trial = records[k]
            strategy,ratio,seed = (trial[x] for x in ("strategy","ratio","seed"))
            require(trial["run_id"]==run["run_id"] and
                    trial["trial_id"]==k and trial["checkpoint"]==h and
                    (strategy,ratio,seed) in grid and trial["rate"]==rates[strategy], f"Changed trial {k}")
            grid.remove((strategy,ratio,seed))
            subset = load_config(meta/f"subset_{seed}_{ratio}.json")
            require(digest(subset["ids"])==subset["fingerprint"]==trial["subset"] and
                    len(set(subset["ids"]))==subset["n"]==len(subset["ids"])==trial["samples"]
                    and subset["positive"]==trial["positive"] and subset["negative"]==trial["negative"]
                    and set(subset["ids"]).isdisjoint(self.labels[t].index), "Wrong training subset")
            for d in DOMAINS:
                score = one(rows,trial_id=k,domain=d)
                require((score.strategy,score.ratio,score.seed,score.rate)==
                        (strategy,ratio,seed,trial["rate"]), "Wrong seed, ratio or strategy")
                stem = f"{k}_{d}"
                marker = load_config(meta/f"evaluation_{stem}.json")
                require(marker["identity"]==digest([final,k,d,self.test_hashes[d]]), "Test identity mismatch")
                path = base/f"predictions/{stem}.csv"
                verify(path,marker["sha"])
                info = {a:trial[a] for a in ("seconds","epochs","best_epoch","trainable","total",
                                             "samples","subset","rate")}
                self.add(SCRATCH if strategy=="scratch" else FT,s,t,score,path,domain=d,
                         strategy=strategy,ratio=ratio,seed=seed,checkpoint=h,trial_id=k,**info)
        require(not grid, "Incomplete strategy grid")
        summary = aggregate(rows,["domain","strategy","ratio","rate"],METRICS)
        checked_table(pd.read_csv(base/"tables/evaluation_summary.csv"),summary,
                      ["domain","strategy","ratio","rate"])
        refs = load_config(meta/"references.json")
        for field,a,b in [("zero",s,t),("original",s,s),("target_only",t,t)]:
            require(np.isclose(refs[field],self.rows[key(OPT,a,b)]["Macro F1"]), "Wrong reference")
        changes = self.gains(s,t)
        saved = pd.read_csv(base/"tables/gains.csv")
        checked_table(changes,saved,["strategy","ratio","seed"])
        checked_table(pd.read_csv(base/"tables/gains_summary.csv"),
                      aggregate(saved,["strategy","ratio"],saved.columns[3:]),["strategy","ratio"])

    def gains(self,s,t):
        original,zero = [self.rows[key(OPT,s,d)]["Macro F1"] for d in (s,t)]
        changes = []
        for r in self.rows.values():
            if r["source"]!=s or r["domain"]!=t or r["variant"]!=FT:
                continue
            st,x,i = r["strategy"],r["ratio"],r["seed"]
            source = self.rows[paired_key(s,t,st,x,i,s)]["Macro F1"]
            scratch = self.rows[paired_key(s,t,"scratch",x,i)]
            require(scratch["subset"]==r["subset"] and scratch["seed"]==i, "Unmatched scratch")
            target = r["Macro F1"]
            diff = dict(adaptation=target-zero, transfer=target-scratch["Macro F1"],
                        forgetting=original-source)
            changes.append(dict(direction=f"{s}_to_{t}", strategy=st,ratio=x,seed=i,
                target_score=target, source_score=source, **diff, **{k+"_pp":v*100 for k,v in diff.items()},
                retention_percent=100*source/original if original else np.nan))
        return pd.DataFrame(changes)

    def validate(self):
        self.historical()
        for direction in DIRECTIONS:
            self.adaptation(direction)
        a,b = self.identities.values()
        require(a["datasets"]==b["datasets"] and a["implementation"]==b["implementation"],
                "Incompatible direction runs")
        base = self.results/"domain_adaptation"
        for name in ("evaluation_summary","gains_summary","oov"):
            path = Path("tables")/(name+".csv")
            expected = pd.concat([pd.read_csv(base/d/path).assign(direction=d)
                                  for d in DIRECTIONS],ignore_index=True)
            if (base/"combined"/path).exists():
                pd.testing.assert_frame_equal(pd.read_csv(base/"combined"/path),expected,
                                              check_exact=False,atol=1e-9)
            else:
                self.skip("Combined "+name,"Missing combined table. Direction tables used.")
        return self


def aggregate(frame,keys,columns):
    grouped = frame.groupby(keys)[list(columns)]
    require(grouped.size().eq(3).all(), "Expected exactly three seeds")
    return grouped.mean().join(grouped.std(ddof=1).add_suffix("_sd")).reset_index()


def manifest(catalog):
    rows = []
    for i,(group,a,b) in enumerate(plan(),1):
        missing = [m for m in [a,b] if m not in catalog.frames]
        row = dict(pair=f"{group}{i:02}", group=group, A=a, B=b,
                   orientation="A minus B", partition="Test", status="skipped" if missing else "eligible",
                   reason="Missing predictions: "+", ".join(missing) if missing else "")
        for side,name in [("A",a),("B",b)]:
            meta = catalog.rows.get(name,{})
            for field in ("seed","checkpoint","config","commit","trial_id","domain","prediction_origin"):
                row[f"{side}_{field}"] = meta.get(field)
            if name in catalog.frames:
                row[side+"_prediction_sha"] = hashlib.sha256(
                    catalog.frames[name].to_csv(lineterminator="\n").encode()).hexdigest()
        if not missing:
            require(row["A_domain"]==row["B_domain"],"Unmatched test domains")
            align(catalog.frames[a],catalog.frames[b])
        rows.append(row)
    return pd.DataFrame(rows)


def transitions(a,b):
    b = align(a,b)
    code = (a.pred==a.y).to_numpy(int)*2+(b.pred==b.y).to_numpy(int)
    return pd.Series(np.array(TRANSITIONS)[[0,2,1,3]][3-code], index=a.index, name="transition")


def agreement(a,b):
    return agreement_counts(transitions(a,b))


def agreement_counts(change):
    counts = change.value_counts().reindex(TRANSITIONS, fill_value=0)
    both, fixed, new, wrong = map(int,counts)
    return dict(n=len(change), both_correct=both, both_wrong=wrong, only_A=new, only_B=fixed,
                **{name+"_fraction":v/len(change) for name,v in zip(TRANSITIONS,counts)})


def mcnemar(only_a,only_b):
    total = only_a+only_b
    return binomtest(only_a,total,.5,alternative="two-sided").pvalue if total else 1.


def holm(p):
    p = np.asarray(p,float)
    order = np.argsort(p,kind="stable")
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(1,np.maximum.accumulate(p[order]*np.arange(len(p),0,-1)))
    return adjusted


def macro_counts(tn,fp,fn,tp):
    def divide(num,den):
        return np.divide(num,den,out=np.zeros_like(den,dtype=float),where=den!=0)
    return divide(tn,2*tn+fp+fn)+divide(tp,2*tp+fp+fn)


def bootstrap(y,a,b,reps=5000,seed=42):
    """Shared review indices within each true class. No pooling of fitted seeds."""
    rng = np.random.default_rng(seed)
    y,a,b = map(np.asarray,(y,a,b))
    neg,pos = [np.flatnonzero(y==i) for i in (0,1)]
    require(len(neg) and len(pos) and len(a)==len(y)==len(b), "Need two matched classes")

    def delta(i,j):
        def score(pred):
            fp,tp = pred[i].sum(axis=-1),pred[j].sum(axis=-1)
            return macro_counts(len(neg)-fp,fp,len(pos)-tp,tp)
        return score(a)-score(b)

    samples = []
    for start in range(0,reps,128):
        size = min(128,reps-start)
        samples.extend(delta(*(rng.choice(ix,(size,len(ix))) for ix in (neg,pos))))
    lo,hi = np.percentile(samples,[2.5,97.5])
    diff = float(delta(neg,pos))
    return dict(difference=diff, lower=lo, upper=hi, difference_pp=100*diff, lower_pp=100*lo,
                upper_pp=100*hi, replicates=reps, bootstrap_seed=seed)


def calibration(frame):
    if "p" not in frame or frame.p.isna().any():
        return None, []
    p = frame.p.to_numpy()
    require(np.isfinite(p).all() and ((0<=p)&(p<=1)).all(), "Bad probabilities")
    conf = np.maximum(p,1-p)
    correct = (frame.pred==frame.y).to_numpy()
    edges = np.arange(50,101,5)/100
    group = np.searchsorted(edges[1:-1],conf,side="right")
    bins = []
    for i in np.unique(group):
        mask = group==i
        bins.append(dict(left=edges[i],right=edges[i+1],count=int(mask.sum()),
                         mean_confidence=conf[mask].mean(),accuracy=correct[mask].mean()))
    ece = sum(r["count"]*abs(r["mean_confidence"]-r["accuracy"]) for r in bins)/len(p)
    return dict(brier=np.mean((p-frame.y.to_numpy())**2),top_label_ece=ece,
                correct_confidence=conf[correct].mean() if correct.any() else np.nan,
                incorrect_confidence=conf[~correct].mean() if (~correct).any() else np.nan,
                high_confidence_errors=int(((conf>=CFG["high_confidence"]) & ~correct).sum()),
                low_confidence=int((conf<CFG["low_confidence_below"]).sum()),n=len(p)), bins


def manual_sample(a,b,limit=10,seed=42):
    b = align(a,b)
    frame = pd.DataFrame(dict(true_label=a.y,zero_prediction=a.pred,tuned_prediction=b.pred,
                              zero_probability=a.p,tuned_probability=b.p,transition=transitions(a,b)))
    rng = np.random.default_rng(seed)
    selected,counts = [],[]
    for category in TRANSITIONS[1:]:
        group = frame[frame.transition==category].sort_index()
        queues = [list(rng.permutation(group.index[group.true_label==i])) for i in (0,1)]
        n = min(limit,len(group))
        for j in range(n):
            selected.append((queues[j%2] or queues[1-j%2]).pop())
        counts.append(dict(transition=category,available=len(group),sampled=n))
    return frame.loc[selected].copy(),counts


def bin_labels(frame):
    frame = frame.copy()
    frame["length_bin"] = pd.cut(frame.tokens,[-1,0,20,50,100,200,np.inf],labels=LENGTH_LABELS)
    if "oov_rate" in frame:
        frame["oov_bin"] = pd.cut(frame.oov_rate,[-1,0,.1,.25,.5,.75,1],labels=OOV_LABELS)
        frame["oov_bin"] = frame.oov_bin.cat.add_categories(["Empty (undefined)"])
        frame.loc[frame.tokens==0,"oov_bin"] = "Empty (undefined)"
    return frame


def token_features(counts, ids):
    """IDs are the actual vectorizer output. Zero is padding and one is OOV."""
    eligible = (ids!=0).sum(axis=1)
    unknown = (ids==1).sum(axis=1)
    require(np.array_equal(eligible,np.minimum(counts,ids.shape[1])), "Tokenization mismatch")
    return pd.DataFrame(dict(tokens=counts,eligible=eligible,oov=unknown,known=eligible-unknown,
        truncated=counts-eligible,contains_oov=unknown>0,
        oov_rate=np.divide(unknown,eligible,out=np.full(len(ids),np.nan),where=eligible!=0)))


def review_features(frame,vector=None):
    import tensorflow as tf
    pieces, visible = [],set()
    for start in range(0,len(frame),256):
        texts = tf.constant(frame.cleaned_content.iloc[start:start+256].tolist())
        tokens = tf.strings.split(texts)
        counts = tokens.row_lengths().numpy()
        if vector is None:
            pieces.append(pd.DataFrame(dict(tokens=counts)))
        else:
            ids = vector(texts).numpy()
            pieces.append(token_features(counts,ids))
            visible.update(tokens[:,:ids.shape[1]].flat_values.numpy().tolist())
    features = pd.concat(pieces,ignore_index=True)
    features.index = frame.ReviewId.rename("id")
    summary = {}
    if vector is not None:
        known = {s.encode() for s in vector.get_vocabulary()[2:]}
        summary = dict(eligible=features.eligible.sum(),oov=features.oov.sum(),
            truncated=features.truncated.sum(),token_rate=features.oov.sum()/max(1,features.eligible.sum()),
            reviews_percent=100*features.contains_oov.mean(),unique_rate=len(visible-known)/max(1,len(visible)))
    return bin_labels(features),summary


def test_data(catalog,storage,domain,split="test"):
    from .lstm_tuning import fingerprint
    name = f"{domain}_{split}"
    path = Path(storage)/"data/processed"/(name+".csv")
    frame = load_partition(path)
    validate_partition(frame,size=EXPECTED_SIZES[name],split=split)
    require(frame.Type.eq(domain.title()+" Review").all(), "Wrong processed domain")
    if split=="test":
        expected = catalog.test_hashes[domain]
        align(catalog.labels[domain],frame.set_index("ReviewId").rename(columns={"label":"y"}))
    else:
        expected = load_config(catalog.results/f"lstm_tuning/{domain}/metadata/run.json")[
            "identity"]["fingerprints"][split]
    require(fingerprint(frame)==expected, f"{name} fingerprint mismatch. Check Day 7 pandas 2.2.3.")
    return frame


def source_vector(catalog,storage,direction):
    from .domain_adaptation import inspect_model
    from . import domain_adaptation as da
    s,_ = DIRECTIONS[direction]
    trial = catalog.trials[s]
    path = Path(storage)/f"models/{s}_lstm_optimized.keras"
    require(da.checksum(path)==trial["checkpoint_hash"],"Changed source checkpoint")
    model = da.tf.keras.models.load_model(path,compile=False)
    require(inspect_model(model,s)==catalog.identities[direction]["vocabulary"],"Day 8 vocabulary mismatch")
    vector = da.layers(model)[0]
    require(digest(vector.get_vocabulary())==trial["vocabulary_hash"],"Day 7 vocabulary mismatch")
    return vector


def bin_errors(frame,column,labels):
    rows = []
    if column=="oov_bin" and frame[column].eq("Empty (undefined)").any():
        labels = [*labels,"Empty (undefined)"]
    for label in labels:
        group = frame[frame[column]==label]
        n = len(group)
        correct = group.y==group.pred
        single = group.y.nunique()==1
        rows.append(dict(bin=label,n=n,positive=int(group.y.sum()),negative=int(n-group.y.sum()),
            accuracy=correct.mean(),error_rate=(~correct).mean(),small=n<CFG["small_bin"],single_class=single,
            macro_f1=f1_score(group.y,group.pred,average="macro",zero_division=0)
                     if n and not single else np.nan,
            confidence=np.maximum(group.p,1-group.p).mean()))
    require(sum(row["n"] for row in rows)==len(frame),"Unaccounted review bin")
    return rows


def association(frame,column,reps=CFG["association_replicates"]):
    f = frame.dropna(subset=[column])
    x,y = f[column].to_numpy(),(f.y!=f.pred).to_numpy(int)
    out = dict(variable=column,n=len(x),rho=np.nan,lower=np.nan,upper=np.nan,valid_replicates=0)
    if len(np.unique(x))<2 or len(np.unique(y))<2:
        return dict(out,status="undefined: constant or empty")
    rng = np.random.default_rng(42)
    values = []
    for _ in range(reps):
        ix = rng.integers(len(x),size=len(x))
        if np.ptp(x[ix]) and np.ptp(y[ix]):
            values.append(spearmanr(x[ix],y[ix]).statistic)
    out.update(status="descriptive",rho=spearmanr(x,y).statistic,valid_replicates=len(values))
    if values:
        out["lower"],out["upper"] = np.percentile(values,[2.5,97.5])
    return out


def verify_archive(path, expected):
    """Read the completed backup back from its destination, including its hash manifest."""
    with ZipFile(path) as archive:
        require(len(archive.namelist())==len(expected) and set(archive.namelist())==set(expected),
                "Archive member mismatch")
        for name,h in expected.items():
            require(hashlib.sha256(archive.read(name)).hexdigest()==h,f"Backup mismatch: {name}")
        require(json.loads(archive.read("metadata/checksums.json"))==
                {k:v for k,v in expected.items() if k!="metadata/checksums.json"},
                "Invalid backup checksums")


class Outputs:
    """Only files explicitly created for this run can enter its archive."""
    def __init__(self, directory):
        self.root = Path(directory)
        if self.root.with_suffix(".zip").exists() or (self.root.exists() and any(self.root.iterdir())):
            raise FileExistsError("Output exists. Choose a new run directory to preserve earlier results.")
        self.files = {}
        for folder in ("tables","metadata","figures","error_analysis"):
            (self.root/folder).mkdir(parents=True,exist_ok=True)

    def write(self,relative,writer):
        path = self.root/relative
        require(path.resolve().is_relative_to(self.root.resolve()), "Unsafe output")
        tmp = path.with_suffix(".tmp"+path.suffix)
        writer(tmp)
        tmp.replace(path)
        self.files[relative] = hashlib.sha256(path.read_bytes()).hexdigest()

    def table(self,name,rows,folder="tables"):
        frame = pd.DataFrame(rows)
        require(not {"cleaned_content","Content","review_text","text"} & set(frame), "Private text")
        self.write(f"{folder}/{name}.csv",lambda p:frame.to_csv(p,index=False))
        return frame

    def metadata(self,name,value):
        self.write(f"metadata/{name}.json",lambda p:p.write_text(
            json.dumps(value,indent=2,allow_nan=False),encoding="utf8"))

    def plot(self,name,fig):
        import matplotlib.pyplot as plt
        self.write(f"figures/{name}.png",lambda p:fig.savefig(p,dpi=300,bbox_inches="tight",facecolor="white"))
        plt.close(fig)

    def export(self):
        self.metadata("checksums",{k:v for k,v in self.files.items() if k!="metadata/checksums.json"})
        dest = self.root.with_suffix(".zip")
        tmp = dest.with_suffix(".tmp.zip")
        with ZipFile(tmp,"w",ZIP_DEFLATED) as archive:
            for rel,h in sorted(self.files.items()):
                path = self.root/rel
                raw = path.read_bytes()
                require(not path.is_symlink() and hashlib.sha256(raw).hexdigest()==h,"Changed export")
                archive.writestr(rel,raw)
        verify_archive(tmp,self.files)
        if dest.exists():
            raise FileExistsError("Backup already exists. Choose a new run directory.")
        tmp.replace(dest)
        verify_archive(dest,self.files)
        return dest


def prepare(c,out,storage=None):
    """Persist the entire family before computing pairwise results."""
    out.table("inventory",inventory(c.root,storage))
    if any(r.get("prediction_origin")=="recovered" for r in c.rows.values()):
        out.metadata("lr_recovery",dict(historical_hashes_available=False,
            provenance="Recovered from current model candidates. Metric agreement cannot establish historical identity.",
            implementation=hashlib.sha256(Path(__file__).with_name("lr_recovery.py").read_bytes()).hexdigest()))
    out.metadata("protocol",dict(config=CFG,python=platform.python_version(),pandas=pd.__version__,
        numpy=np.__version__,sklearn=sklearn.__version__,scipy=scipy.__version__,
        implementation=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        test_fingerprints=c.test_hashes,design=DESIGN))
    pairs = manifest(c)
    out.table("comparisons",pairs,"metadata")
    for r in pairs[pairs.status=="skipped"].itertuples():
        c.skip(r.pair,r.reason)
    return pairs


def comparison(c,out):
    data = out.table("model_comparison",list(c.rows.values()))
    out.table("per_class",[dict(model=name,**r) for name,cm in c.cm.items() for r in per_class(cm)])
    gaps,changes = [],[]
    for s,t in DIRECTIONS.values():
        for variant in (LR,INITIAL,OPT):
            inside,cross = [c.rows[key(variant,s,d)]["Macro F1"] for d in (s,t)]
            gaps.append(dict(source=s,target=t,variant=variant,in_domain=inside,zero_shot=cross,
                             **gap(inside,cross)))
        for d in (s,t):
            a,b = [c.rows[key(v,s,d)] for v in (INITIAL,OPT)]
            delta = {field:b[field]-a[field] for field in ("Macro F1","trainable","total","seconds")}
            changes.append(dict(source=s,domain=d,initial=a["Macro F1"],optimized=b["Macro F1"],
                    change_pp=100*delta["Macro F1"],**delta))
    return data,out.table("transfer_gaps",gaps),out.table("tuning_changes",changes)


def efficiency(c,out):
    frame = pd.DataFrame(c.rows.values())
    adapted = frame[frame.ratio.notna()].copy()
    adapted["direction"] = adapted.source+"_to_"+adapted.target
    target = adapted[adapted.domain==adapted.target].copy()
    target["pretraining_seconds"] = [c.trials[s]["seconds"] if v==FT else 0
                                     for s,v in zip(target.source,target.variant)]
    target["selected_source_fit_plus_adaptation_seconds"] = (target.seconds+target.pretraining_seconds).where(target.variant==FT)
    out.table("training_efficiency",target)
    out.table("adaptation_summary",aggregate(adapted,["direction","domain","strategy","ratio"],METRICS))
    summary = aggregate(target,["direction","strategy","ratio"],METRICS+[
        "seconds","best_epoch","epochs","selected_source_fit_plus_adaptation_seconds","samples","trainable"])
    thresholds = []
    for direction,(s,t) in DIRECTIONS.items():
        ix = summary.direction==direction
        full = summary[ix & (summary.strategy=="full")].sort_values("ratio")
        score = one(full,ratio=1.)["Macro F1"]
        summary.loc[ix,"zero_shot"] = c.rows[key(OPT,s,t)]["Macro F1"]
        summary.loc[ix,"target_only"] = c.rows[key(OPT,t,t)]["Macro F1"]
        summary.loc[ix,"percent_of_full"] = 100*summary.loc[ix,"Macro F1"]/score if score else np.nan
        for frac in CFG["full_score_fractions"]:
            reached = full[full["Macro F1"]>=frac*score]
            thresholds.append(dict(direction=direction,fraction=frac,threshold=frac*score,
                first_observed_ratio=reached.ratio.min() if score else np.nan))
    out.table("efficiency_thresholds",thresholds)
    gains = pd.concat([c.gains(s,t) for s,t in DIRECTIONS.values()],ignore_index=True)
    out.table("transfer_and_retention",gains)
    means = aggregate(gains,["direction","strategy","ratio"],
                      [x for x in gains if x not in ("direction","strategy","ratio","seed")])
    return out.table("data_efficiency",summary),out.table("gain_summary",means)


def verify_manifest(c,out,pairs):
    path = out.root/"metadata/comparisons.csv"
    require(pairs.equals(manifest(c)) and hashlib.sha256(path.read_bytes()).hexdigest()==
            out.files["metadata/comparisons.csv"],"Comparison manifest changed")

def describe_pairs(c,out,pairs):
    """A is before and B is after. Fixed = B alone correct, new = A alone correct."""
    verify_manifest(c,out,pairs)
    rows,changes = [],[]
    for r in pairs[pairs.status=="eligible"].itertuples():
        change = transitions(c.frames[r.A],c.frames[r.B])
        changes.append(change.rename_axis("id").reset_index().assign(pair=r.pair))
        rows.append(dict(pair=r.pair,A=r.A,B=r.B,**agreement_counts(change)))
    if not rows:
        return pd.DataFrame()
    out.table("transitions",pd.concat(changes,ignore_index=True),"error_analysis")
    result = out.table("agreement",rows)
    transition_figure(out,result)
    return result


def statistics(c,out,pairs,reps=CFG["bootstrap_replicates"]):
    verify_manifest(c,out,pairs)
    if "tables/agreement.csv" not in out.files:
        describe_pairs(c,out,pairs)
    if "tables/agreement.csv" not in out.files:
        c.skip("statistics","No matched pairs")
        return pd.DataFrame()
    path = out.root/"tables/agreement.csv"
    require(hashlib.sha256(path.read_bytes()).hexdigest()==out.files["tables/agreement.csv"],
            "Agreement table changed")
    agreement_table = pd.read_csv(path)
    rows = []
    for r in pairs[pairs.status=="eligible"].itertuples():
        a,b = c.frames[r.A],c.frames[r.B]
        b = align(a,b)
        counts = one(agreement_table,pair=r.pair,A=r.A,B=r.B).to_dict()
        p = mcnemar(counts["only_A"],counts["only_B"])
        rows.append(dict(**counts,p_raw=p,
            discordant=counts["only_A"]+counts["only_B"],
            accuracy_direction="A" if counts["only_A"]>counts["only_B"] else
                               "B" if counts["only_B"]>counts["only_A"] else "tie",
            **bootstrap(a.y,a.pred,b.pred,reps,CFG["bootstrap_seed"])))
    results = pd.DataFrame(rows)
    results["p_holm"] = holm(results.p_raw)
    results["reject_accuracy_null"] = results.p_holm<=CFG["alpha"]
    return out.table("agreement_mcnemar_bootstrap_holm",results)


def confidence(c,out):
    summaries,bins = [],[]
    for direction,(s,t) in DIRECTIONS.items():
        for name in [key(OPT,s,t),paired_key(s,t),paired_key(s,t,"scratch")]:
            scores,groups = calibration(c.frames[name]) if name in c.frames else (None,[])
            if scores is None:
                c.skip("confidence "+name,"No verified probability")
                continue
            meta = dict(direction=direction,model=name,variant=c.rows[name]["variant"])
            summaries.append(dict(**meta,**scores))
            bins.extend(dict(**meta,**r) for r in groups)
    for s,t in product(DOMAINS,repeat=2):
        name = key(LR,s,t)
        if name not in c.frames or not c.rows[name].get("probability_verified"):
            continue
        scores,groups = calibration(c.frames[name])
        require(scores is not None, "Verified LR probabilities missing")
        meta = dict(direction=f"{s}_to_{t}",model=name,variant=LR)
        summaries.append(dict(**meta,**scores))
        bins.extend(dict(**meta,**r) for r in groups)
    if summaries:
        out.table("confidence",summaries)
        return out.table("calibration_bins",bins)
    return pd.DataFrame()


def preflight(c, storage, *, use_vocabulary=False):
    """Optional input audit only. Never return review text or labels in the public report."""
    storage = Path(storage)
    inputs, status = {}, []
    for direction,(s,t) in DIRECTIONS.items():
        parts = {}
        for split in (("test","train","validation") if use_vocabulary else ("test",)):
            name = f"{t}_{split}"
            try:
                parts[split] = test_data(c,storage,t,split)
                state = "verified"
            except FileNotFoundError:
                state = "unavailable: missing partition"
            except ValueError as error:
                state = ("incompatible: "+str(error) if "fingerprint mismatch" in str(error)
                         else "incompatible: schema, partition, sample IDs or true labels")
            status.append(dict(direction=direction,input=name,status=state))
        vector = None
        if use_vocabulary:
            path = storage/f"models/{s}_lstm_optimized.keras"
            if path.exists():
                # Any checksum, deserialization, architecture or vocabulary failure is fatal.
                vector = source_vector(c,storage,direction)
                state = "verified"
            else:
                state = "unavailable: missing source checkpoint"
            status.append(dict(direction=direction,input=path.name,status=state))
        inputs[direction] = (parts,vector)
    return inputs,pd.DataFrame(status)


def reviews(c,out,storage,*,use_data=False,use_vocabulary=False,private=False,
            private_dir=None, checked=None):
    """Optional data phase. Fail closed per direction. Sampling never requires text."""
    bins,associations,manual,counts,coverage = [],[],[],[],[]
    inputs = {}
    if use_data:
        inputs,status = checked if checked is not None else preflight(c,storage,use_vocabulary=use_vocabulary)
        out.table("input_preflight",status,"metadata")
        for row in status.itertuples():
            if row.status!="verified":
                c.skip(row.input,row.status)
    for direction,(s,t) in DIRECTIONS.items():
        a,b = key(OPT,s,t),paired_key(s,t)
        features = None
        parts,vector = inputs.get(direction,({},None))
        data = parts.get("test")
        if not use_data:
            c.skip(direction+" length","Dataset phase disabled")
        if data is not None:
            if vector is None:
                features,_ = review_features(data)
            else:
                saved = pd.read_csv(c.results/f"domain_adaptation/{direction}/tables/oov.csv")
                for split in ("test","train","validation"):
                    if split not in parts:
                        continue
                    part = parts[split]
                    f,stats = review_features(part,vector)
                    old = one(saved,split=split)
                    require(all(np.isclose(old[k],v,rtol=1e-8) for k,v in stats.items()),
                            f"Day 8 OOV mismatch {direction} {split}")
                    coverage.append(dict(direction=direction,split=split,**stats))
                    if split=="test":
                        features = f
            out.table(direction+"_features",features.reset_index(),"error_analysis")
        if features is None or "oov_rate" not in features:
            c.skip(direction+" OOV bins and associations","Requires verified vocabulary and test partition")
        if data is None or not private:
            c.skip(direction+" private text","Not requested or verified test data unavailable")
        for name in (a,b):
            if name not in c.frames or features is None:
                continue
            frame = c.frames[name].join(features,validate="one_to_one")
            require(frame.tokens.notna().all() and len(frame)==len(features),"Unmatched review features")
            meta = dict(direction=direction,model=name,variant=c.rows[name]["variant"])
            for col,labels,variable in [("length_bin",LENGTH_LABELS,"tokens"),("oov_bin",OOV_LABELS,"oov_rate")]:
                if col not in frame:
                    continue
                bins.extend(dict(**meta,feature=col,**r) for r in bin_errors(frame,col,labels))
                associations.append(dict(**meta,stratum="all",**association(frame,variable)))
            if "oov_rate" in frame:
                for label in LENGTH_LABELS:
                    group = frame[frame.length_bin==label]
                    associations.append(dict(**meta,stratum=label,**association(group,"oov_rate")))
        if a not in c.frames or b not in c.frames:
            c.skip(direction+" manual review","Missing predictions")
            continue
        sample,available = manual_sample(c.frames[a],c.frames[b],CFG["manual_per_category"],PRIMARY)
        sample["direction"] = direction
        for field in ("tokens","oov_rate"):
            sample[field] = features[field] if features is not None and field in features else np.nan
        for field in ("primary_category","secondary_category","reviewer_notes","annotation_status"):
            sample[field] = ""
        manual.append(sample.reset_index())
        counts.extend(dict(direction=direction,**row) for row in available)
        if private and data is not None:
            directory = Path(private_dir or c.root/"results/predictions/day9_local")
            require(not directory.resolve().is_relative_to(out.root.resolve()),
                    "Private annotations must be outside public outputs")
            directory.mkdir(exist_ok=True,parents=True)
            dest = directory/f"{direction}.csv"
            if dest.exists():
                c.skip(direction+" private file","Existing annotations preserved")
            else:
                sample["review_text"] = data.set_index("ReviewId").cleaned_content
                sample.to_csv(dest,mode="x")
    if manual:
        out.table("annotation_template",pd.concat(manual,ignore_index=True),"error_analysis")
        out.table("sampling_counts",counts,"error_analysis")
    if coverage:
        out.table("verified_oov",coverage)
    if associations:
        out.table("associations",associations)
    return out.table("error_bins",bins) if bins else pd.DataFrame()


COLORS = ["#22577a","#c85c28","#168579","#7856a1"]
SHORT = {LR:"LR",INITIAL:"Initial",OPT:"Optimized",FT:"Full",SCRATCH:"Scratch"}


def panels(title,n=2,height=4.1):
    import matplotlib.pyplot as plt
    fig,axes = plt.subplots(1,n,figsize=(6*n,height),squeeze=False,layout="constrained")
    fig.suptitle(title,fontsize=14,fontweight="bold")
    for ax in axes[0]:
        ax.spines[["right","top"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y",color="#e5e9ee")
    return fig,axes[0]


def direction_title(d):
    return d.replace("_to_"," → ").title()


def comparison_figures(c,out,data,gaps,tuning):
    for name,mode in [("in_domain","in-domain"),("zero_shot","zero-shot")]:
        fig,(ax,) = panels(mode.title()+" test performance",1)
        group = data[data.experiment==mode]
        pivot = group.pivot(index="source",columns="variant",values="Macro F1")
        pivot[[LR,INITIAL,OPT]].plot.bar(ax=ax,color=COLORS,rot=0,legend=False)
        ax.set(xlabel="Training domain",ylabel="Macro F1",ylim=(0,1))
        ax.legend(loc="lower center",fontsize=8,ncol=3)
        out.plot(name,fig)
    fig,(ax,) = panels("In-domain minus zero-shot",1)
    gaps.pivot(index="source",columns="variant",values="gap_pp").plot.bar(ax=ax,color=COLORS,rot=0)
    ax.set(xlabel="Training domain",ylabel="Macro F1 gap (percentage points)")
    ax.axhline(0,color="black",lw=.7)
    out.plot("transfer_gap",fig)
    fig,(ax,) = panels("LSTM tuning by evaluation scenario",1)
    for i,r in enumerate(tuning.itertuples()):
        ax.plot([0,1],[r.initial,r.optimized],"o-",color=COLORS[i],
                label=f"{r.source.title()} → {r.domain.title()}")
    ax.set_xticks([0,1],["Initial","Optimized"])
    ax.set_ylabel("Macro F1")
    ax.legend(fontsize=8,loc="center left",bbox_to_anchor=(1, .5))
    out.plot("tuning",fig)
    for direction,(s,t) in DIRECTIONS.items():
        models = [k for k in (key(OPT,s,t),paired_key(s,t)) if k in c.cm]
        if len(models)!=2:
            continue
        from sklearn.metrics import ConfusionMatrixDisplay
        fig,axes = panels(direction_title(direction)+" · test review counts")
        for ax,name,title in zip(axes,models,["Zero-shot","Full · 10% · seed 42"]):
            ax.grid(False)
            ConfusionMatrixDisplay(c.cm[name],display_labels=["Negative","Positive"]).plot(
                ax=ax,cmap="Blues",colorbar=False,values_format="d")
            ax.set_title(title)
        out.plot("confusion_"+direction,fig)


def paired_figures(out,results):
    if results.empty:
        return
    fig,(ax,) = panels("Paired Macro F1 · individual 95% intervals",1,.39*len(results)+2)
    labels = []
    for i,r in enumerate(results.itertuples()):
        def short(name):
            fields = name.split("/")
            return SHORT[fields[0]] if len(fields)==2 else fields[2].replace("_"," ")+" "+f"{float(fields[3]):.0%}"
        labels.append(f"{r.pair}   {direction_title(r.A.split('/')[1])}   {short(r.A)} − {short(r.B)}")
        ax.hlines(i,r.lower_pp,r.upper_pp,color=COLORS[0],lw=2)
        ax.scatter(r.difference_pp,i,color=COLORS[1],zorder=3)
    ax.axvline(0,color="gray",ls="--")
    ax.set_yticks(range(len(labels)),labels,fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("A − B (percentage points)")
    out.plot("paired_intervals",fig)


def transition_figure(out,results):
    subset = results[results.pair.str.startswith("C")].copy()
    if len(subset):
        fig,(ax,) = panels("Zero-shot to full · 10% · seed 42",1)
        subset.index = [direction_title(x.split("/")[1]) for x in subset.A]
        (subset[[t+"_fraction" for t in TRANSITIONS]]*100).set_axis(
            TRANSITIONS,axis=1).plot.barh(stacked=True,ax=ax,color=COLORS)
        ax.set_xlabel("Share of reviews (%)")
        ax.legend(loc="upper center",bbox_to_anchor=(.5,-.18),ncol=2)
        out.plot("transitions",fig)


def diagnostic_figures(out,bins,errors):
    if not bins.empty:
        for name in ("reliability","confidence_distribution"):
            fig,axes = panels("Top-label confidence · 10% adaptation · seed 42")
            for ax,direction in zip(axes,DIRECTIONS):
                ax.set_title(direction_title(direction))
                for i,(v,g) in enumerate(bins[bins.direction==direction].groupby("variant")):
                    if name=="reliability":
                        ax.plot(g.mean_confidence,g.accuracy,"o-",label=v,color=COLORS[i])
                    else:
                        ax.plot((g.left+g.right)/2,100*g["count"]/g["count"].sum(),"o-",
                                color=COLORS[i],label=v)
                if name=="reliability":
                    ax.plot([.5,1],[.5,1],"--",color="gray")
                    ax.set(ylim=(0,1.02),ylabel="Empirical accuracy")
                else:
                    ax.set_ylabel("Reviews (%)")
                ax.set(xlabel="Confidence",xlim=(.49,1.01))
                if ax.get_legend_handles_labels()[0]:
                    ax.legend(fontsize=8)
            out.plot(name,fig)
    if errors.empty:
        return
    for feature,groups in errors.groupby("feature"):
        fig,axes = panels("Test errors by "+("visible OOV rate" if feature=="oov_bin" else "original token count"))
        for ax,direction in zip(axes,DIRECTIONS):
            for i,(v,g) in enumerate(groups[groups.direction==direction].groupby("variant")):
                ax.plot(g.bin,g.error_rate*100,"o-",label=v,color=COLORS[i])
            ax.set(title=direction_title(direction),ylabel="Error rate (%)")
            ax.tick_params(axis="x",rotation=30)
            if ax.get_legend_handles_labels()[0]:
                ax.legend(fontsize=8)
            else:
                ax.text(.5,.5,"Unavailable",transform=ax.transAxes,ha="center")
        out.plot(feature,fig)


def efficiency_figures(c,out,summary,gains):
    coverage = pd.concat([pd.read_csv(c.results/f"domain_adaptation/{d}/tables/oov.csv").assign(
        direction=direction_title(d)) for d in DIRECTIONS])
    out.table("day8_oov",coverage)
    fig,(ax,) = panels("Fixed source vocabulary · target OOV",1)
    (coverage.pivot(index="split",columns="direction",values="token_rate").loc[
        ["train","validation","test"]]*100).plot.bar(ax=ax,color=COLORS,rot=0)
    ax.set(xlabel="",ylabel="OOV share of visible tokens (%)")
    out.plot("oov_coverage",fig)
    for col,title,unit in [("Macro F1","Target performance","Macro F1"),
                           ("seconds","Incremental training time","Seconds per fit"),
                           ("transfer_pp","Full minus matched scratch","Macro F1 gain (pp)"),
                           ("forgetting_pp","Original minus adapted source","Macro F1 decrease (pp)"),
                           ("retention_percent","Target gain and source retention","Source retention (%)")]:
        fig,axes = panels(title+" · three seeds")
        for ax,d in zip(axes,DIRECTIONS):
            ax.set(title=direction_title(d),ylabel=unit)
            target = summary[summary.direction==d]
            groups = target[target.strategy.isin(["full","scratch"])] if col in (
                "Macro F1","seconds") else gains[(gains.direction==d)&(gains.strategy=="full")]
            for i,(st,g) in enumerate(groups.groupby("strategy")):
                g = g.sort_values("ratio")
                if col=="retention_percent":
                    ax.scatter(g.adaptation_pp,g[col],color=COLORS[0])
                    for _,r in g.iterrows():
                        ax.annotate(f"{r.ratio:.0%}",(r.adaptation_pp,r[col]),xytext=(4,3),
                                    textcoords="offset points",fontsize=8)
                    ax.set_xlabel("Adaptation gain (pp)")
                    ax.margins(.18)
                else:
                    ax.errorbar(100*g.ratio,g[col],yerr=g[col+"_sd"],fmt="o-",capsize=3,
                                color=COLORS[i],label=st.title()+" ± SD")
                    ax.set(xscale="log",xlabel="Target training subset (%)")
                    ax.set_xticks([1,5,10,25,50,100],["1","5","10","25","50","100"])
            if col=="Macro F1":
                ax.axhline(target.zero_shot.iloc[0],color="gray",ls="--",label="Zero-shot")
                ax.axhline(target.target_only.iloc[0],color="black",ls=":",label="Optimized target-only")
            if col.endswith("_pp"):
                ax.axhline(0,color="gray",lw=1)
            if col!="retention_percent":
                ax.legend(fontsize=8)
        out.plot(col.replace(" ","_"),fig)


def finish(c,out,tuning,means,results):
    findings = []
    for direction,(s,t) in DIRECTIONS.items():
        row = one(tuning,source=s,domain=t)
        g = one(means,direction=direction,ratio=REF,strategy="full")
        findings.append(dict(direction=direction,tuning_change_pp=row.change_pp,
            full_10pct_adaptation_pp=g.adaptation_pp,full_10pct_transfer_pp=g.transfer_pp,
            full_10pct_forgetting_pp=g.forgetting_pp,full_10pct_retention_percent=g.retention_percent))
    out.table("research_findings",findings)
    out.metadata("limitations",dict(executed_pairs=len(results),notes=[
        "Exploratory post-hoc analyses of previously inspected tests. Conditional on frozen models.",
        "Exact McNemar tests discordant correctness, not Macro F1. Holm family includes executed pairs only.",
        "Paired label-stratified percentile intervals are individual, not simultaneous or retraining intervals.",
        "Non-rejection does not imply equivalence. SD across three seeds is descriptive.",
        "Fixed labeled target validation is additional to each subset. Scratch retains the source vocabulary.",
        "Seconds measure incremental fitting. Selected source fit plus adaptation excludes search and pipeline costs. Hardware, runtime and loss definitions can differ.",
        "Initial total parameters equal trainable counts for the unfrozen architecture. No historical LR or initial checkpoint SHA.",
        "Review associations are descriptive. LSTM OOV differs from TF-IDF coverage.",
        "Confidence bins are left closed, right open except final inclusive. ECE weights by review count.",
        "Manual fields start blank. Multiple categories allowed. No automated explanation is verified."]))
    out.table("skipped",c.skips,"metadata")
    return out.export()
