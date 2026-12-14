"""Synthetic Day 9 analyses. No training or production inference."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from src import comprehensive_analysis as ca
from src import lr_recovery as lr


def frame(y=(0,0,1,1),pred=(0,1,0,1)):
    return pd.DataFrame(dict(y=y,pred=pred,p=np.where(pred,.8,.2)),
                        index=pd.Index(range(len(y)),name="id"))


class AnalysisTests(unittest.TestCase):
    def test_alignment_and_missing(self):
        a = frame()
        pd.testing.assert_frame_equal(ca.align(a,a.iloc[::-1]),a)
        for b in [a.iloc[:-1],a.assign(y=1-a.y),a.rename(index={0:1}),a.rename(index={0:10})]:
            with self.assertRaises(ValueError):
                ca.align(a,b)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/"test.csv"
            self.assertIsNone(ca.predictions(p))
            a.drop(columns="p").to_csv(p)
            self.assertEqual(ca.calibration(ca.predictions(p)),(None,[]))
            a.rename(index={0:1}).to_csv(p)
            with self.assertRaises(ValueError):
                ca.predictions(p)
            a.assign(p=.5).to_csv(p)
            with self.assertRaises(ValueError):
                ca.predictions(p)
            with self.assertRaises(ValueError):
                ca.verify(p,"unrelated")

    def test_transfer_and_manifest(self):
        self.assertAlmostEqual(ca.gap(.8,.6)["gap_pp"],20)
        self.assertAlmostEqual(ca.gap(.8,.6)["relative_percent"],25)
        self.assertTrue(np.isnan(ca.gap(0,.2)["relative_percent"]))
        pairs = list(ca.plan())
        self.assertEqual(len(set(pairs)),26)
        for group,a,b in pairs:
            if group=="D":
                self.assertEqual(a.split("/")[3:],b.split("/")[3:])
                self.assertEqual(a.split("/")[4],"42")
        c = ca.Catalog()
        c.frames = {pairs[0][1]:frame(),pairs[0][2]:frame()}
        c.rows = {pairs[0][1]:dict(domain="movie"),pairs[0][2]:dict(domain="hotel")}
        with self.assertRaises(ValueError):
            ca.manifest(c)

    def test_tokens_bins_and_association(self):
        f = ca.token_features(np.array([0,2,5]),np.array([[0,0,0],[2,1,0],[1,1,4]]))
        self.assertTrue(np.isnan(f.oov_rate[0]))
        self.assertEqual(f.eligible.tolist(),[0,2,3])
        self.assertEqual(f.known.tolist(),[0,1,1])
        self.assertEqual(f.truncated.tolist(),[0,0,2])
        self.assertEqual(f.oov_rate[1],.5)
        f = ca.bin_labels(pd.DataFrame(dict(tokens=[0,1,20,21,50,51,100,101,200,201],
                                    oov_rate=[0,.001,.1,.101,.25,.251,.5,.501,.75,1.])))
        self.assertEqual(f.length_bin.cat.codes.tolist(),[0,1,1,2,2,3,3,4,4,5])
        self.assertEqual(f.oov_bin.cat.codes.tolist(),[6,1,1,2,2,3,3,4,4,5])
        self.assertEqual(ca.bin_labels(pd.DataFrame(dict(tokens=[1],oov_rate=[0]))).oov_bin[0],"0%")
        self.assertTrue(np.isnan(ca.association(frame().assign(tokens=1),"tokens",10)["rho"]))

    def test_transitions_sampling_and_shortage(self):
        a,b = frame(),frame(pred=(0,0,0,0))
        self.assertEqual(ca.transitions(a,b).tolist(),["Still correct","Fixed errors","Still wrong","New errors"])
        self.assertEqual(ca.agreement(a,b)["only_B"],1)
        sample,groups = ca.manual_sample(a,b)
        self.assertEqual(len(sample),3)
        self.assertTrue(sample.index.is_unique)
        self.assertEqual(sum(r["sampled"] for r in groups),3)
        pd.testing.assert_frame_equal(sample,ca.manual_sample(a.iloc[::-1],b)[0])
        a = frame([0,1]*20,[1,0]*20)
        sample,_ = ca.manual_sample(a,a)
        self.assertEqual(sample.true_label.sum(),5)
        self.assertEqual(len(sample),10)

    def test_calibration(self):
        f = frame().assign(p=[.5,.55,.1,1.])
        scores,bins = ca.calibration(f)
        self.assertEqual([g["count"] for g in bins],[1,1,1,1])
        self.assertAlmostEqual(scores["brier"],(.25+.55**2+.9**2)/4)
        self.assertAlmostEqual(scores["top_label_ece"],(.5+.55+.9)/4)
        self.assertEqual(scores["high_confidence_errors"],1)
        self.assertEqual(scores["low_confidence"],2)

    def test_pair_statistics(self):
        self.assertEqual(ca.mcnemar(0,0),1)
        self.assertEqual(ca.mcnemar(5,0),.0625)
        self.assertAlmostEqual(ca.mcnemar(1,7),.0703125)
        np.testing.assert_allclose(ca.holm([.04,.01,.03,.8]),[.09,.04,.09,.8])
        rng = np.random.default_rng(71)
        y = np.repeat([0,1],[19,11])
        a,b = rng.integers(2,size=(2,len(y)))
        result = ca.bootstrap(y,a,b,50,23)
        self.assertEqual(result,ca.bootstrap(y,a,b,50,23))
        def score(p):
            return f1_score(y,p,labels=[0,1],average="macro",zero_division=0)
        self.assertAlmostEqual(result["difference"],score(a)-score(b))
        rng = np.random.default_rng(23)
        ix = np.c_[rng.choice(19,(50,19)),rng.choice(np.arange(19,30),(50,11))]
        delta = [score(a[i])-score(b[i]) for i in ix]
        np.testing.assert_allclose([result["lower"],result["upper"]],np.percentile(delta,[2.5,97.5]))
        self.assertEqual(ca.macro_counts(0,0,0,3),.5)

    def test_required_predictions_and_optional_lr(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(ca.EXPECTED_SIZES,hotel_test=4):
            root = Path(tmp)
            catalog = ca.Catalog(root)
            path = root/"results/baseline/predictions/movie_to_hotel.csv"
            for variant in (ca.INITIAL,ca.OPT,ca.FT,ca.SCRATCH):
                with self.assertRaisesRegex(ValueError,"Missing required historical predictions"):
                    catalog.add(variant,"movie","hotel",{},path)
            self.assertIsNone(ca.lr_prediction(root/"results","movie","hotel"))
            path.parent.mkdir(parents=True)
            frame().drop(columns="p").to_csv(path,lineterminator="\n")
            meta = dict(source="movie",target="hotel",partition="Test",origin="original",
                        test_fingerprint="test",config_hash=ca.digest({}),
                        prediction_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            path.with_suffix(".json").write_text(json.dumps(meta))
            path.write_bytes(path.read_bytes().replace(b"\n",b"\r\n"))
            observed = ca.lr_prediction(root/"results","movie","hotel")
            self.assertEqual(observed,path)
            self.assertEqual(ca.lr_provenance(observed,"movie","hotel","test",{}),"original")
            with self.assertRaises(ValueError):
                ca.lr_provenance(path,"movie","hotel","wrong",{})
            with self.assertRaisesRegex(ValueError,"Confusion mismatch"):
                catalog.add(ca.LR,"movie","hotel",{},path,matrix=np.eye(2)*2)
            catalog.add(ca.LR,"movie","hotel",{"Accuracy":.5},path,matrix=np.ones((2,2)))
            self.assertEqual(len(catalog.frames),1)
            path.write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError,"Checksum mismatch"):
                ca.lr_provenance(path,"movie","hotel","test",{})

    def test_actual_vectorizer_and_empty_coverage(self):
        import tensorflow as tf
        from src.domain_adaptation import oov
        vector = tf.keras.layers.TextVectorization(max_tokens=6,standardize=None,
                 split="whitespace",output_mode="int",output_sequence_length=3,
                 vocabulary=["iyi","kötü","otel","film"])
        before = vector.get_vocabulary()
        data = pd.DataFrame(dict(ReviewId=[90,8,33,2],
            cleaned_content=["iyi otel","x kötü x film","   ","film"]))
        features,summary = ca.review_features(data,vector)
        self.assertEqual(features.index.tolist(),[90,8,33,2])
        self.assertEqual(features.tokens.tolist(),[2,4,0,1])
        self.assertEqual(features.eligible.tolist(),[2,3,0,1])
        self.assertEqual(features.known.tolist(),[2,1,0,1])
        self.assertEqual(features.oov.tolist(),[0,2,0,0])
        self.assertEqual(features.loc[8,"truncated"],1)
        self.assertAlmostEqual(features.loc[8,"oov_rate"],2/3)
        self.assertTrue(np.isnan(features.loc[33,"oov_rate"]))
        self.assertEqual(summary,oov(vector,data))
        self.assertEqual(vector.get_vocabulary(),before)
        joined = features.assign(y=[0,1,0,1],pred=[1,1,0,0],p=[.9,.7,.3,.2])
        bins = ca.bin_errors(joined,"oov_bin",ca.OOV_LABELS)
        self.assertEqual(sum(r["n"] for r in bins),4)
        self.assertEqual(bins[-1]["bin"],"Empty (undefined)")
        self.assertEqual(bins[-1]["n"],1)

    def test_backup_integrity_and_preservation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)/"drive/results/comprehensive_analysis"
            out = ca.Outputs(root)
            out.table("example",[dict(id=1)])
            archive = out.export()
            ca.verify_archive(archive,out.files)
            with self.assertRaises(FileExistsError):
                ca.Outputs(root)
            with ZipFile(archive,"a") as z:
                z.writestr("private.csv","unexpected")
            with self.assertRaisesRegex(ValueError,"member mismatch"):
                ca.verify_archive(archive,out.files)

    def test_smoke(self):
        with tempfile.TemporaryDirectory(prefix="day9-smoke-") as tmp:
            root = Path(tmp)
            c = ca.Catalog(root)
            out = ca.Outputs(root/"results/comprehensive_analysis")
            path = root/"frozen.csv"
            a = frame()
            a.to_csv(path)
            before = path.read_bytes()
            other = root/"other.csv"
            frame(pred=(0,0,0,0)).to_csv(other)
            sizes = {k:4 for k in ca.EXPECTED_SIZES}
            with patch.dict(ca.EXPECTED_SIZES,sizes):
                for d,(s,t) in ca.DIRECTIONS.items():
                    c.trials[s] = dict(seconds=12)
                    folder = root/f"results/domain_adaptation/{d}/tables"
                    folder.mkdir(parents=True)
                    pd.DataFrame(dict(split=["train","validation","test"],token_rate=[.2,.1,.3])).to_csv(
                        folder/"oov.csv",index=False)
                    for domain in (s,t):
                        for v in (ca.LR,ca.INITIAL,ca.OPT):
                            c.add(v,s,domain,{},None if v==ca.LR else path,
                                  matrix=np.ones((2,2),int),seed=42,seconds=10,total=20,trainable=20)
                    grid = list(ca.product(["full","scratch"],ca.RATIOS))+[("head_only",.1),("partial",.1)]
                    for st,x in grid:
                        for seed,domain in ca.product(ca.SEEDS,(s,t)):
                            c.add(ca.SCRATCH if st=="scratch" else ca.FT,s,t,{},other if st=="full" else path,
                                  strategy=st,ratio=x,domain=domain,seed=seed,subset=f"{seed}-{x}",
                                  samples=10,seconds=4,trainable=20,best_epoch=1,epochs=2)
            pairs = ca.prepare(c,out)
            data,gaps,tuning = ca.comparison(c,out)
            summary,means = ca.efficiency(c,out)
            with patch.object(ca,"bootstrap",side_effect=AssertionError), patch.object(
                    ca,"mcnemar",side_effect=AssertionError), patch.object(ca,"holm",side_effect=AssertionError):
                descriptive = ca.describe_pairs(c,out,pairs)
            self.assertEqual(len(descriptive),22)
            self.assertIn("figures/transitions.png",out.files)
            self.assertIn("error_analysis/transitions.csv",out.files)
            self.assertNotIn("p_raw",descriptive)
            results = ca.statistics(c,out,pairs,30)
            self.assertEqual(len(results),22)
            self.assertEqual(len(means),16)
            calibration = ca.confidence(c,out)
            fake = ca.bin_labels(ca.token_features(np.array([1,1,2,3]),
                                 np.array([[2,0],[1,0],[2,3],[1,1]])))
            fake.index.name = "id"
            records = pd.DataFrame(dict(ReviewId=range(4),cleaned_content=["PRIVATE REVIEW"]*4))
            with patch.object(ca,"test_data",return_value=records),patch.object(
                    ca,"review_features",return_value=(fake,{})):
                private_dir = root/"drive/private"
                private_dir.mkdir(parents=True)
                prior = private_dir/"hotel_to_movie.csv"
                prior.write_text("existing annotations")
                errors = ca.reviews(c,out,root,use_data=True,private=True,private_dir=private_dir)
                self.assertEqual(prior.read_text(),"existing annotations")
                self.assertIn("PRIVATE REVIEW",(private_dir/"movie_to_hotel.csv").read_text())
            self.assertEqual(len(errors),48)
            ca.comparison_figures(c,out,data,gaps,tuning)
            ca.diagnostic_figures(out,calibration,errors)
            ca.paired_figures(out,results)
            ca.efficiency_figures(c,out,summary,means)
            (out.root/"tables/token.csv").write_text("PRIVATE REVIEW")
            with self.assertRaises(ValueError):
                out.table("unsafe",records)
            with ZipFile(ca.finish(c,out,tuning,means,results)) as z:
                self.assertIn("figures/paired_intervals.png",z.namelist())
                self.assertNotIn("tables/token.csv",z.namelist())
                for filename in z.namelist():
                    self.assertNotIn(b"PRIVATE REVIEW",z.read(filename))
            self.assertEqual(path.read_bytes(),before)
            c.rows[ca.paired_key("movie","hotel","scratch")]["seed"] = 123
            with self.assertRaises(ValueError):
                c.gains("movie","hotel")

class RecoveryTests(unittest.TestCase):
    """Hand-specified weights and vocabulary. No fitting, no production inputs."""
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="day9-lr-")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.dest = self.root/"results/predictions/day9_lr"
        self.c = ca.Catalog(self.root)
        self.c.test_hashes = dict(movie="movie-test",hotel="hotel-test")
        self.data = pd.DataFrame(dict(ReviewId=[3,0,1,2],label=[1,0,0,1],
                                      cleaned_content=["good","bad","other","other"]))
        self.cfg = ca.load_config(ca.CONFIG_DIR/"baseline_movie_final.json")
        self.cfg["tfidf"]["max_features"] = 2
        self.model = lr.create_logistic_model(self.cfg)
        self.model.classes_ = np.array([0,1])
        self.model.coef_ = np.array([[1.,-1.]])
        self.model.intercept_ = np.array([0.])
        self.model.n_features_in_ = 2
        vector = lr.create_vectorizer(self.cfg)
        vector.idf_ = np.ones(2)
        vector.vocabulary_ = {"good":0,"bad":1}
        folder = self.root/"models/baseline"
        folder.mkdir(parents=True)
        pins = {}
        for s in ca.DOMAINS:
            for kind,obj in [("model",self.model),("vectorizer",vector)]:
                path = folder/f"{s}_{kind}.joblib"
                lr.joblib.dump(obj,path,compress=3)
                pins[path.stem] = hashlib.sha256(path.read_bytes()).hexdigest()
        for p in [patch.dict(lr.CANDIDATES,pins),patch.object(lr,"_config",return_value=self.cfg),
                  patch.object(lr,"SERIALIZED_VERSION",lr.sklearn.__version__),
                  patch.dict(ca.EXPECTED_SIZES,movie_test=4,hotel_test=4),
                  patch.object(ca,"test_data",return_value=self.data)]:
            p.start()
            self.addCleanup(p.stop)
        for _,a,b in ca.plan():
            for name in (a,b):
                if name.startswith(ca.LR+"/"):
                    continue
                domain = name.split("/")[1].split("_to_")[1]
                self.c.frames[name] = frame()
                self.c.rows[name] = dict(domain=domain,seed=42,variant=name.split("/")[0])
                self.c.labels[domain] = frame()[["y"]]
        for s,t in lr.SCENARIOS:
            self.c.add(ca.LR,s,t,{},None,matrix=np.array([[2,0],[1,1]]),samples=20,seed=42)

    def test_read_only_and_defaults(self):
        with patch.object(lr.joblib,"load",side_effect=AssertionError):
            self.assertIs(lr.recover(self.c,self.root),self.c)
            with self.assertRaises(PermissionError):
                lr.recover(self.c,self.root,enabled=True)
            self.assertTrue(lr.inventory(self.root).matches_candidate.all())
        with patch.object(lr.TfidfVectorizer,"transform",side_effect=AssertionError), patch.object(
                lr.LogisticRegression,"predict",side_effect=AssertionError):
            checks,status = lr.preflight(self.c,self.root,trusted=True)
            self.assertEqual(checks.features.tolist(),[2,2])
            self.assertTrue(status.status.eq("verified").all())
            with patch.object(ca,"test_data",side_effect=[self.data,ValueError("fingerprint mismatch")]):
                with self.assertRaisesRegex(ValueError,"fingerprint mismatch"):
                    lr.recover(self.c,self.root,enabled=True,trusted=True)
        self.assertFalse(self.dest.exists())
        (self.root/"models/baseline/hotel_model.joblib").write_bytes(b"changed")
        with patch.object(lr.joblib,"load",side_effect=AssertionError), self.assertRaisesRegex(
                ValueError,"Changed candidate"):
            lr.preflight(self.c,self.root,trusted=True)

    def test_four_verified_exports_and_reuse(self):
        with patch.object(lr.LogisticRegression,"fit",side_effect=AssertionError), patch.object(
                lr.TfidfVectorizer,"fit",side_effect=AssertionError), patch.object(
                lr.TfidfVectorizer,"fit_transform",side_effect=AssertionError):
            attached = lr.recover(self.c,self.root,enabled=True,trusted=True)
        self.assertEqual(len(list(self.dest.iterdir())),8)
        self.assertEqual(ca.manifest(self.c).status.eq("eligible").sum(),22)
        self.assertEqual(ca.manifest(attached).status.eq("eligible").sum(),26)
        for s,t in lr.SCENARIOS:
            f = attached.frames[ca.key(ca.LR,s,t)]
            self.assertEqual(f.pred.tolist(),[0,0,0,1])
            self.assertEqual(f.loc[1,"p"],.5)
        with patch.object(lr.joblib,"load",side_effect=AssertionError):
            reused = lr.recover(self.c,self.root,reuse=True)
        out = ca.Outputs(self.root/"analysis")
        bins = ca.confidence(reused,out)
        self.assertEqual(bins[bins.variant==ca.LR].model.nunique(),4)
        self.assertEqual(len(ca.prepare(reused,out,self.root)),26)
        with ZipFile(out.export()) as z:
            self.assertFalse(any("baseline_" in f or ".joblib" in f for f in z.namelist()))
        with self.assertRaisesRegex(ValueError,"Existing recovery"):
            lr.recover(self.c,self.root,enabled=True,trusted=True)
        csv = self.dest/"baseline_movie_to_movie.csv"
        self.assertNotIn("good",csv.read_text())
        csv.write_text("changed")
        with self.assertRaisesRegex(ValueError,"Checksum"):
            lr.recover(self.c,self.root,reuse=True)

    def test_failed_verification_never_publishes(self):
        name = ca.key(ca.LR,"hotel","hotel")
        self.c.rows[name]["Accuracy"] = .1
        with self.assertRaisesRegex(ValueError,"metric mismatch"):
            lr.recover(self.c,self.root,enabled=True,trusted=True)
        self.assertFalse(self.dest.exists())
        self.c.cm[name] = np.eye(2,dtype=int)*2
        with self.assertRaisesRegex(ValueError,"confusion mismatch"):
            lr.recover(self.c,self.root,enabled=True,trusted=True)
        self.assertFalse(self.dest.exists())
        with patch.object(lr.LogisticRegression,"predict_proba",return_value=np.zeros((4,2))):
            with self.assertRaisesRegex(ValueError,"probability mismatch"):
                lr.recover(self.c,self.root,enabled=True,trusted=True)
        self.assertEqual(ca.manifest(self.c).status.eq("eligible").sum(),22)
