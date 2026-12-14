# SPDX-License-Identifier: Apache-2.0

"""
Test scikit-learn's IsolationForest.
"""

import logging
import unittest
import packaging.version as pv
import numpy as np
import onnx
from numpy.testing import assert_almost_equal
from onnxruntime import InferenceSession, __version__ as ort_version
from sklearn import __version__ as sklv

try:
    from sklearn.ensemble import IsolationForest
except ImportError:
    IsolationForest = None
from skl2onnx import to_onnx
from test_utils import dump_data_and_model, TARGET_OPSET, TARGET_OPSET_ML

try:
    from onnxruntime.capi.onnxruntime_pybind11_state import NotImplemented
except ImportError:
    NotImplemented = RuntimeError


sklv2 = ".".join(sklv.split(".")[:2])

# TreeEnsemble (ai.onnx.ml opset 5) needs onnx 1.16 and onnxruntime 1.21.
EXACT_AVAILABLE = (
    pv.Version(onnx.__version__) >= pv.Version("1.16")
    and pv.Version(ort_version.split("+")[0]) >= pv.Version("1.21")
    and TARGET_OPSET >= 21
)


class TestSklearnIsolationForest(unittest.TestCase):
    @unittest.skipIf(IsolationForest is None, reason="old scikit-learn")
    @unittest.skipIf(
        pv.Version(sklv2) < pv.Version("0.22.0"), reason="tree structure is different."
    )
    @unittest.skipIf(TARGET_OPSET < 12, reason="not available")
    def test_isolation_forest(self):
        isol = IsolationForest(n_estimators=3, random_state=0)
        data = np.array(
            [[-1.1, -1.2], [0.3, 0.2], [0.5, 0.4], [100.0, 99.0]], dtype=np.float32
        )
        model = isol.fit(data)
        model_onnx = to_onnx(
            model, data, target_opset={"": TARGET_OPSET, "ai.onnx.ml": TARGET_OPSET_ML}
        )
        self.assertIsNotNone(model_onnx)
        dump_data_and_model(data, model, model_onnx, basename="IsolationForest")

    @unittest.skipIf(IsolationForest is None, reason="old scikit-learn")
    @unittest.skipIf(
        pv.Version(sklv2) < pv.Version("0.22.0"), reason="tree structure is different."
    )
    @unittest.skipIf(TARGET_OPSET < 12, reason="not available")
    def test_isolation_forest_score_samples(self):
        isol = IsolationForest(n_estimators=3, random_state=0)
        data = np.array(
            [[-1.1, -1.2], [0.3, 0.2], [0.5, 0.4], [100.0, 99.0]], dtype=np.float32
        )
        model = isol.fit(data)
        model_onnx = to_onnx(
            model,
            data,
            options={"score_samples": True},
            target_opset={"": TARGET_OPSET, "ai.onnx.ml": TARGET_OPSET_ML},
        )
        onnx.checker.check_model(model_onnx)
        sess = InferenceSession(
            model_onnx.SerializeToString(), providers=["CPUExecutionProvider"]
        )
        names = [o.name for o in sess.get_outputs()]
        self.assertEqual(names, ["label", "scores", "score_samples"])
        got = sess.run(None, {"X": data})
        self.assertEqual(len(got), 3)
        expected_label = isol.predict(data)
        expected_decif = isol.decision_function(data)
        expected_score = isol.score_samples(data)
        assert_almost_equal(expected_label, got[0].ravel())
        assert_almost_equal(expected_decif, got[1].ravel())
        assert_almost_equal(expected_score, got[2].ravel())

    @unittest.skipIf(IsolationForest is None, reason="old scikit-learn")
    def test_isolation_forest_single_training_sample(self):
        train = np.array([[1.0, 2.0]], dtype=np.float32)
        test = np.array([[1.0, 2.0], [100.0, -50.0], [-4.0, 10.0]], dtype=np.float32)
        model = IsolationForest(n_estimators=3, random_state=0).fit(train)
        model_onnx = to_onnx(
            model,
            train,
            options={"score_samples": True},
            target_opset={"": TARGET_OPSET, "ai.onnx.ml": TARGET_OPSET_ML},
        )
        self._check_outputs(model, model_onnx, test)

    @unittest.skipIf(IsolationForest is None, reason="old scikit-learn")
    def test_isolation_forest_warm_start_single_sample(self):
        # Refitting with warm_start keeps the first tree, trained on two
        # samples, while max_samples_ becomes 1. scikit-learn then returns
        # -0.5 whatever depth the retained tree reaches.
        train = np.array([[0.0], [1.0]], dtype=np.float32)
        test = np.array([[0.0], [1.0], [0.5], [10.0]], dtype=np.float32)
        model = IsolationForest(
            n_estimators=1, max_samples=2, warm_start=True, random_state=0
        ).fit(train)
        model.set_params(n_estimators=2, max_samples=1).fit(train)
        self.assertEqual(model.max_samples_, 1)
        self.assertGreater(model.estimators_[0].tree_.node_count, 1)
        model_onnx = to_onnx(
            model,
            train,
            options={"score_samples": True},
            target_opset={"": TARGET_OPSET, "ai.onnx.ml": TARGET_OPSET_ML},
        )
        self._check_outputs(model, model_onnx, test)

    @unittest.skipIf(IsolationForest is None, reason="old scikit-learn")
    def test_isolation_forest_warm_start_more_samples(self):
        # The reverse case: the retained tree is a single leaf trained on one
        # sample, whose value is 0. Every leaf must still have a target, or
        # onnx.reference fails with a KeyError.
        train = np.array([[0.0], [1.0]], dtype=np.float32)
        test = np.array([[0.0], [1.0], [0.5], [10.0]], dtype=np.float32)
        model = IsolationForest(
            n_estimators=1, max_samples=1, warm_start=True, random_state=0
        ).fit(train)
        model.set_params(n_estimators=2, max_samples=2).fit(train)
        self.assertEqual(model.max_samples_, 2)
        self.assertEqual(model.estimators_[0].tree_.node_count, 1)
        model_onnx = to_onnx(
            model,
            train,
            options={"score_samples": True},
            target_opset={"": TARGET_OPSET, "ai.onnx.ml": TARGET_OPSET_ML},
        )
        self._check_outputs(model, model_onnx, test)
        self._check_reference_outputs(model, model_onnx, test)

    @unittest.skipIf(IsolationForest is None, reason="old scikit-learn")
    def test_isolation_forest_negative_decision_near_zero(self):
        # The decision of the shallow leaf is about -4.4e-16, an outlier for
        # scikit-learn, which only checks the sign.
        train = np.array([[0.0], [1.0], [2.0]], dtype=np.float32)
        model = IsolationForest(
            n_estimators=1, contamination=1e-15, random_state=0
        ).fit(train)
        decision = model.decision_function(train)
        self.assertTrue(np.any((decision < 0) & (decision > -1e-15)))
        model_onnx = to_onnx(
            model,
            train[:1],
            options={"score_samples": True},
            target_opset={"": TARGET_OPSET, "ai.onnx.ml": TARGET_OPSET_ML},
        )
        got = self._check_outputs(model, model_onnx, train)
        self.assertIn(-1, got[0].ravel().tolist())

    @unittest.skipIf(IsolationForest is None, reason="old scikit-learn")
    def test_isolation_forest_negative_decision_near_zero_exact_sum(self):
        # Every leaf value is 1 or 2, so the depth sum over ten trees is
        # exact in float64 and the label must follow the sign of a decision
        # of about -4.4e-16 without any tolerance.
        train = np.array([[0.0], [1.0], [1.0]], dtype=np.float32)
        model = IsolationForest(
            n_estimators=10, contamination=1e-15, random_state=0
        ).fit(train)
        decision = model.decision_function(train)
        self.assertTrue(np.any((decision < 0) & (decision > -1e-15)))
        model_onnx = to_onnx(
            model,
            train[:1],
            options={"score_samples": True},
            target_opset={"": TARGET_OPSET, "ai.onnx.ml": TARGET_OPSET_ML},
        )
        got = self._check_outputs(model, model_onnx, train)
        self.assertIn(-1, got[0].ravel().tolist())

    @unittest.skipIf(IsolationForest is None, reason="old scikit-learn")
    def test_isolation_forest_constant_training_data(self):
        # Every tree is a single leaf, so scikit-learn scores every sample
        # -0.5 and the decision is 0 up to its float64 rounding, which
        # decides the label. Any other rounding of the normalized depth
        # flips it.
        cases = [
            (dict(n_estimators=1), np.ones((3, 1))),
            (dict(n_estimators=41), np.ones((2, 1))),
            (dict(n_estimators=100), np.ones((2, 1))),
            (dict(n_estimators=3, random_state=0), np.zeros((84, 1))),
            # scikit-learn's decision is slightly negative for these.
            (dict(n_estimators=41, random_state=0), np.zeros((84, 1))),
            (dict(n_estimators=100, random_state=0), np.zeros((300, 2))),
        ]
        for dtype in (np.float32, np.float64):
            for params, train in cases:
                with self.subTest(dtype=dtype, params=params, shape=train.shape):
                    train = train.astype(dtype)
                    model = IsolationForest(**params).fit(train)
                    model_onnx = to_onnx(
                        model,
                        train[:1],
                        options={"score_samples": True},
                        target_opset={
                            "": TARGET_OPSET,
                            "ai.onnx.ml": TARGET_OPSET_ML,
                        },
                    )
                    # _check_outputs compares labels, decisions and scores.
                    got = self._check_outputs(model, model_onnx, train)
                    assert_almost_equal(got[2].ravel(), -0.5)

    @unittest.skipIf(IsolationForest is None, reason="old scikit-learn")
    def test_isolation_forest_contamination_ties(self):
        # With a numeric contamination, offset_ is a percentile of the
        # training scores, so some training samples get a decision of
        # exactly 0 and the label +1. Rounding a leaf value to float32 makes
        # that decision slightly negative and flips the label. Cover both the
        # reported one-tree reproducer and multi-tree accumulation.
        # (dtype, n_estimators, contamination, random_state, training data)
        cases = [
            (np.float64, 1, 0.5, 0, np.array([[0.0], [1.0], [2.0]])),
            (np.float32, 1, 0.5, 0, np.array([[0.0], [1.0], [2.0]])),
        ]
        for seed in [0, 8]:
            train = np.random.RandomState(seed).randn(20, 2)
            cases.append((np.float64, 1, 0.25, seed, train))
        for seed in [4, 27, 34, 51, 54]:
            train = np.random.RandomState(seed).randn(5 + seed % 30, 2)
            cases.append((np.float32, 2, 0.25, seed, train))
        # With an odd number of samples, the 50th percentile is an observed
        # training score, so at least one decision is zero. These seeds also
        # exercise accumulation orders that differ by one float64 ulp.
        for dtype in (np.float32, np.float64):
            for n_estimators, seed in ((3, 0), (10, 26), (41, 0)):
                train = np.random.RandomState(seed).randn(21, 2)
                cases.append((dtype, n_estimators, 0.5, seed, train))
        for dtype, n_estimators, contamination, seed, train in cases:
            with self.subTest(dtype=dtype, n_estimators=n_estimators, seed=seed):
                train = train.astype(dtype)
                model = IsolationForest(
                    n_estimators=n_estimators,
                    contamination=contamination,
                    random_state=seed,
                ).fit(train)
                self.assertIn(0.0, model.decision_function(train))
                model_onnx = to_onnx(
                    model,
                    train[:1],
                    options={"score_samples": True},
                    target_opset={"": TARGET_OPSET, "ai.onnx.ml": 1},
                )
                # _check_outputs requires the labels to be equal.
                got = self._check_outputs(model, model_onnx, train)
                self.assertEqual(got[1].dtype, dtype)

    @unittest.skipIf(IsolationForest is None, reason="old scikit-learn")
    @unittest.skipIf(
        pv.Version(sklv2) < pv.Version("0.22.0"), reason="tree structure is different."
    )
    @unittest.skipIf(TARGET_OPSET < 12, reason="not available")
    def test_isolation_forest_op1(self):
        # The converter only needs TreeEnsembleRegressor from ai.onnx.ml,
        # which is available since opset 1.
        isol = IsolationForest(n_estimators=3, random_state=0)
        data = np.array(
            [[-1.1, -1.2], [0.3, 0.2], [0.5, 0.4], [100.0, 99.0]], dtype=np.float32
        )
        model = isol.fit(data)
        model_onnx = to_onnx(
            model, data, target_opset={"": TARGET_OPSET, "ai.onnx.ml": 1}
        )
        self._check_outputs(model, model_onnx, data)

    @unittest.skipIf(IsolationForest is None, reason="old scikit-learn")
    def test_isolation_forest_minimum_opset(self):
        # Add and Mul need numpy-style broadcasting, available since opset 7.
        isol = IsolationForest(n_estimators=3, random_state=0)
        data = np.array(
            [[-1.1, -1.2], [0.3, 0.2], [0.5, 0.4], [100.0, 99.0]], dtype=np.float32
        )
        model = isol.fit(data)
        with self.assertRaises(RuntimeError):
            to_onnx(model, data, target_opset={"": 6, "ai.onnx.ml": 1})
        model_onnx = to_onnx(
            model,
            data,
            options={"score_samples": True},
            target_opset={"": 7, "ai.onnx.ml": 1},
        )
        self._check_outputs(model, model_onnx, data)

    def _check_outputs(self, model, model_onnx, data, decimal=5):
        sess = InferenceSession(
            model_onnx.SerializeToString(), providers=["CPUExecutionProvider"]
        )
        got = sess.run(None, {sess.get_inputs()[0].name: data})
        assert_almost_equal(model.predict(data), got[0].ravel())
        assert_almost_equal(
            model.decision_function(data), got[1].ravel(), decimal=decimal
        )
        if len(got) > 2:
            assert_almost_equal(
                model.score_samples(data), got[2].ravel(), decimal=decimal
            )
        return got

    def _check_reference_outputs(self, model, model_onnx, data, decimal=5):
        if pv.Version(onnx.__version__) < pv.Version("1.14"):
            # onnx.reference implements the ai.onnx.ml operators since 1.14.
            self.skipTest("onnx.reference cannot run TreeEnsembleRegressor")
        from onnx.reference import ReferenceEvaluator

        got = ReferenceEvaluator(model_onnx).run(None, {"X": data})
        assert_almost_equal(model.predict(data), got[0].ravel())
        assert_almost_equal(
            model.decision_function(data), got[1].ravel(), decimal=decimal
        )
        return got

    @staticmethod
    def _outlier_data(n_features=6, dtype=np.float32):
        rs = np.random.RandomState(0)
        train = rs.randn(500, n_features)
        test = np.vstack(
            [rs.randn(300, n_features), rs.uniform(-6, 6, size=(50, n_features))]
        )
        return train.astype(dtype), test.astype(dtype)

    @unittest.skipIf(IsolationForest is None, reason="old scikit-learn")
    @unittest.skipIf(
        pv.Version(sklv2) < pv.Version("0.22.0"), reason="tree structure is different."
    )
    @unittest.skipIf(TARGET_OPSET < 12, reason="not available")
    def test_isolation_forest_many_trees(self):
        # The graph must not grow with the number of trees (issue #1128).
        train, test = self._outlier_data()
        sizes = {}
        for n_estimators in [10, 300]:
            model = IsolationForest(n_estimators=n_estimators, random_state=0).fit(
                train
            )
            model_onnx = to_onnx(
                model,
                train[:1],
                options={"score_samples": True},
                target_opset={"": TARGET_OPSET, "ai.onnx.ml": TARGET_OPSET_ML},
            )
            sizes[n_estimators] = len(model_onnx.graph.node)
            got = self._check_outputs(model, model_onnx, test)
            # The test data must contain both inliers and outliers.
            self.assertEqual(set(got[0].ravel().tolist()), {-1, 1})
        self.assertEqual(sizes[10], sizes[300])

    @unittest.skipIf(IsolationForest is None, reason="old scikit-learn")
    @unittest.skipIf(
        pv.Version(sklv2) < pv.Version("0.22.0"), reason="tree structure is different."
    )
    @unittest.skipIf(TARGET_OPSET < 12, reason="not available")
    def test_isolation_forest_max_features(self):
        # Each tree uses a subset of the features.
        train, test = self._outlier_data()
        for max_features in [0.5, 2]:
            model = IsolationForest(
                n_estimators=50, max_features=max_features, random_state=0
            ).fit(train)
            model_onnx = to_onnx(
                model,
                train[:1],
                options={"score_samples": True},
                target_opset={"": TARGET_OPSET, "ai.onnx.ml": TARGET_OPSET_ML},
            )
            self._check_outputs(model, model_onnx, test)

    @unittest.skipIf(IsolationForest is None, reason="old scikit-learn")
    @unittest.skipIf(
        pv.Version(sklv2) < pv.Version("0.22.0"), reason="tree structure is different."
    )
    @unittest.skipIf(TARGET_OPSET < 12, reason="not available")
    def test_isolation_forest_double(self):
        train, test = self._outlier_data(dtype=np.float64)
        model = IsolationForest(n_estimators=50, random_state=0).fit(train)
        model_onnx = to_onnx(
            model,
            train[:1],
            options={"score_samples": True},
            target_opset={"": TARGET_OPSET, "ai.onnx.ml": TARGET_OPSET_ML},
        )
        got = self._check_outputs(model, model_onnx, test)
        self.assertEqual(got[1].dtype, np.float64)
        self.assertEqual(got[2].dtype, np.float64)

    @unittest.skipIf(IsolationForest is None, reason="old scikit-learn")
    @unittest.skipIf(
        pv.Version(sklv2) < pv.Version("0.22.0"), reason="tree structure is different."
    )
    @unittest.skipIf(TARGET_OPSET < 12, reason="not available")
    def test_isolation_forest_int64(self):
        rs = np.random.RandomState(0)
        train = rs.randint(0, 10, size=(300, 4)).astype(np.int64)
        test = np.vstack([train[:50], rs.randint(30, 60, size=(10, 4))]).astype(
            np.int64
        )
        model = IsolationForest(n_estimators=20, random_state=0).fit(train)
        model_onnx = to_onnx(
            model,
            train[:1],
            target_opset={"": TARGET_OPSET, "ai.onnx.ml": TARGET_OPSET_ML},
        )
        self._check_outputs(model, model_onnx, test)

    @unittest.skipIf(IsolationForest is None, reason="old scikit-learn")
    @unittest.skipIf(
        pv.Version(sklv2) < pv.Version("0.22.0"), reason="tree structure is different."
    )
    @unittest.skipIf(TARGET_OPSET < 12, reason="not available")
    def test_isolation_forest_rnd(self):
        isol = IsolationForest(n_estimators=2, random_state=0)
        rs = np.random.RandomState(0)
        data = rs.randn(100, 4).astype(np.float32)
        data[-1, 2:] = 99.0
        data[-2, :2] = -99.0
        model = isol.fit(data)
        model_onnx = to_onnx(
            model, data, target_opset={"": TARGET_OPSET, "ai.onnx.ml": TARGET_OPSET_ML}
        )
        self.assertIsNotNone(model_onnx)
        dump_data_and_model(data, model, model_onnx, basename="IsolationForestRnd")

    @unittest.skipIf(IsolationForest is None, reason="old scikit-learn")
    def test_isolation_forest_default_ml_opset(self):
        # The exact path is only used when ai.onnx.ml opset 5 is requested,
        # so the default model still runs on onnxruntime < 1.21.
        train, _ = self._outlier_data()
        model = IsolationForest(n_estimators=5, random_state=0).fit(train)
        for target_opset in [TARGET_OPSET, {"": TARGET_OPSET}]:
            model_onnx = to_onnx(model, train[:1], target_opset=target_opset)
            ml_ops = {n.op_type for n in model_onnx.graph.node if n.domain}
            self.assertEqual(ml_ops, {"TreeEnsembleRegressor"})

    @unittest.skipIf(IsolationForest is None, reason="old scikit-learn")
    @unittest.skipIf(not EXACT_AVAILABLE, reason="TreeEnsemble not available")
    def test_isolation_forest_exact(self):
        train, test = self._outlier_data()
        cases = {
            "many trees": (IsolationForest(n_estimators=100, random_state=0), train),
            "max_features": (
                IsolationForest(n_estimators=20, max_features=0.5, random_state=0),
                train,
            ),
            "double": (
                IsolationForest(n_estimators=20, random_state=0),
                train.astype(np.float64),
            ),
            "contamination": (
                IsolationForest(n_estimators=20, contamination=0.1, random_state=0),
                train,
            ),
        }
        for name, (model, data) in cases.items():
            with self.subTest(case=name):
                model.fit(data)
                model_onnx = to_onnx(
                    model,
                    data[:1],
                    options={"score_samples": True},
                    target_opset={"": TARGET_OPSET, "ai.onnx.ml": 5},
                )
                ml_ops = {n.op_type for n in model_onnx.graph.node if n.domain}
                self.assertEqual(ml_ops, {"TreeEnsemble"})
                self._check_outputs(model, model_onnx, test.astype(data.dtype))
                self._check_outputs(model, model_onnx, data)

    @unittest.skipIf(IsolationForest is None, reason="old scikit-learn")
    @unittest.skipIf(not EXACT_AVAILABLE, reason="TreeEnsemble not available")
    def test_isolation_forest_exact_negative_decision_near_zero(self):
        # With three trees whose sums are not exact in float64, the smallest
        # sample has a decision of about -1e-16. The default path labels it
        # an inlier because of its tolerance, the exact path adds the trees
        # as scikit-learn does and labels it an outlier.
        train = np.array([[0.4], [-0.3], [2.4], [-0.3], [0.1], [1.6]], dtype=np.float32)
        model = IsolationForest(
            n_estimators=3, contamination=1e-15, random_state=5
        ).fit(train)
        decision = model.decision_function(train)
        self.assertTrue(np.any((decision < 0) & (decision > -1e-15)))
        model_onnx = to_onnx(
            model,
            train[:1],
            options={"score_samples": True},
            target_opset={"": TARGET_OPSET, "ai.onnx.ml": 5},
        )
        self._check_outputs(model, model_onnx, train)
        self._check_reference_outputs(model, model_onnx, train)

    @unittest.skipIf(IsolationForest is None, reason="old scikit-learn")
    @unittest.skipIf(not EXACT_AVAILABLE, reason="TreeEnsemble not available")
    def test_isolation_forest_exact_single_leaf_trees(self):
        # Warm start keeps a tree made of a single leaf, a TreeEnsemble node
        # whose two branches reach the same leaf.
        train = np.array([[0.0], [1.0]], dtype=np.float32)
        test = np.array([[0.0], [1.0], [0.5], [10.0]], dtype=np.float32)
        model = IsolationForest(
            n_estimators=1, max_samples=1, warm_start=True, random_state=0
        ).fit(train)
        model.set_params(n_estimators=2, max_samples=2).fit(train)
        self.assertEqual(model.estimators_[0].tree_.node_count, 1)
        model_onnx = to_onnx(
            model,
            train,
            options={"score_samples": True},
            target_opset={"": TARGET_OPSET, "ai.onnx.ml": 5},
        )
        self._check_outputs(model, model_onnx, test)
        self._check_reference_outputs(model, model_onnx, test)

    def test_isolation_forest_tree_ensemble_5_not_imported(self):
        # onnx < 1.16 has no TreeEnsemble class: importing the converter
        # module must not require it.
        import skl2onnx.operator_converters.isolation_forest as module

        self.assertFalse(hasattr(module, "OnnxTreeEnsemble_5"))

    @unittest.skipIf(IsolationForest is None, reason="old scikit-learn")
    @unittest.skipIf(not EXACT_AVAILABLE, reason="TreeEnsemble not available")
    def test_isolation_forest_exact_with_deprecated_tree_ops(self):
        # ai.onnx.ml opset 5 deprecates TreeEnsembleRegressor, still used by
        # RandomTreesEmbedding: the exact path cannot share a model with it.
        from sklearn.ensemble import RandomTreesEmbedding
        from sklearn.pipeline import make_pipeline

        train, _ = self._outlier_data()
        pipe = make_pipeline(
            RandomTreesEmbedding(n_estimators=3, sparse_output=False, random_state=0),
            IsolationForest(n_estimators=4, random_state=0),
        ).fit(train)
        with self.assertRaisesRegex(RuntimeError, "deprecated in that opset"):
            to_onnx(pipe, train[:1], target_opset={"": TARGET_OPSET, "ai.onnx.ml": 5})
        model_onnx = to_onnx(
            pipe, train[:1], target_opset={"": TARGET_OPSET, "ai.onnx.ml": 3}
        )
        onnx.checker.check_model(model_onnx)


if __name__ == "__main__":
    logging.getLogger("skl2onnx").setLevel(logging.ERROR)
    unittest.main()
