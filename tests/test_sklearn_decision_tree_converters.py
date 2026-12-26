# SPDX-License-Identifier: Apache-2.0


import itertools
import unittest
import packaging.version as pv
import numpy as np
from numpy.testing import assert_almost_equal
from pandas import DataFrame
import sklearn
from sklearn.tree import (
    DecisionTreeClassifier,
    DecisionTreeRegressor,
    ExtraTreeClassifier,
    ExtraTreeRegressor,
)
from sklearn.ensemble import (
    AdaBoostClassifier,
    ExtraTreesClassifier,
    RandomForestClassifier,
)
from sklearn.datasets import make_classification, make_regression
from skl2onnx.common.data_types import (
    BooleanTensorType,
    FloatTensorType,
    Int64TensorType,
)
from skl2onnx import convert_sklearn, to_onnx
from onnxruntime import __version__ as ort_version
from test_utils import (
    binary_array_to_string,
    dump_one_class_classification,
    dump_binary_classification,
    dump_data_and_model,
    dump_multiple_classification,
    dump_multiple_regression,
    dump_single_regression,
    fit_classification_model,
    fit_multilabel_classification_model,
    fit_regression_model,
    path_to_leaf,
    TARGET_OPSET,
    InferenceSessionEx as InferenceSession,
)

ort_version = ort_version.split("+")[0]


def _sklearn_version():
    # Remove development version 0.22.dev0 becomes 0.22.
    v = ".".join(sklearn.__version__.split(".")[:2])
    return pv.Version(v)


# The "best" splitter used by decision trees learned to route NaN at fit time
# in scikit-learn 1.3. Fitting on data holding NaN raises ValueError before it.
_NAN_BEST_SPLITTER = _sklearn_version() >= pv.Version("1.3")


class TestSklearnDecisionTreeModels(unittest.TestCase):
    def test_multioutput_float32_threshold(self):
        upper = np.float32(4)
        lower = np.nextafter(upper, np.float32(0))
        X = np.array([[lower], [upper]], dtype=np.float32)
        y = np.array([[0, 1], [1, 0]])
        for classifier in (
            DecisionTreeClassifier(max_depth=1, random_state=0),
            RandomForestClassifier(
                n_estimators=2, bootstrap=False, max_depth=1, random_state=0
            ),
        ):
            with self.subTest(classifier=type(classifier).__name__):
                model = classifier.fit(X, y)
                graph = convert_sklearn(
                    model,
                    initial_types=[("input", FloatTensorType([None, 1]))],
                    target_opset=TARGET_OPSET,
                    options={"zipmap": False},
                )
                session = InferenceSession(
                    graph.SerializeToString(), providers=["CPUExecutionProvider"]
                )
                labels, probabilities = session.run(None, {"input": X})
                np.testing.assert_array_equal(model.predict(X), y)
                np.testing.assert_array_equal(labels, y)
                np.testing.assert_allclose(
                    probabilities, np.stack(model.predict_proba(X))
                )

    @unittest.skipIf(
        pv.Version(ort_version) <= pv.Version("0.3.0"),
        reason="No suitable kernel definition found for op Cast(9) (node Cast)",
    )
    def test_decisiontree_classifier1(self):
        model = DecisionTreeClassifier(max_depth=2)
        X, y = make_classification(10, n_features=4, random_state=42)
        X = X[:, :2]
        model.fit(X, y)
        initial_types = [("input", FloatTensorType((None, X.shape[1])))]
        model_onnx = convert_sklearn(
            model, initial_types=initial_types, target_opset=TARGET_OPSET
        )
        sess = InferenceSession(
            model_onnx.SerializeToString(), providers=["CPUExecutionProvider"]
        )
        res = sess.run(None, {"input": X.astype(np.float32)})
        pred = model.predict_proba(X)
        if res[1][0][0] != pred[0, 0]:
            raise AssertionError("{}\n--\n{}".format(pred, DataFrame(res[1])))

    def test_decisiontree_regressor0(self):
        model = DecisionTreeRegressor(max_depth=2)
        X, y = make_classification(10, n_features=4, random_state=42)
        X = X[:, :2]
        model.fit(X, y)
        initial_types = [("input", FloatTensorType((None, X.shape[1])))]
        model_onnx = convert_sklearn(
            model, initial_types=initial_types, target_opset=TARGET_OPSET
        )
        sess = InferenceSession(
            model_onnx.SerializeToString(), providers=["CPUExecutionProvider"]
        )
        res = sess.run(None, {"input": X.astype(np.float32)})
        pred = model.predict(X)
        if res[0][0, 0] != pred[0]:
            raise AssertionError("{}\n--\n{}".format(pred, DataFrame(res[1])))

    @unittest.skipIf(TARGET_OPSET < 12, reason="LabelEncoder")
    def test_decisiontree_regressor_decision_path(self):
        model = DecisionTreeRegressor(max_depth=2)
        X, y = make_classification(10, n_features=4, random_state=42)
        X = X[:, :2]
        model.fit(X, y)
        initial_types = [("input", FloatTensorType((None, X.shape[1])))]
        model_onnx = convert_sklearn(
            model,
            initial_types=initial_types,
            options={id(model): {"decision_path": True}},
            target_opset=TARGET_OPSET,
        )
        sess = InferenceSession(
            model_onnx.SerializeToString(), providers=["CPUExecutionProvider"]
        )
        res = sess.run(None, {"input": X.astype(np.float32)})
        pred = model.predict(X)
        assert_almost_equal(pred, res[0].ravel())
        dec = model.decision_path(X)
        exp = binary_array_to_string(dec.todense())
        assert exp == res[1].ravel().tolist()

    @unittest.skipIf(TARGET_OPSET < 12, reason="LabelEncoder")
    def test_decisiontree_regressor_decision_leaf(self):
        model = DecisionTreeRegressor(max_depth=2)
        X, y = make_classification(10, n_features=4, random_state=42)
        X = X[:, :2]
        model.fit(X, y)
        initial_types = [("input", FloatTensorType((None, X.shape[1])))]
        model_onnx = convert_sklearn(
            model,
            initial_types=initial_types,
            options={id(model): {"decision_leaf": True}},
            target_opset=TARGET_OPSET,
        )
        sess = InferenceSession(
            model_onnx.SerializeToString(), providers=["CPUExecutionProvider"]
        )
        res = sess.run(None, {"input": X.astype(np.float32)})
        pred = model.predict(X)
        assert_almost_equal(pred, res[0].ravel())
        dec = model.decision_path(X)
        exp = path_to_leaf(model.tree_, dec.todense())
        assert exp.tolist() == res[1].ravel().tolist()

    @unittest.skipIf(TARGET_OPSET < 12, reason="LabelEncoder")
    def test_decisiontree_regressor_decision_path_leaf(self):
        model = DecisionTreeRegressor(max_depth=2)
        X, y = make_classification(10, n_features=4, random_state=42)
        X = X[:, :2]
        model.fit(X, y)
        initial_types = [("input", FloatTensorType((None, X.shape[1])))]
        model_onnx = convert_sklearn(
            model,
            initial_types=initial_types,
            options={id(model): {"decision_leaf": True, "decision_path": True}},
            target_opset=TARGET_OPSET,
        )
        sess = InferenceSession(
            model_onnx.SerializeToString(), providers=["CPUExecutionProvider"]
        )
        res = sess.run(None, {"input": X.astype(np.float32)})
        pred = model.predict(X)
        assert_almost_equal(pred, res[0].ravel())
        dec = model.decision_path(X)
        exp_leaf = path_to_leaf(model.tree_, dec.todense())
        exp_path = binary_array_to_string(dec.todense())
        assert exp_path == res[1].ravel().tolist()
        assert exp_leaf.tolist() == res[2].ravel().tolist()

    @unittest.skipIf(TARGET_OPSET < 12, reason="LabelEncoder")
    def test_decisiontree_classifier_decision_path(self):
        model = DecisionTreeClassifier(max_depth=2)
        X, y = make_classification(10, n_features=4, random_state=42)
        X = X[:, :2]
        model.fit(X, y)
        initial_types = [("input", FloatTensorType((None, X.shape[1])))]
        model_onnx = convert_sklearn(
            model,
            initial_types=initial_types,
            options={id(model): {"decision_path": True, "zipmap": False}},
            target_opset=TARGET_OPSET,
        )
        sess = InferenceSession(
            model_onnx.SerializeToString(), providers=["CPUExecutionProvider"]
        )
        res = sess.run(None, {"input": X.astype(np.float32)})
        pred = model.predict(X)
        assert_almost_equal(pred, res[0].ravel())
        prob = model.predict_proba(X)
        assert_almost_equal(prob, res[1])
        dec = model.decision_path(X)
        exp = binary_array_to_string(dec.todense())
        assert exp == res[2].ravel().tolist()

    @unittest.skipIf(TARGET_OPSET < 12, reason="LabelEncoder")
    def test_decisiontree_classifier_decision_leaf(self):
        model = DecisionTreeClassifier(max_depth=2)
        X, y = make_classification(10, n_features=4, random_state=42)
        X = X[:, :2]
        model.fit(X, y)
        initial_types = [("input", FloatTensorType((None, X.shape[1])))]
        model_onnx = convert_sklearn(
            model,
            initial_types=initial_types,
            options={id(model): {"decision_leaf": True, "zipmap": False}},
            target_opset=TARGET_OPSET,
        )
        sess = InferenceSession(
            model_onnx.SerializeToString(), providers=["CPUExecutionProvider"]
        )
        res = sess.run(None, {"input": X.astype(np.float32)})
        pred = model.predict(X)
        assert_almost_equal(pred, res[0].ravel())
        prob = model.predict_proba(X)
        assert_almost_equal(prob, res[1])
        dec = model.decision_path(X)
        exp = path_to_leaf(model.tree_, dec.todense())
        assert exp.tolist() == res[2].ravel().tolist()

    @unittest.skipIf(TARGET_OPSET < 12, reason="LabelEncoder")
    def test_decisiontree_classifier_decision_path_leaf(self):
        model = DecisionTreeClassifier(max_depth=2)
        X, y = make_classification(10, n_features=4, random_state=42)
        X = X[:, :2]
        model.fit(X, y)
        initial_types = [("input", FloatTensorType((None, X.shape[1])))]
        model_onnx = convert_sklearn(
            model,
            initial_types=initial_types,
            options={
                id(model): {
                    "decision_leaf": True,
                    "decision_path": True,
                    "zipmap": False,
                }
            },
            target_opset=TARGET_OPSET,
        )
        sess = InferenceSession(
            model_onnx.SerializeToString(), providers=["CPUExecutionProvider"]
        )
        res = sess.run(None, {"input": X.astype(np.float32)})
        pred = model.predict(X)
        assert_almost_equal(pred, res[0].ravel())
        prob = model.predict_proba(X)
        assert_almost_equal(prob, res[1])

        dec = model.decision_path(X)

        exp_path = binary_array_to_string(dec.todense())
        exp_leaf = path_to_leaf(model.tree_, dec.todense())
        assert exp_path == res[2].ravel().tolist()
        assert exp_leaf.tolist() == res[3].ravel().tolist()

    def test_decision_tree_classifier(self):
        model = DecisionTreeClassifier()
        dump_one_class_classification(model)
        dump_binary_classification(model)
        dump_multiple_classification(model)
        dump_multiple_classification(model, label_uint8=True)
        dump_multiple_classification(model, label_string=True)

    def test_extra_tree_classifier(self):
        model = ExtraTreeClassifier()
        dump_one_class_classification(model)
        dump_binary_classification(model)
        dump_multiple_classification(model)

    def test_decision_tree_regressor(self):
        model = DecisionTreeRegressor()
        dump_single_regression(model)
        dump_multiple_regression(model)

    def test_extra_tree_regressor(self):
        model = ExtraTreeRegressor()
        dump_single_regression(model)
        dump_multiple_regression(model)

    def test_decision_tree_regressor_int(self):
        model, X = fit_regression_model(
            DecisionTreeRegressor(random_state=42), is_int=True
        )
        model_onnx = convert_sklearn(
            model,
            "decision tree regression",
            [("input", Int64TensorType([None, X.shape[1]]))],
            target_opset=TARGET_OPSET,
        )
        self.assertIsNotNone(model_onnx)
        dump_data_and_model(
            X, model, model_onnx, basename="SklearnDecisionTreeRegressionInt"
        )

    def test_model_multi_class_nocl(self):
        model, X = fit_classification_model(
            DecisionTreeClassifier(), 4, label_string=True
        )
        model_onnx = convert_sklearn(
            model,
            "multi-class nocl",
            [("input", FloatTensorType([None, X.shape[1]]))],
            options={id(model): {"nocl": True}},
            target_opset=TARGET_OPSET,
        )
        self.assertIsNotNone(model_onnx)
        sonx = str(model_onnx)
        assert "classlabels_strings" not in sonx
        assert "cl0" not in sonx
        dump_data_and_model(
            X, model, model_onnx, classes=model.classes_, basename="SklearnDTMultiNoCl"
        )

    def test_model_decision_tree_classifier_multilabel(self):
        model, X_test = fit_multilabel_classification_model(
            DecisionTreeClassifier(random_state=42)
        )
        options = {id(model): {"zipmap": False}}
        model_onnx = convert_sklearn(
            model,
            "scikit-learn DecisionTreeClassifier",
            [("input", FloatTensorType([None, X_test.shape[1]]))],
            options=options,
            target_opset=TARGET_OPSET,
        )
        self.assertTrue(model_onnx is not None)
        assert "zipmap" not in str(model_onnx).lower()
        dump_data_and_model(
            X_test,
            model,
            model_onnx,
            basename="SklearnDecisionTreeClassifierMultiLabel-Out0",
        )

    def test_model_extra_tree_classifier_multilabel(self):
        model, X_test = fit_multilabel_classification_model(
            ExtraTreeClassifier(random_state=42)
        )
        options = {id(model): {"zipmap": False}}
        model_onnx = convert_sklearn(
            model,
            "scikit-learn ExtraTreeClassifier",
            [("input", FloatTensorType([None, X_test.shape[1]]))],
            options=options,
            target_opset=TARGET_OPSET,
        )
        self.assertTrue(model_onnx is not None)
        assert "zipmap" not in str(model_onnx).lower()
        dump_data_and_model(
            X_test,
            model,
            model_onnx,
            basename="SklearnExtraTreeClassifierMultiLabel-Out0",
        )

    def test_decision_tree_regressor_bool(self):
        model, X = fit_regression_model(
            DecisionTreeRegressor(random_state=42), is_bool=True
        )
        model_onnx = convert_sklearn(
            model,
            "decision tree regressor",
            [("input", BooleanTensorType([None, X.shape[1]]))],
            target_opset=TARGET_OPSET,
        )
        self.assertIsNotNone(model_onnx)
        dump_data_and_model(
            X, model, model_onnx, basename="SklearnDecisionTreeRegressionBool-Dec4"
        )

    def test_extra_tree_regressor_bool(self):
        model, X = fit_regression_model(
            ExtraTreeRegressor(random_state=42), is_bool=True
        )
        model_onnx = convert_sklearn(
            model,
            "extra tree regressor",
            [("input", BooleanTensorType([None, X.shape[1]]))],
            target_opset=TARGET_OPSET,
        )
        self.assertIsNotNone(model_onnx)
        dump_data_and_model(
            X, model, model_onnx, basename="SklearnExtraTreeRegressionBool-Dec4"
        )

    def test_decision_tree_multioutput_probabilities(self):
        X = np.arange(6, dtype=np.float32).reshape(-1, 1)
        y = np.array([[0, 0], [0, 1], [1, 1], [1, 1], [1, 1], [1, 0]])
        weights = np.array([1, 2, 1, 3, 1, 2])
        model = DecisionTreeClassifier(max_depth=1, random_state=0).fit(
            X, y, sample_weight=weights
        )
        model_onnx = convert_sklearn(
            model,
            initial_types=[("X", FloatTensorType([None, 1]))],
            target_opset=TARGET_OPSET,
            options={"zipmap": False},
        )
        session = InferenceSession(
            model_onnx.SerializeToString(), providers=["CPUExecutionProvider"]
        )
        labels, probabilities = session.run(None, {"X": X})
        np.testing.assert_array_equal(labels, model.predict(X))
        expected = model.predict_proba(X)
        self.assertTrue(np.any((expected[1] > 0) & (expected[1] < 1)))
        np.testing.assert_allclose(probabilities, np.stack(expected))

    @unittest.skipIf(
        not _NAN_BEST_SPLITTER,
        reason="scikit-learn < 1.3 does not accept NaN in DecisionTree",
    )
    def test_decision_tree_multioutput_nan(self):
        X = np.array([[0], [1], [2], [3], [np.nan], [np.nan]], dtype=np.float32)
        y = np.array([[0, 1], [0, 1], [1, 0], [1, 0], [0, 1], [0, 1]])
        model = DecisionTreeClassifier(max_depth=1, random_state=0).fit(X, y)
        self.assertEqual(model.tree_.missing_go_to_left[0], 1)
        model_onnx = convert_sklearn(
            model,
            initial_types=[("X", FloatTensorType([None, 1]))],
            target_opset=TARGET_OPSET,
            options={"zipmap": False},
        )
        inputs = np.array([[np.nan], [0], [3]], dtype=np.float32)
        session = InferenceSession(
            model_onnx.SerializeToString(), providers=["CPUExecutionProvider"]
        )
        labels, probabilities = session.run(None, {"X": inputs})
        np.testing.assert_array_equal(labels, model.predict(inputs))
        np.testing.assert_allclose(probabilities, np.stack(model.predict_proba(inputs)))

    @unittest.skipIf(
        not _NAN_BEST_SPLITTER,
        reason="scikit-learn < 1.3 does not accept NaN in DecisionTree",
    )
    def test_decision_tree_classifier_nan(self):
        rng = np.random.RandomState(12345)
        X, y = make_classification(
            n_features=10, n_samples=1000, n_informative=4, random_state=42
        )
        rows = rng.randint(0, X.shape[0] - 1, X.shape[0] // 3)
        cols = rng.randint(0, X.shape[1] - 1, X.shape[0] // 3)
        X[rows, cols] = np.nan
        X = X.astype(np.float32)

        model = DecisionTreeClassifier(max_depth=5, random_state=42)
        model.fit(X, y)
        self.assertTrue(np.asarray(model.tree_.missing_go_to_left).any())

        model_onnx = convert_sklearn(
            model,
            "decision tree classifier",
            [("input", FloatTensorType([None, X.shape[1]]))],
            target_opset=TARGET_OPSET,
            options={"zipmap": False},
        )
        self.assertIsNotNone(model_onnx)
        dump_data_and_model(
            X, model, model_onnx, basename="SklearnDecisionTreeClassifierNan"
        )

    @unittest.skipIf(
        not _NAN_BEST_SPLITTER,
        reason="scikit-learn < 1.3 does not accept NaN in DecisionTree",
    )
    def test_decision_tree_regressor_nan(self):
        rng = np.random.RandomState(12345)
        X, y = make_regression(n_features=10, n_samples=1000, random_state=42)
        rows = rng.randint(0, X.shape[0] - 1, X.shape[0] // 3)
        cols = rng.randint(0, X.shape[1] - 1, X.shape[0] // 3)
        X[rows, cols] = np.nan
        X = X.astype(np.float32)
        y = y.astype(np.float32)

        model = DecisionTreeRegressor(max_depth=5, random_state=42)
        model.fit(X, y)
        self.assertTrue(np.asarray(model.tree_.missing_go_to_left).any())

        model_onnx = convert_sklearn(
            model,
            "decision tree regressor",
            [("input", FloatTensorType([None, X.shape[1]]))],
            target_opset=TARGET_OPSET,
        )
        self.assertIsNotNone(model_onnx)
        dump_data_and_model(
            X, model, model_onnx, basename="SklearnDecisionTreeRegressorNan-Dec4"
        )

    def _run_single_class(self, model, label, X, **options):
        model.fit(X, np.full(len(X), label))
        onx = to_onnx(
            model, X[:1], options={id(model): options}, target_opset=TARGET_OPSET
        )
        if isinstance(label, str):
            # Avoid an onnxruntime abort for one string class (onnxruntime#34803).
            self.assertNotIn(
                "TreeEnsembleClassifier", [node.op_type for node in onx.graph.node]
            )
        session = InferenceSession(
            onx.SerializeToString(), providers=["CPUExecutionProvider"]
        )
        return session.run(None, {"X": X[:7]})

    def test_single_class(self):
        models = [
            DecisionTreeClassifier(random_state=0),
            ExtraTreeClassifier(random_state=0),
            RandomForestClassifier(n_estimators=3, random_state=0),
            ExtraTreesClassifier(n_estimators=3, random_state=0),
            AdaBoostClassifier(random_state=0),
        ]
        data = np.random.default_rng(21).normal(size=(50, 5))
        for model, label, dtype in itertools.product(
            models, (7, "হ্যাঁ"), (np.float32, np.float64)
        ):
            with self.subTest(
                model=type(model).__name__, label=label, dtype=dtype.__name__
            ):
                X = data.astype(dtype)
                labels, probabilities = self._run_single_class(
                    model, label, X, zipmap=False
                )
                np.testing.assert_array_equal(labels, model.predict(X[:7]))
                np.testing.assert_array_equal(probabilities, model.predict_proba(X[:7]))
                self.assertEqual(
                    probabilities.dtype,
                    np.float32 if isinstance(model, RandomForestClassifier) else dtype,
                )

    def test_single_class_options(self):
        X = np.arange(20, dtype=np.float32).reshape(-1, 2)
        tree = DecisionTreeClassifier(random_state=0)
        labels, probabilities = self._run_single_class(tree, "হ্যাঁ", X)
        self.assertEqual(labels.tolist(), ["হ্যাঁ"] * 7)
        self.assertEqual(probabilities, [{"হ্যাঁ": 1.0}] * 7)

        labels, _ = self._run_single_class(tree, "হ্যাঁ", X, nocl=True, zipmap=False)
        np.testing.assert_array_equal(labels, np.zeros(7, dtype=np.int64))

        boost = AdaBoostClassifier(random_state=0)
        _, scores = self._run_single_class(boost, 7, X, raw_scores=True, zipmap=False)
        np.testing.assert_array_equal(scores, boost.decision_function(X[:7]))

    @unittest.skipIf(TARGET_OPSET < 12, reason="LabelEncoder")
    def test_single_class_forest_paths(self):
        X = np.arange(20, dtype=np.float32).reshape(-1, 2)
        forest = RandomForestClassifier(n_estimators=3, random_state=0)
        labels, _, paths, leaves = self._run_single_class(
            forest, 7, X, decision_path=True, decision_leaf=True, zipmap=False
        )
        np.testing.assert_array_equal(labels, forest.predict(X[:7]))
        self.assertEqual(paths.tolist(), [["1"] * 3] * 7)
        np.testing.assert_array_equal(leaves, forest.apply(X[:7]))


if __name__ == "__main__":
    unittest.main()
