# SPDX-License-Identifier: Apache-2.0


import unittest
import packaging.version as pv
import numpy as np
from numpy.testing import assert_almost_equal, assert_array_equal
from onnx.reference import ReferenceEvaluator
from pandas import DataFrame
import sklearn
from sklearn.tree import (
    DecisionTreeClassifier,
    DecisionTreeRegressor,
    ExtraTreeClassifier,
    ExtraTreeRegressor,
)
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.datasets import make_classification, make_regression
from skl2onnx.common.data_types import (
    BooleanTensorType,
    DoubleTensorType,
    FloatTensorType,
    Int64TensorType,
)
from skl2onnx import convert_sklearn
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


@unittest.skipIf(
    _sklearn_version() < pv.Version("1.10"),
    reason="categorical_features was added in scikit-learn 1.10",
)
class TestSklearnTreeCategoricalFeatures(unittest.TestCase):
    # Not consecutive, one of them above 32 and one negative.
    categories = np.array([-3, 2, 3, 7, 10, 40, 41, 100])

    def _data(self, dtype, missing):
        rng = np.random.default_rng(0)
        codes = rng.integers(0, len(self.categories), size=(400, 2))
        effect = np.array([0, 5, -3, 4, -1, 2, -4, 1])
        number = rng.normal(size=400)
        y = effect[codes[:, 0]] - effect[codes[:, 1]] + number
        X = np.column_stack(
            [self.categories[codes[:, 0]], number, self.categories[codes[:, 1]]]
        ).astype(dtype)
        if missing:
            X[::7, 0] = np.nan
        # 5 is not a known category.
        X_test = np.vstack([X, [[5, 0, 2], [2, 0, 5], [np.nan, 0, np.nan]]])
        return X, y, X_test.astype(dtype)

    def _models(self):
        kwargs = dict(categorical_features=[0, 2], max_depth=6, random_state=0)
        return [
            DecisionTreeClassifier(**kwargs),
            DecisionTreeRegressor(**kwargs),
            ExtraTreeClassifier(**kwargs),
            ExtraTreeRegressor(**kwargs),
            RandomForestClassifier(n_estimators=5, **kwargs),
            RandomForestRegressor(n_estimators=5, **kwargs),
            ExtraTreesClassifier(n_estimators=5, **kwargs),
            ExtraTreesRegressor(n_estimators=5, **kwargs),
        ]

    def _run(self, model, X, tensor_type=FloatTensorType, reference=False, **options):
        is_classifier = hasattr(model, "classes_")
        if is_classifier:
            options["zipmap"] = False
        onx = convert_sklearn(
            model,
            initial_types=[("X", tensor_type([None, X.shape[1]]))],
            options={id(model): options} if options else None,
            target_opset=TARGET_OPSET,
        )
        if reference:
            return ReferenceEvaluator(onx).run(None, {"X": X})
        sess = InferenceSession(
            onx.SerializeToString(), providers=["CPUExecutionProvider"]
        )
        return sess.run(None, {"X": X})

    def _check_categorical_splits(self, models, dtype, tensor_type):
        for missing in (False, True):
            X, y, X_test = self._data(dtype, missing)
            for model in models:
                with self.subTest(model=type(model).__name__, missing=missing):
                    is_classifier = "Classifier" in type(model).__name__
                    model.fit(X, y > 0 if is_classifier else y)
                    got = self._run(model, X_test, tensor_type)
                    if is_classifier:
                        expected = model.predict_proba(X_test)
                        assert_almost_equal(expected, got[1], decimal=5)
                    else:
                        expected = model.predict(X_test)
                        assert_almost_equal(expected, got[0].ravel(), decimal=4)

    def test_categorical_splits_float(self):
        self._check_categorical_splits(self._models(), np.float32, FloatTensorType)

    def test_categorical_splits_double(self):
        # The other models return float probabilities or predictions declared as
        # double, with or without categorical features.
        model = RandomForestClassifier(
            n_estimators=5, categorical_features=[0, 2], max_depth=6, random_state=0
        )
        self._check_categorical_splits([model], np.float64, DoubleTensorType)

    def test_categorical_splits_deep_tree(self):
        # onnxruntime 1.23 never loads this model if the nodes looking for the
        # categories of a split are consecutive BRANCH_EQ.
        rng = np.random.default_rng(0)
        X = rng.integers(1, 25, size=(3000, 3)).astype(np.float32)
        y = rng.normal(size=3000)
        model = DecisionTreeRegressor(categorical_features=[0, 1, 2], random_state=0)
        model.fit(X, y)
        got = self._run(model, X)
        assert_almost_equal(model.predict(X), got[0].ravel(), decimal=5)

    def test_categorical_splits_default_forests(self):
        # Splits of the same feature follow each other and many leaves are equal:
        # onnxruntime must not merge a split with the next one.
        rng = np.random.default_rng(0)
        X = np.column_stack([rng.integers(1, 9, 800), rng.integers(1, 7, 800)])
        y = X[:, 0] * X[:, 1] % 3
        X = X.astype(np.float32)
        for model in (
            ExtraTreesClassifier(categorical_features=[0, 1], random_state=0),
            RandomForestRegressor(categorical_features=[0, 1], random_state=0),
        ):
            with self.subTest(model=type(model).__name__):
                got = self._run(model.fit(X, y), X)
                if hasattr(model, "classes_"):
                    assert_almost_equal(model.predict_proba(X), got[1], decimal=5)
                else:
                    assert_almost_equal(model.predict(X), got[0].ravel(), decimal=5)

    def test_categorical_splits_reference_evaluator(self):
        # onnxruntime accepts a NaN for BRANCH_NEQ, the ONNX specifications only do
        # if nodes_missing_value_tracks_true is 1.
        X, y, X_test = self._data(np.float32, True)
        model = DecisionTreeRegressor(categorical_features=[0, 2], random_state=0)
        model.fit(X, y)
        got = self._run(model, X_test, reference=True)
        assert_almost_equal(model.predict(X_test), got[0].ravel(), decimal=4)

    def test_categorical_splits_decision_leaf_and_path(self):
        X, y, X_test = self._data(np.float32, True)
        model = DecisionTreeRegressor(
            categorical_features=[0, 2], max_depth=5, random_state=0
        ).fit(X, y)
        got = self._run(model, X_test, decision_leaf=True, decision_path=True)
        path = binary_array_to_string(model.decision_path(X_test).todense())
        assert_array_equal(np.ravel(path), got[1].ravel())
        assert_array_equal(model.apply(X_test), got[2].ravel())

    def _check_not_supported(self, X, y, dtype, tensor_type):
        model = RandomForestClassifier(
            n_estimators=2, categorical_features=[0], random_state=0
        ).fit(X, y)
        with self.assertRaisesRegex(NotImplementedError, "categor"):
            self._run(model, np.zeros((1, 1), dtype=dtype), tensor_type)

    def test_categorical_splits_not_supported(self):
        X, y, _ = self._data(np.float32, False)
        X_text = np.array([["a"], ["b"]] * 200, dtype=object)
        self._check_not_supported(X_text, y > 0, np.float32, FloatTensorType)
        # Two categories become equal once cast to float32.
        X_large = 2.0**24 + np.arange(400)[:, None] % 8
        self._check_not_supported(X_large, y > 0, np.float32, FloatTensorType)
        # Multi-output classifiers use another converter.
        model = ExtraTreesClassifier(
            n_estimators=2, categorical_features=[0, 2], random_state=0
        ).fit(X, np.column_stack([y > 0, y > 1]))
        with self.assertRaisesRegex(NotImplementedError, "categor"):
            self._run(model, X)

    def test_categorical_splits_double_not_supported(self):
        # The operators store the categories as float32, a double input is never
        # equal to 0.1 or 2 ** 24 + 1.
        y = self._data(np.float32, False)[1] > 0
        codes = np.arange(400)[:, None] % 8
        for X in (codes * 0.1, 2.0**24 + codes):
            self._check_not_supported(X, y, np.float64, DoubleTensorType)


if __name__ == "__main__":
    unittest.main()
