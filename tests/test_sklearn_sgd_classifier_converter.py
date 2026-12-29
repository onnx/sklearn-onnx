# SPDX-License-Identifier: Apache-2.0

"""Tests scikit-learn's SGDClassifier converter."""

import unittest
import packaging.version as pv
import numpy as np
from sklearn import __version__ as skl_version
from sklearn.linear_model import SGDClassifier
from numpy.testing import assert_allclose, assert_array_equal
from onnx import checker
from onnxruntime import InferenceSession, __version__ as ort_version
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import (
    BooleanTensorType,
    FloatTensorType,
    Int64TensorType,
)
from test_utils import dump_data_and_model, fit_classification_model, TARGET_OPSET

ort_version = ".".join(ort_version.split(".")[:2])

LOG_LOSS = "log_loss" if pv.Version(skl_version) >= pv.Version("1.1") else "log"


class TestSGDClassifierConverter(unittest.TestCase):
    def test_large_class_labels(self):
        X = np.array([[-2], [-1], [1], [2]], dtype=np.float32)
        for dtype in (np.int64, np.uint64, np.float64):
            with self.subTest(dtype=dtype):
                y = np.array([1, 1, 2**32 + 1, 2**32 + 1], dtype=dtype)
                model = SGDClassifier(loss=LOG_LOSS, random_state=0).fit(X, y)
                expected = model.predict(X)
                assert_array_equal(expected, y)
                converted = convert_sklearn(
                    model,
                    initial_types=[("X", FloatTensorType([None, 1]))],
                    options={id(model): {"zipmap": False}},
                    target_opset=TARGET_OPSET,
                )
                checker.check_model(converted, full_check=True)
                session = InferenceSession(
                    converted.SerializeToString(), providers=["CPUExecutionProvider"]
                )
                labels, _ = session.run(None, {"X": X})
                self.assertEqual(labels.dtype, np.int64)
                assert_array_equal(labels, expected)

    def test_multiclass_int64_labels_with_zipmap(self):
        X = np.eye(3, dtype=np.float32)
        y = np.array([-(2**63), 0, 2**63 - 1], dtype=np.int64)
        model = SGDClassifier(loss=LOG_LOSS, random_state=0).fit(X, y)
        expected = model.predict(X)
        assert_array_equal(expected, y)
        expected_proba = model.predict_proba(X)
        converted = convert_sklearn(
            model,
            initial_types=[("X", FloatTensorType([None, 3]))],
            target_opset=TARGET_OPSET,
        )
        checker.check_model(converted, full_check=True)
        session = InferenceSession(
            converted.SerializeToString(), providers=["CPUExecutionProvider"]
        )
        labels, probabilities = session.run(None, {"X": X})
        self.assertEqual(labels.dtype, np.int64)
        assert_array_equal(labels, expected)
        for row, exp_row in zip(probabilities, expected_proba):
            self.assertEqual(set(row), set(model.classes_))
            assert_allclose([row[cls] for cls in model.classes_], exp_row, atol=1e-5)

    def test_class_label_outside_int64(self):
        X = np.array([[-2], [-1], [1], [2]], dtype=np.float32)
        y_uint = np.array([1, 1, 2**63, 2**63], dtype=np.uint64)
        model_uint = SGDClassifier(loss=LOG_LOSS, random_state=0).fit(X, y_uint)
        model_float = SGDClassifier(loss=LOG_LOSS, random_state=0).fit(
            X, np.array([1.0, 1.0, 2.0, 2.0], dtype=np.float64)
        )
        model_float.classes_ = np.array([1.0, float(2**63)], dtype=np.float64)
        for label, model in (("uint64", model_uint), ("float64", model_float)):
            for zipmap in (False, True):
                err = self.assertRaisesRegex(ValueError, "must fit in int64")
                with self.subTest(dtype=label, zipmap=zipmap), err:
                    convert_sklearn(
                        model,
                        initial_types=[("X", FloatTensorType([None, 1]))],
                        options={id(model): {"zipmap": zipmap}},
                        target_opset=TARGET_OPSET,
                    )

    def test_multiclass_log_loss_saturated_probabilities(self):
        model = SGDClassifier(loss=LOG_LOSS, random_state=0)
        model.fit(np.arange(6, dtype=np.float32).reshape(-1, 1), [0, 0, 1, 1, 2, 2])
        model.coef_ = np.array([[1], [2], [-1]], dtype=np.float32)
        model.intercept_ = np.zeros(3, dtype=np.float32)
        X = np.array([[20], [1]], dtype=np.float32)
        converted = convert_sklearn(
            model,
            initial_types=[("X", FloatTensorType([None, 1]))],
            options={id(model): {"zipmap": False}},
            target_opset=TARGET_OPSET,
        )
        session = InferenceSession(
            converted.SerializeToString(), providers=["CPUExecutionProvider"]
        )
        label, proba = session.run(None, {"X": X})
        assert_array_equal(label, model.predict(X))
        np.testing.assert_allclose(proba, model.predict_proba(X), atol=1e-6)

    def test_model_sgd_binary_class_hinge(self):
        model, X = fit_classification_model(
            SGDClassifier(loss="hinge", random_state=42), 2
        )
        model_onnx = convert_sklearn(
            model,
            "scikit-learn SGD binary classifier",
            [("input", FloatTensorType([None, X.shape[1]]))],
            target_opset=TARGET_OPSET,
        )
        self.assertIsNotNone(model_onnx)
        dump_data_and_model(
            X.astype(np.float32),
            model,
            model_onnx,
            basename="SklearnSGDClassifierBinaryHinge-Out0",
        )

    def test_model_sgd_multi_class_hinge(self):
        model, X = fit_classification_model(
            SGDClassifier(loss="hinge", random_state=42), 5
        )
        model_onnx = convert_sklearn(
            model,
            "scikit-learn SGD multi-class classifier",
            [("input", FloatTensorType([None, X.shape[1]]))],
            target_opset=TARGET_OPSET,
        )
        self.assertIsNotNone(model_onnx)
        dump_data_and_model(
            X.astype(np.float32),
            model,
            model_onnx,
            basename="SklearnSGDClassifierMultiHinge-Out0",
        )

    def test_model_sgd_multi_class_hinge_string(self):
        model, X = fit_classification_model(
            SGDClassifier(loss="hinge", random_state=42), 5, label_string=True
        )
        model_onnx = convert_sklearn(
            model,
            "scikit-learn SGD multi-class classifier",
            [("input", FloatTensorType([None, X.shape[1]]))],
            target_opset=TARGET_OPSET,
        )
        self.assertIsNotNone(model_onnx)
        dump_data_and_model(
            X.astype(np.float32),
            model,
            model_onnx,
            basename="SklearnSGDClassifierMultiHinge-Out0",
        )

    @unittest.skipIf(TARGET_OPSET < 13, reason="duplicated test")
    def test_model_sgd_binary_class_log_sigmoid(self):
        model, X = fit_classification_model(
            SGDClassifier(loss=LOG_LOSS, random_state=42), 2, n_features=2
        )
        model_onnx = convert_sklearn(
            model,
            "scikit-learn SGD binary classifier",
            [("input", FloatTensorType([None, X.shape[1]]))],
            target_opset=10,
            options={"zipmap": False},
        )
        self.assertIsNotNone(model_onnx)
        dump_data_and_model(
            X.astype(np.float32)[:5],
            model,
            model_onnx,
            basename="SklearnSGDClassifierBinaryLog-Dec4",
            verbose=False,
        )
        model_onnx = convert_sklearn(
            model,
            "scikit-learn SGD binary classifier",
            [("input", FloatTensorType([None, X.shape[1]]))],
            target_opset=TARGET_OPSET,
            options={"zipmap": False},
        )
        self.assertIsNotNone(model_onnx)
        dump_data_and_model(
            X.astype(np.float32)[:5],
            model,
            model_onnx,
            basename="SklearnSGDClassifierBinaryLog13-Dec4",
            verbose=False,
        )

    def test_model_sgd_binary_class_log(self):
        model, X = fit_classification_model(
            SGDClassifier(loss=LOG_LOSS, random_state=42), 2
        )
        model_onnx = convert_sklearn(
            model,
            "scikit-learn SGD binary classifier",
            [("input", FloatTensorType([None, X.shape[1]]))],
            target_opset=min(TARGET_OPSET, 10),
        )
        self.assertIsNotNone(model_onnx)
        dump_data_and_model(
            X.astype(np.float32),
            model,
            model_onnx,
            basename="SklearnSGDClassifierBinaryLog-Dec4",
        )

    def test_model_sgd_binary_class_log_decision_function(self):
        model, X = fit_classification_model(
            SGDClassifier(loss=LOG_LOSS, random_state=42), 2
        )
        options = {id(model): {"raw_scores": True}}
        model_onnx = convert_sklearn(
            model,
            "scikit-learn SGD binary classifier",
            [("input", FloatTensorType([None, X.shape[1]]))],
            options=options,
            target_opset=TARGET_OPSET,
        )
        self.assertIsNotNone(model_onnx)
        dump_data_and_model(
            X.astype(np.float32),
            model,
            model_onnx,
            basename="SklearnSGDClassifierBinaryLogDecisionFunction-Dec3",
            methods=["predict", "decision_function_binary"],
        )

    def test_model_sgd_multi_class_log(self):
        model, X = fit_classification_model(
            SGDClassifier(loss=LOG_LOSS, random_state=42), 5
        )
        model_onnx = convert_sklearn(
            model,
            "scikit-learn SGD multi-class classifier",
            [("input", FloatTensorType([None, X.shape[1]]))],
            target_opset=min(12, TARGET_OPSET),
        )
        X = np.array([X[1], X[1]])
        self.assertIsNotNone(model_onnx)
        dump_data_and_model(
            X.astype(np.float32),
            model,
            model_onnx,
            basename="SklearnSGDClassifierMultiLog",
        )

    @unittest.skipIf(TARGET_OPSET < 13, reason="duplicated test")
    def test_model_sgd_multi_class_log_sigmoid(self):
        model, X = fit_classification_model(
            SGDClassifier(loss=LOG_LOSS, random_state=42), 5
        )
        model_onnx = convert_sklearn(
            model,
            "scikit-learn SGD multi-class classifier",
            [("input", FloatTensorType([None, X.shape[1]]))],
            target_opset=TARGET_OPSET,
            options={"zipmap": False},
        )
        X = np.array([X[1], X[1]])
        dump_data_and_model(
            X.astype(np.float32),
            model,
            model_onnx,
            verbose=False,
            basename="SklearnSGDClassifierMultiLog13",
        )

    def test_model_sgd_multi_class_log_decision_function(self):
        model, X = fit_classification_model(
            SGDClassifier(loss=LOG_LOSS, random_state=42), 3
        )
        options = {id(model): {"raw_scores": True}}
        model_onnx = convert_sklearn(
            model,
            "scikit-learn SGD multi-class classifier",
            [("input", FloatTensorType([None, X.shape[1]]))],
            options=options,
            target_opset=TARGET_OPSET,
        )
        self.assertIsNotNone(model_onnx)
        dump_data_and_model(
            X.astype(np.float32),
            model,
            model_onnx,
            basename="SklearnSGDClassifierMultiLogDecisionFunction-Dec3",
            methods=["predict", "decision_function"],
        )

    def test_model_sgd_binary_class_log_l1_no_intercept(self):
        model, X = fit_classification_model(
            SGDClassifier(
                loss=LOG_LOSS, penalty="l1", fit_intercept=False, random_state=42
            ),
            2,
        )
        model_onnx = convert_sklearn(
            model,
            "scikit-learn SGD binary classifier",
            [("input", FloatTensorType([None, X.shape[1]]))],
            target_opset=TARGET_OPSET,
        )
        self.assertIsNotNone(model_onnx)
        dump_data_and_model(
            X.astype(np.float32),
            model,
            model_onnx,
            basename="SklearnSGDClassifierBinaryLogL1NoIntercept-Dec4",
        )

    @unittest.skipIf(
        pv.Version(ort_version) <= pv.Version("1.0.0"), reason="discrepencies"
    )
    def test_model_sgd_multi_class_log_l1_no_intercept(self):
        model, X = fit_classification_model(
            SGDClassifier(
                loss=LOG_LOSS, penalty="l1", fit_intercept=False, random_state=43
            ),
            3,
            n_features=7,
        )
        X = np.array([X[4], X[4]])
        model_onnx = convert_sklearn(
            model,
            "scikit-learn SGD multi-class classifier",
            [("input", FloatTensorType([None, X.shape[1]]))],
            target_opset=TARGET_OPSET,
        )
        self.assertIsNotNone(model_onnx)
        dump_data_and_model(
            X.astype(np.float32),
            model,
            model_onnx,
            verbose=False,
            basename="SklearnSGDClassifierMultiLogL1NoIntercept-Dec4",
        )

    def test_model_sgd_binary_class_elasticnet_power_t(self):
        model, X = fit_classification_model(
            SGDClassifier(
                penalty="elasticnet", l1_ratio=0.3, power_t=2, random_state=42
            ),
            2,
        )
        model_onnx = convert_sklearn(
            model,
            "scikit-learn SGD binary classifier",
            [("input", FloatTensorType([None, X.shape[1]]))],
            target_opset=TARGET_OPSET,
        )
        self.assertIsNotNone(model_onnx)
        dump_data_and_model(
            X.astype(np.float32),
            model,
            model_onnx,
            basename="SklearnSGDClassifierBinaryElasticnetPowerT-Out0",
        )

    def test_model_sgd_multi_class_elasticnet_power_t(self):
        model, X = fit_classification_model(
            SGDClassifier(
                penalty="elasticnet", l1_ratio=0.3, power_t=2, random_state=42
            ),
            5,
        )
        model_onnx = convert_sklearn(
            model,
            "scikit-learn SGD multi-class classifier",
            [("input", FloatTensorType([None, X.shape[1]]))],
            target_opset=TARGET_OPSET,
        )
        self.assertIsNotNone(model_onnx)
        dump_data_and_model(
            X.astype(np.float32),
            model,
            model_onnx,
            basename="SklearnSGDClassifierMultiElasticnetPowerT-Out0",
        )

    def test_model_sgd_binary_class_squared_hinge(self):
        model, X = fit_classification_model(
            SGDClassifier(loss="squared_hinge", random_state=42), 2
        )
        model_onnx = convert_sklearn(
            model,
            "scikit-learn SGD binary classifier",
            [("input", FloatTensorType([None, X.shape[1]]))],
            target_opset=TARGET_OPSET,
        )
        self.assertIsNotNone(model_onnx)
        dump_data_and_model(
            X.astype(np.float32),
            model,
            model_onnx,
            basename="SklearnSGDClassifierBinarySquaredHinge-Out0",
        )

    def test_model_sgd_multi_class_squared_hinge(self):
        model, X = fit_classification_model(
            SGDClassifier(loss="squared_hinge", random_state=42), 5
        )
        model_onnx = convert_sklearn(
            model,
            "scikit-learn SGD multi-class classifier",
            [("input", FloatTensorType([None, X.shape[1]]))],
            target_opset=TARGET_OPSET,
        )
        self.assertIsNotNone(model_onnx)
        dump_data_and_model(
            X.astype(np.float32),
            model,
            model_onnx,
            basename="SklearnSGDClassifierMultiSquaredHinge-Out0",
        )

    def test_model_sgd_binary_class_perceptron(self):
        model, X = fit_classification_model(
            SGDClassifier(loss="perceptron", random_state=42), 2
        )
        model_onnx = convert_sklearn(
            model,
            "scikit-learn SGD binary classifier",
            [("input", FloatTensorType([None, X.shape[1]]))],
            target_opset=TARGET_OPSET,
        )
        self.assertIsNotNone(model_onnx)
        dump_data_and_model(
            X.astype(np.float32),
            model,
            model_onnx,
            basename="SklearnSGDClassifierBinaryPerceptron-Out0",
        )

    def test_model_sgd_multi_class_perceptron(self):
        model, X = fit_classification_model(
            SGDClassifier(loss="perceptron", random_state=42), 5
        )
        model_onnx = convert_sklearn(
            model,
            "scikit-learn SGD multi-class classifier",
            [("input", FloatTensorType([None, X.shape[1]]))],
            target_opset=TARGET_OPSET,
        )
        self.assertIsNotNone(model_onnx)
        dump_data_and_model(
            X.astype(np.float32),
            model,
            model_onnx,
            basename="SklearnSGDClassifierMultiPerceptron-Out0",
        )

    def test_model_sgd_binary_class_hinge_int(self):
        model, X = fit_classification_model(
            SGDClassifier(loss="hinge", random_state=42), 2, is_int=True
        )
        model_onnx = convert_sklearn(
            model,
            "scikit-learn SGD binary classifier",
            [("input", Int64TensorType([None, X.shape[1]]))],
            target_opset=TARGET_OPSET,
        )
        self.assertIsNotNone(model_onnx)
        dump_data_and_model(
            X, model, model_onnx, basename="SklearnSGDClassifierBinaryHingeInt-Out0"
        )

    def test_model_sgd_multi_class_hinge_int(self):
        model, X = fit_classification_model(
            SGDClassifier(loss="hinge", random_state=42), 5, is_int=True
        )
        model_onnx = convert_sklearn(
            model,
            "scikit-learn SGD multi-class classifier",
            [("input", Int64TensorType([None, X.shape[1]]))],
            target_opset=TARGET_OPSET,
        )
        self.assertIsNotNone(model_onnx)
        dump_data_and_model(
            X, model, model_onnx, basename="SklearnSGDClassifierMultiHingeInt-Out0"
        )

    def test_model_sgd_binary_class_log_int(self):
        model, X = fit_classification_model(
            SGDClassifier(loss=LOG_LOSS, random_state=42), 2, is_int=True
        )
        model_onnx = convert_sklearn(
            model,
            "scikit-learn SGD binary classifier",
            [("input", Int64TensorType([None, X.shape[1]]))],
            target_opset=TARGET_OPSET,
        )
        self.assertIsNotNone(model_onnx)
        dump_data_and_model(
            X, model, model_onnx, basename="SklearnSGDClassifierBinaryLogInt"
        )

    def test_model_sgd_binary_class_log_bool(self):
        model, X = fit_classification_model(
            SGDClassifier(loss=LOG_LOSS, random_state=42), 2, is_bool=True
        )
        model_onnx = convert_sklearn(
            model,
            "scikit-learn SGD binary classifier",
            [("input", BooleanTensorType([None, X.shape[1]]))],
            target_opset=TARGET_OPSET,
        )
        self.assertIsNotNone(model_onnx)
        dump_data_and_model(
            X, model, model_onnx, basename="SklearnSGDClassifierBinaryLogBool"
        )

    def test_model_sgd_multi_class_log_int(self):
        model, X = fit_classification_model(
            SGDClassifier(loss=LOG_LOSS, random_state=42), 2, is_int=True
        )
        model_onnx = convert_sklearn(
            model,
            "scikit-learn SGD multi-class classifier",
            [("input", Int64TensorType([None, X.shape[1]]))],
            target_opset=TARGET_OPSET,
        )
        X = X[6:8]
        self.assertIsNotNone(model_onnx)
        dump_data_and_model(
            X, model, model_onnx, basename="SklearnSGDClassifierMultiLogInt"
        )

    def test_model_sgd_multi_class_modified_huber_label(self):
        # Rows whose scores are all below -1 get the same clipped probability
        # for every class: the label must follow the decision function.
        rng = np.random.RandomState(0)
        X = rng.randn(60, 4).astype(np.float32)
        y = (X[:, 0] + X[:, 1] > 0).astype(int) + (X[:, 2] > 0.5)
        model = SGDClassifier(loss="modified_huber", random_state=0).fit(X, y)
        proba = model.predict_proba(X)
        self.assertTrue((proba.max(axis=1) == proba.min(axis=1)).any())

        model_onnx = convert_sklearn(
            model,
            "scikit-learn SGD modified_huber",
            [("input", FloatTensorType([None, X.shape[1]]))],
            options={id(model): {"zipmap": False}},
            target_opset=TARGET_OPSET,
        )
        sess = InferenceSession(
            model_onnx.SerializeToString(), providers=["CPUExecutionProvider"]
        )
        label, got_proba = sess.run(None, {"input": X})
        assert_array_equal(label, model.predict(X))
        np.testing.assert_allclose(got_proba, proba, atol=1e-5)

    def test_model_multi_class_nocl(self):
        model, X = fit_classification_model(
            SGDClassifier(loss=LOG_LOSS, random_state=42), 2, label_string=True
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
            X[6:8],
            model,
            model_onnx,
            classes=model.classes_,
            basename="SklearnSGDMultiNoCl",
            verbose=False,
        )


if __name__ == "__main__":
    # TestSGDClassifierConverter().test_model_sgd_binary_class_log_sigmoid()
    unittest.main(verbosity=3)
