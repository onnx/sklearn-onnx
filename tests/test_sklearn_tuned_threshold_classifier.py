# SPDX-License-Identifier: Apache-2.0

import unittest
import numpy as np
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.utils._testing import ignore_warnings
from skl2onnx import to_onnx
from skl2onnx.common.data_types import FloatTensorType
from test_utils import dump_data_and_model, TARGET_OPSET


def has_tuned_theshold_classifier():
    try:
        from sklearn.model_selection import TunedThresholdClassifierCV  # noqa: F401
    except ImportError:
        return False
    return True


def has_fixed_threshold_classifier():
    try:
        from sklearn.model_selection import FixedThresholdClassifier  # noqa: F401
    except ImportError:
        return False
    return True


def _onnx120() -> bool:
    import onnx
    import packaging.version as pv

    return pv.Version(onnx.__version__) >= pv.Version("1.20.0")


class TestSklearnTunedThresholdClassifierConverter(unittest.TestCase):
    @unittest.skipUnless(
        has_fixed_threshold_classifier(), "requires FixedThresholdClassifier"
    )
    def test_exported_decision_threshold(self):
        from test_utils import InferenceSessionEx

        from sklearn.model_selection import FixedThresholdClassifier

        x = np.linspace(-2, 2, 41, dtype=np.float32).reshape(-1, 1)
        from sklearn.svm import LinearSVC, SVC

        for estimator in (
            LogisticRegression(),
            make_pipeline(StandardScaler(), LogisticRegression()),
            LinearSVC(),
            SVC(),
            SVC(probability=True, random_state=0),
        ):
            for pos_label in (0, 1):
                with self.subTest(estimator=estimator, pos_label=pos_label):
                    model = FixedThresholdClassifier(
                        estimator,
                        response_method="decision_function",
                        threshold=0.5,
                        pos_label=pos_label,
                    ).fit(x, (x[:, 0] > 0).astype(np.int64))
                    graph = to_onnx(
                        model,
                        x[:1],
                        target_opset=18,
                        options={id(model): {"zipmap": False}},
                    )
                    labels, scores = InferenceSessionEx(graph.SerializeToString()).run(
                        None, {"X": x}
                    )
                    np.testing.assert_array_equal(labels, model.predict(x))
                    if hasattr(estimator, "predict_proba"):
                        np.testing.assert_allclose(
                            scores, model.predict_proba(x), atol=1e-6
                        )

    @unittest.skipUnless(
        has_fixed_threshold_classifier(), "requires FixedThresholdClassifier"
    )
    def test_decision_threshold_score_types(self):
        from sklearn.ensemble import GradientBoostingClassifier
        from sklearn.model_selection import FixedThresholdClassifier
        from test_utils import InferenceSessionEx

        for estimator, dtype in (
            (LogisticRegression(), np.float64),
            (
                GradientBoostingClassifier(loss="exponential", random_state=0),
                np.float32,
            ),
        ):
            with self.subTest(estimator=estimator):
                x = np.linspace(-2, 2, 40, dtype=dtype).reshape(-1, 1)
                model = FixedThresholdClassifier(
                    estimator, threshold=0.0, response_method="decision_function"
                ).fit(x, (x[:, 0] > 0).astype(np.int64))
                graph = to_onnx(
                    model,
                    x[:1],
                    target_opset=18,
                    options={id(model): {"zipmap": False}},
                )
                labels, proba = InferenceSessionEx(graph.SerializeToString()).run(
                    None, {"X": x}
                )
                np.testing.assert_array_equal(labels, model.predict(x))
                np.testing.assert_allclose(proba, model.predict_proba(x), atol=1e-6)

    @unittest.skipIf(
        not has_tuned_theshold_classifier(),
        reason="TunedThresholdClassifierCV not available",
    )
    @ignore_warnings(category=FutureWarning)
    def test_tuned_threshold_classifier(self):
        from sklearn.model_selection import TunedThresholdClassifierCV

        X, y = make_classification(
            n_samples=1_000, weights=[0.9, 0.1], class_sep=0.8, random_state=42
        )
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, stratify=y, random_state=42
        )
        classifier = RandomForestClassifier(random_state=0)

        classifier_tuned = TunedThresholdClassifierCV(
            classifier, scoring="balanced_accuracy"
        ).fit(X_train, y_train)

        model_onnx = to_onnx(
            classifier_tuned,
            initial_types=[("X", FloatTensorType([None, X_train.shape[1]]))],
            target_opset=TARGET_OPSET - 1,
            options={"zipmap": False},
        )
        self.assertTrue(model_onnx is not None)
        dump_data_and_model(
            X_test[:10].astype(np.float32),
            classifier_tuned,
            model_onnx,
            basename="SklearnTunedThresholdClassifier",
        )

    @unittest.skipIf(
        not has_tuned_theshold_classifier(),
        reason="TunedThresholdClassifierCV not available",
    )
    @ignore_warnings(category=FutureWarning)
    def test_tuned_threshold_classifier_threshold_applied(self):
        from sklearn.model_selection import TunedThresholdClassifierCV
        import onnxruntime as rt

        X, y = make_classification(
            n_samples=1_000, weights=[0.9, 0.1], class_sep=0.8, random_state=42
        )
        X_train, X_test, y_train, _ = train_test_split(
            X, y, stratify=y, random_state=42
        )
        classifier = RandomForestClassifier(random_state=0)

        classifier_tuned = TunedThresholdClassifierCV(
            classifier, scoring="balanced_accuracy"
        ).fit(X_train, y_train)

        # The tuned threshold should differ from 0.5 for an imbalanced dataset.
        self.assertNotAlmostEqual(classifier_tuned.best_threshold_, 0.5, places=1)

        model_onnx = to_onnx(
            classifier_tuned,
            initial_types=[("X", FloatTensorType([None, X_train.shape[1]]))],
            options={"zipmap": False},
            target_opset=TARGET_OPSET,
        )

        sess = rt.InferenceSession(model_onnx.SerializeToString())
        onnx_labels = sess.run(None, {"X": X_test.astype(np.float32)})[0]
        sklearn_labels = classifier_tuned.predict(X_test.astype(np.float32))

        np.testing.assert_array_equal(onnx_labels, sklearn_labels)


class TestSklearnFixedThresholdClassifierConverter(unittest.TestCase):
    @unittest.skipIf(
        not has_fixed_threshold_classifier(),
        reason="FixedThresholdClassifier not available",
    )
    @ignore_warnings(category=FutureWarning)
    def test_fixed_threshold_classifier(self):
        from sklearn.model_selection import FixedThresholdClassifier

        X, y = make_classification(
            n_samples=1_000, weights=[0.9, 0.1], class_sep=0.8, random_state=42
        )
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, stratify=y, random_state=42
        )
        classifier = RandomForestClassifier(random_state=0)

        model = FixedThresholdClassifier(classifier, threshold=0.4).fit(
            X_train, y_train
        )

        model_onnx = to_onnx(
            model,
            initial_types=[("X", FloatTensorType([None, X_train.shape[1]]))],
            target_opset=TARGET_OPSET - 1,
            options={"zipmap": False},
        )
        self.assertIsNot(model_onnx, None)
        dump_data_and_model(
            X_test[:10].astype(np.float32),
            model,
            model_onnx,
            basename="SklearnFixedThresholdClassifier",
        )

    @unittest.skipIf(
        not has_fixed_threshold_classifier(),
        reason="FixedThresholdClassifier not available",
    )
    @ignore_warnings(category=FutureWarning)
    @unittest.skipIf(not _onnx120(), reason="onnx runtime not tested previously")
    def test_fixed_threshold_classifier_threshold_applied(self):
        from sklearn.model_selection import FixedThresholdClassifier
        import onnxruntime as rt

        X, y = make_classification(
            n_samples=1_000, weights=[0.9, 0.1], class_sep=0.8, random_state=42
        )
        X = X.astype(np.float32)
        y = y.astype(np.float32)
        X_train, X_test, y_train, _ = train_test_split(
            X, y, stratify=y, random_state=42
        )
        classifier = LogisticRegression(random_state=0)
        model = FixedThresholdClassifier(classifier, threshold=np.float32(0.42)).fit(
            X_train, y_train
        )

        model_onnx = to_onnx(
            model,
            initial_types=[("X", FloatTensorType([None, X_train.shape[1]]))],
            options={"zipmap": False},
            target_opset=TARGET_OPSET,
        )

        sess = rt.InferenceSession(model_onnx.SerializeToString())
        onnx_labels = sess.run(None, {"X": X_test.astype(np.float32)})[0]
        sklearn_labels = model.predict(X_test.astype(np.float32))

        np.testing.assert_array_equal(onnx_labels, sklearn_labels)

    @unittest.skipIf(
        not has_fixed_threshold_classifier(),
        reason="FixedThresholdClassifier not available",
    )
    @ignore_warnings(category=FutureWarning)
    def test_fixed_threshold_classifier_auto(self):
        from sklearn.model_selection import FixedThresholdClassifier
        import onnxruntime as rt

        X, y = make_classification(
            n_samples=1_000, weights=[0.9, 0.1], class_sep=0.8, random_state=42
        )
        X_train, X_test, y_train, _ = train_test_split(
            X, y, stratify=y, random_state=42
        )
        classifier = RandomForestClassifier(random_state=0)
        model = FixedThresholdClassifier(classifier, threshold="auto").fit(
            X_train, y_train
        )

        model_onnx = to_onnx(
            model,
            initial_types=[("X", FloatTensorType([None, X_train.shape[1]]))],
            options={"zipmap": False},
            target_opset=TARGET_OPSET,
        )

        sess = rt.InferenceSession(model_onnx.SerializeToString())
        onnx_labels = sess.run(None, {"X": X_test.astype(np.float32)})[0]
        sklearn_labels = model.predict(X_test.astype(np.float32))

        np.testing.assert_array_equal(onnx_labels, sklearn_labels)


if __name__ == "__main__":
    unittest.main(verbosity=2)
