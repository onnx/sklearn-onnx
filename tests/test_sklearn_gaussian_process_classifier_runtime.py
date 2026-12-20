# SPDX-License-Identifier: Apache-2.0

import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from onnx import TensorProto, checker
from onnxruntime import InferenceSession
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.gaussian_process.kernels import RBF

from skl2onnx import to_onnx
from test_utils import TARGET_OPSET


@unittest.skipIf(TARGET_OPSET < 12, reason="einsum")
class TestSklearnGaussianProcessClassifierRuntime(unittest.TestCase):
    def test_default_conversion(self):
        X = np.array([[-2, 0], [-1, 1], [1, 0], [2, 1], [3, 0]], dtype=np.float32)
        gp = GaussianProcessClassifier().fit(X, [-3, -3, 7, 7, 7])
        model = to_onnx(gp, X[:1], target_opset=TARGET_OPSET)
        checker.check_model(model)
        session = InferenceSession(
            model.SerializeToString(), providers=["CPUExecutionProvider"]
        )

        samples = np.array([[-1.5, 0], [1.5, 1], [0.25, 0]], dtype=np.float32)
        for batch in (samples, samples[:1]):
            with self.subTest(batch_size=len(batch)):
                labels, scores = session.run(None, {"X": batch})
                assert_array_equal(labels, gp.predict(batch))
                scores = [[row[c] for c in gp.classes_] for row in scores]
                assert_allclose(scores, gp.predict_proba(batch), atol=5e-4)

    def test_float64_probabilities(self):
        X = np.array([[-2], [-1], [1], [2]], dtype=np.float64)
        gp = GaussianProcessClassifier().fit(X, [0, 0, 1, 1])
        samples = np.array([[-1.5], [1.5]], dtype=np.float64)
        for zipmap in (True, False):
            with self.subTest(zipmap=zipmap):
                model = to_onnx(
                    gp,
                    X[:1],
                    target_opset=TARGET_OPSET,
                    options=None if zipmap else {"zipmap": False},
                )
                checker.check_model(model)
                session = InferenceSession(
                    model.SerializeToString(), providers=["CPUExecutionProvider"]
                )
                labels, scores = session.run(None, {"X": samples})
                assert_array_equal(labels, gp.predict(samples))
                if zipmap:
                    scores = [[row[c] for c in gp.classes_] for row in scores]
                else:
                    self.assertEqual(scores.dtype, np.float64)
                assert_allclose(scores, gp.predict_proba(samples), atol=1e-7)

    def test_float32_inference(self):
        X = np.array([[-2], [-1], [1], [2]], dtype=np.float32)
        gp = GaussianProcessClassifier().fit(X, [0, 0, 1, 1])
        model = to_onnx(
            gp,
            X[:1],
            target_opset=TARGET_OPSET,
            options={"zipmap": False},
        )
        self.assertIn("Erf", [node.op_type for node in model.graph.node])
        for tensor in model.graph.initializer:
            self.assertNotEqual(tensor.data_type, TensorProto.DOUBLE)
        for node in model.graph.node:
            if node.op_type == "Cast":
                self.assertNotEqual(node.attribute[0].i, TensorProto.DOUBLE)

        session = InferenceSession(
            model.SerializeToString(), providers=["CPUExecutionProvider"]
        )
        samples = np.array([[-1.5], [1.5]], dtype=np.float32)
        labels, scores = session.run(None, {"X": samples})
        assert_array_equal(labels, gp.predict(samples))
        self.assertEqual(scores.dtype, np.float32)
        assert_allclose(scores, gp.predict_proba(samples), atol=5e-4)

    def test_ill_conditioned_kernel(self):
        # Duplicate inputs give a rank-one kernel. Unequal class counts
        # make the predicted probabilities sensitive to variance errors.
        X = np.zeros((64, 1), dtype=np.float32)
        y = np.tile([0, 1, 1, 1], 16)
        gp = GaussianProcessClassifier(kernel=1e4 * RBF(), optimizer=None).fit(X, y)
        model = to_onnx(
            gp,
            X[:1],
            target_opset=TARGET_OPSET,
            options={"zipmap": False, "use_float64": True},
        )
        session = InferenceSession(
            model.SerializeToString(), providers=["CPUExecutionProvider"]
        )
        samples = X[:2]
        _, scores = session.run(None, {"X": samples})
        self.assertEqual(scores.dtype, np.float32)
        assert_allclose(scores, gp.predict_proba(samples), atol=1e-6)


if __name__ == "__main__":
    unittest.main()
