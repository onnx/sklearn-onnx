# SPDX-License-Identifier: Apache-2.0

import unittest

import numpy as np
import onnx
from onnxruntime import InferenceSession
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from skl2onnx import to_onnx
from test_utils import TARGET_OPSET


class TestTransformedTargetRegressor(unittest.TestCase):
    def check_predictions(self, model, X, y):
        model.fit(X, y)
        converted = to_onnx(model, X[:1], target_opset=TARGET_OPSET)
        onnx.checker.check_model(converted)
        session = InferenceSession(
            converted.SerializeToString(), providers=["CPUExecutionProvider"]
        )
        for n in (1, 17):
            (actual,) = session.run(None, {"X": X[:n]})
            expected = model.predict(X[:n]).reshape(n, -1)
            self.assertEqual(actual.dtype, expected.dtype)
            np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-7)

    def test_log_exp(self):
        for dtype in (np.float32, np.float64):
            X = np.random.RandomState(42).randn(40, 3).astype(dtype)
            for regressor in (Ridge(), make_pipeline(StandardScaler(), Ridge())):
                for y in (np.exp(X[:, 0]), np.exp(X[:, :2])):
                    with self.subTest(dtype=dtype, regressor=regressor, shape=y.shape):
                        model = TransformedTargetRegressor(
                            regressor=regressor,
                            func=np.log,
                            inverse_func=np.exp,
                            check_inverse=False,
                        )
                        self.check_predictions(model, X, y)

    def test_identity(self):
        X = np.arange(30, dtype=np.float32).reshape(-1, 1)
        self.check_predictions(TransformedTargetRegressor(), X, X[:, 0])

    def test_unsupported_transform(self):
        X = np.arange(1, 31, dtype=np.float32).reshape(-1, 1)
        for model in (
            TransformedTargetRegressor(transformer=StandardScaler()),
            TransformedTargetRegressor(
                transformer=FunctionTransformer(
                    np.log, np.exp, inv_kw_args={"dtype": np.float64}
                ),
                check_inverse=False,
            ),
            TransformedTargetRegressor(
                func=np.sqrt, inverse_func=np.square, check_inverse=False
            ),
        ):
            with self.subTest(model=model):
                model.fit(X, X[:, 0])
                with self.assertRaisesRegex(RuntimeError, "TransformedTargetRegressor"):
                    to_onnx(model, X[:1], target_opset=TARGET_OPSET)


if __name__ == "__main__":
    unittest.main()
