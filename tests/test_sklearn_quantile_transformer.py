# SPDX-License-Identifier: Apache-2.0

"""
Tests scikit-learn's polynomial features converter.
"""

import unittest
import numpy as np
from sklearn.preprocessing import QuantileTransformer
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import DoubleTensorType, FloatTensorType
from test_utils import dump_data_and_model, TARGET_OPSET


class TestSklearnQuantileTransformer(unittest.TestCase):
    def test_quantile_transformer_simple(self):
        X = np.empty((100, 2), dtype=np.float32)
        X[:, 0] = np.arange(X.shape[0])
        X[:, 1] = np.arange(X.shape[0]) * 2
        model = QuantileTransformer(n_quantiles=6).fit(X)
        model_onnx = convert_sklearn(
            model,
            "test",
            [("input", FloatTensorType([None, X.shape[1]]))],
            target_opset=TARGET_OPSET,
        )
        dump_data_and_model(
            X.astype(np.float32),
            model,
            model_onnx,
            basename="SklearnQuantileTransformerSimple",
        )

    def test_quantile_transformer_constant_feature(self):
        for dtype, tensor_type in (
            (np.float32, FloatTensorType),
            (np.float64, DoubleTensorType),
        ):
            with self.subTest(dtype=dtype):
                X = np.array([[1, 7], [2, 7], [3, 7], [4, 7]], dtype=dtype)
                model = QuantileTransformer(n_quantiles=4).fit(X)
                model_onnx = convert_sklearn(
                    model,
                    initial_types=[("input", tensor_type([None, 2]))],
                    target_opset=TARGET_OPSET,
                )
                # Exercise both endpoints and values on either side of the constant.
                data = np.array([[1, 7], [4, 7], [2, 6], [3, 8]], dtype=dtype)
                dump_data_and_model(
                    data,
                    model,
                    model_onnx,
                    basename=f"SklearnQuantileTransformerConstant{dtype.__name__}",
                )

    def test_quantile_transformer_int(self):
        X = np.random.randint(0, 5, (100, 20))
        model = QuantileTransformer(n_quantiles=6).fit(X)
        model_onnx = convert_sklearn(
            model,
            "test",
            [("input", FloatTensorType([None, X.shape[1]]))],
            target_opset=TARGET_OPSET,
        )
        dump_data_and_model(
            X.astype(np.float32),
            model,
            model_onnx,
            basename="SklearnQuantileTransformerInt",
        )

    def test_quantile_transformer_nan(self):
        X = np.random.randint(0, 5, (100, 20))
        X = X.astype(np.float32)
        X[0][0] = np.nan
        X[1][1] = np.nan
        model = QuantileTransformer(n_quantiles=6).fit(X)
        model_onnx = convert_sklearn(
            model,
            "test",
            [("input", FloatTensorType([None, X.shape[1]]))],
            target_opset=TARGET_OPSET,
        )
        dump_data_and_model(
            X.astype(np.float32),
            model,
            model_onnx,
            basename="SklearnQuantileTransformerNan",
        )


if __name__ == "__main__":
    unittest.main()
