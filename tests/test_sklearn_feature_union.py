# SPDX-License-Identifier: Apache-2.0


import unittest
import packaging.version as pv
import numpy as np
from sklearn.datasets import load_digits, load_iris
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from onnxruntime import __version__ as ort_version
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType, Int64TensorType
from test_utils import dump_data_and_model, TARGET_OPSET

ort_version = ort_version.split("+")[0]


class TestSklearnAdaBoostModels(unittest.TestCase):
    @unittest.skipIf(
        pv.Version(ort_version) <= pv.Version("0.4.0"), reason="onnxruntime too old"
    )
    def test_feature_union_default(self):
        data = load_iris()
        X, y = data.data, data.target
        X = X.astype(np.float32)
        X_train, X_test, *_ = train_test_split(X, y, test_size=0.5, random_state=42)
        model = FeatureUnion(
            [("standard", StandardScaler()), ("minmax", MinMaxScaler())]
        ).fit(X_train)
        model_onnx = convert_sklearn(
            model,
            "feature union",
            [("input", FloatTensorType([None, X_test.shape[1]]))],
            target_opset=TARGET_OPSET,
        )
        self.assertTrue(model_onnx is not None)
        dump_data_and_model(
            X_test, model, model_onnx, basename="SklearnFeatureUnionDefault"
        )

    @unittest.skipIf(
        pv.Version(ort_version) <= pv.Version("0.4.0"), reason="onnxruntime too old"
    )
    def test_feature_union_nested(self):
        data = load_iris()
        X, y = data.data, data.target
        X = X.astype(np.float32)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.5, random_state=42
        )
        model = FeatureUnion(
            [
                (
                    "features",
                    FeatureUnion(
                        [
                            ("standard", StandardScaler()),
                        ]
                    ),
                ),
            ]
        ).fit(X_train)

        model_onnx = convert_sklearn(
            model,
            "feature union",
            [("input", FloatTensorType([None, X_test.shape[1]]))],
            target_opset=TARGET_OPSET,
        )
        self.assertTrue(model_onnx is not None)
        dump_data_and_model(
            X_test, model, model_onnx, basename="SklearnFeatureUnionNested"
        )

    @unittest.skipIf(
        pv.Version(ort_version) <= pv.Version("0.4.0"), reason="onnxruntime too old"
    )
    def test_feature_union_transformer_weights_0(self):
        data = load_iris()
        X, y = data.data, data.target
        X = X.astype(np.float32)
        X_train, X_test, *_ = train_test_split(X, y, test_size=0.5, random_state=42)
        model = FeatureUnion(
            [("standard", StandardScaler()), ("minmax", MinMaxScaler())],
            transformer_weights={"standard": 2, "minmax": 4},
        ).fit(X_train)
        model_onnx = convert_sklearn(
            model,
            "feature union",
            [("input", FloatTensorType([None, X_test.shape[1]]))],
            target_opset=TARGET_OPSET,
        )
        self.assertTrue(model_onnx is not None)
        dump_data_and_model(
            X_test, model, model_onnx, basename="SklearnFeatureUnionTransformerWeights0"
        )

    def test_feature_union_drop(self):
        X = load_iris().data.astype(np.float32)
        X_train, X_test = train_test_split(X, test_size=0.5, random_state=42)
        for transformer_weights in [None, {"standard": 2, "dropped": 3}]:
            with self.subTest(transformer_weights=transformer_weights):
                model = FeatureUnion(
                    [
                        ("dropped", "drop"),
                        ("standard", StandardScaler()),
                        ("minmax", MinMaxScaler()),
                    ],
                    transformer_weights=transformer_weights,
                ).fit(X_train)
                model_onnx = convert_sklearn(
                    model,
                    "feature union",
                    [("input", FloatTensorType([None, X_test.shape[1]]))],
                    target_opset=TARGET_OPSET,
                )
                dump_data_and_model(
                    X_test, model, model_onnx, basename="SklearnFeatureUnionDrop"
                )

    def test_feature_union_transformer_weights_1(self):
        data = load_digits()
        X, y = data.data, data.target
        X = X.astype(np.int64)
        X_train, X_test, *_ = train_test_split(X, y, test_size=0.5, random_state=42)
        model = FeatureUnion(
            [("pca", PCA()), ("svd", TruncatedSVD())],
            transformer_weights={"pca": 10, "svd": 3},
        ).fit(X_train)
        model_onnx = convert_sklearn(
            model,
            "feature union",
            [("input", Int64TensorType([None, X_test.shape[1]]))],
            target_opset=TARGET_OPSET,
        )
        self.assertTrue(model_onnx is not None)
        dump_data_and_model(
            X_test,
            model,
            model_onnx,
            basename="SklearnFeatureUnionTransformerWeights1-Dec4",
        )

    def test_feature_union_transformer_weights_2(self):
        data = load_digits()
        X, y = data.data, data.target
        X = X.astype(np.float32)
        X_train, X_test, *_ = train_test_split(X, y, test_size=0.5, random_state=42)
        model = FeatureUnion(
            [("pca", PCA()), ("svd", TruncatedSVD())],
            transformer_weights={"pca": 10, "svd": 3},
        ).fit(X_train)
        model_onnx = convert_sklearn(
            model,
            "feature union",
            [("input", FloatTensorType([None, X_test.shape[1]]))],
            target_opset=TARGET_OPSET,
        )
        self.assertTrue(model_onnx is not None)
        dump_data_and_model(
            X_test,
            model,
            model_onnx,
            basename="SklearnFeatureUnionTransformerWeights2-Dec3",
        )


if __name__ == "__main__":
    unittest.main()
