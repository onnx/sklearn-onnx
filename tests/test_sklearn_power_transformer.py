# SPDX-License-Identifier: Apache-2.0

"""
Test scikit-learn's PowerTransform
"""

import unittest
import packaging.version as pv

import numpy as np

import sklearn
from onnx import TensorProto
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import DoubleTensorType, FloatTensorType
from test_utils import dump_data_and_model, TARGET_OPSET

try:
    if sklearn.__version__ == "1.0.2":
        # missing import warnings in the released version of scikit-learn
        PowerTransformer = None
    else:
        from sklearn.preprocessing import PowerTransformer  # noga

except ImportError:
    # Not available in scikit-learn < 0.20.0
    PowerTransformer = None


class TestSklearnPowerTransformer(unittest.TestCase):
    """Test cases for PowerTransform converter"""

    @unittest.skipIf(PowerTransformer is None, "Problems with import occurred")
    def test_powertransformer_double(self):
        data = np.array([[1, 2], [2, 3], [3, 5], [4, 8], [5, 13]], dtype=np.float64)
        for method, standardize in (
            ("yeo-johnson", False),
            ("yeo-johnson", True),
            ("box-cox", False),
            ("box-cox", True),
        ):
            with self.subTest(method=method, standardize=standardize):
                model = PowerTransformer(method=method, standardize=standardize).fit(
                    data
                )
                model_onnx = convert_sklearn(
                    model,
                    initial_types=[("input", DoubleTensorType([None, data.shape[1]]))],
                    target_opset=TARGET_OPSET,
                )
                self.assertEqual(
                    model_onnx.graph.output[0].type.tensor_type.elem_type,
                    TensorProto.DOUBLE,
                )
                dump_data_and_model(
                    data,
                    model,
                    model_onnx,
                    basename=f"PowerTransformerDouble{method.replace('-', '')}{standardize}",
                )

    @unittest.skipIf(PowerTransformer is None, "Problems with import occurred")
    def test_missing_values_survive_transform(self):
        from onnxruntime import InferenceSession
        from skl2onnx import to_onnx

        train = np.array([[1], [2], [3], [5], [9]], dtype=np.float32)
        x = np.array([[np.nan], [1], [2]], dtype=np.float32)
        for method in ("box-cox", "yeo-johnson"):
            for standardize in (True, False):
                with self.subTest(method=method, standardize=standardize):
                    model = PowerTransformer(
                        method=method, standardize=standardize
                    ).fit(train)
                    graph = to_onnx(model, train[:1], target_opset=TARGET_OPSET)
                    session = InferenceSession(
                        graph.SerializeToString(), providers=["CPUExecutionProvider"]
                    )
                    (got,) = session.run(None, {session.get_inputs()[0].name: x})
                    np.testing.assert_allclose(
                        got, model.transform(x), rtol=1e-5, atol=1e-6
                    )

    @unittest.skipIf(PowerTransformer is None, "Problems with import occurred")
    def test_powertransformer_yeo_johnson_positive_without_scaler(self):
        pt = PowerTransformer(standardize=False)
        data = np.array([[1, 2], [3, 2], [4, 5]], dtype=np.float32)
        model = pt.fit(data)
        model_onnx = convert_sklearn(
            model,
            "scikit-learn PowerTransformer",
            [("input_float", FloatTensorType([None, None]))],
            target_opset=TARGET_OPSET,
        )
        self.assertIsNotNone(model_onnx)
        dump_data_and_model(data, model, model_onnx, basename="PowerTransformer")

    @unittest.skipIf(PowerTransformer is None, "Problems with import occurred")
    def test_powertransformer_yeo_johnson_negative_without_scaler(self):
        pt = PowerTransformer(standardize=False)
        data = np.array([[-1, -2], [-3, -2], [-4, -5]], dtype=np.float32)
        model = pt.fit(data)
        model_onnx = convert_sklearn(
            model,
            "scikit-learn PowerTransformer",
            [("input_float", FloatTensorType([None, None]))],
            target_opset=TARGET_OPSET,
        )
        self.assertIsNotNone(model_onnx)
        dump_data_and_model(data, model, model_onnx, basename="PowerTransformer")

    @unittest.skipIf(PowerTransformer is None, "Problems with import occurred")
    def test_powertransformer_yeo_johnson_combined_without_scaler(self):
        pt = PowerTransformer(standardize=False)
        data = np.array([[1, -2], [0, -2], [-4, 5]], dtype=np.float32)
        model = pt.fit(data)
        model_onnx = convert_sklearn(
            model,
            "scikit-learn PowerTransformer",
            [("input_float", FloatTensorType([None, None]))],
            target_opset=TARGET_OPSET,
        )
        self.assertIsNotNone(model_onnx)
        dump_data_and_model(data, model, model_onnx, basename="PowerTransformer")

    @unittest.skipIf(PowerTransformer is None, "Problems with import occurred")
    def test_powertransformer_box_cox_without_scaler(self):
        pt = PowerTransformer(standardize=False, method="box-cox")
        data = np.array([[1, 2], [3, 2], [4, 5]], dtype=np.float32)
        model = pt.fit(data)
        model_onnx = convert_sklearn(
            model,
            "scikit-learn PowerTransformer",
            [("input_float", FloatTensorType([None, None]))],
            target_opset=TARGET_OPSET,
        )
        self.assertIsNotNone(model_onnx)
        dump_data_and_model(data, model, model_onnx, basename="PowerTransformer")

    @unittest.skipIf(PowerTransformer is None, "Problems with import occurred")
    def test_powertransformer_yeo_johnson_positive_with_scaler(self):
        pt = PowerTransformer()
        data = np.array([[1, 2], [3, 2], [4, 5]], dtype=np.float32)
        model = pt.fit(data)
        model_onnx = convert_sklearn(
            model,
            "scikit-learn PowerTransformer",
            [("input_float", FloatTensorType([None, None]))],
            target_opset=TARGET_OPSET,
        )
        self.assertIsNotNone(model_onnx)
        dump_data_and_model(data, model, model_onnx, basename="PowerTransformer")

    @unittest.skipIf(PowerTransformer is None, "Problems with import occurred")
    def test_powertransformer_with_scaler_blacklist(self):
        pt = PowerTransformer()
        data = np.array([[1, 2], [3, 2], [4, 5]], dtype=np.float32)
        model = pt.fit(data)
        model_onnx = convert_sklearn(
            model,
            "scikit-learn PowerTransformer",
            [("input_float", FloatTensorType([None, None]))],
            target_opset=TARGET_OPSET,
            black_op={"Scaler"},
        )
        self.assertNotIn("Scaler", str(model_onnx))
        dump_data_and_model(
            data, model, model_onnx, basename="PowerTransformerBlackList"
        )

    @unittest.skipIf(PowerTransformer is None, "Problems with import occurred")
    def test_powertransformer_yeo_johnson_negative_with_scaler(self):
        pt = PowerTransformer()
        data = np.array([[-1, -2], [-3, -2], [-4, -5]], dtype=np.float32)
        model = pt.fit(data)
        model_onnx = convert_sklearn(
            model,
            "scikit-learn PowerTransformer",
            [("input_float", FloatTensorType([None, None]))],
            target_opset=TARGET_OPSET,
        )
        self.assertIsNotNone(model_onnx)
        dump_data_and_model(data, model, model_onnx, basename="PowerTransformer")

    @unittest.skipIf(PowerTransformer is None, "Problems with import occurred")
    def test_powertransformer_yeo_johnson_combined_with_scaler(self):
        pt = PowerTransformer()
        data = np.array([[1, -2], [3, -2], [-4, 5]], dtype=np.float32)
        model = pt.fit(data)
        model_onnx = convert_sklearn(
            model,
            "scikit-learn PowerTransformer",
            [("input_float", FloatTensorType([None, None]))],
            target_opset=TARGET_OPSET,
        )
        self.assertIsNotNone(model_onnx)
        dump_data_and_model(data, model, model_onnx, basename="PowerTransformer")

    @unittest.skipIf(PowerTransformer is None, "Problems with import occurred")
    def test_powertransformer_box_cox_with_scaler(self):
        pt = PowerTransformer(method="box-cox")
        data = np.array([[1, 2], [3, 2], [4, 5]], dtype=np.float32)
        model = pt.fit(data)
        model_onnx = convert_sklearn(
            model,
            "scikit-learn PowerTransformer",
            [("input_float", FloatTensorType([None, None]))],
            target_opset=TARGET_OPSET,
        )
        self.assertIsNotNone(model_onnx)
        dump_data_and_model(data, model, model_onnx, basename="PowerTransformer")

    @unittest.skipIf(PowerTransformer is None, "Problems with import occurred")
    @unittest.skipIf(
        pv.Version(sklearn.__version__) < pv.Version("1.3.0"), reason="PR #26566"
    )
    def test_powertransformer_zeros(self):
        pt = PowerTransformer()
        data = np.array([[0, 0], [0, 0]], dtype=np.float32)
        model = pt.fit(data)
        model_onnx = convert_sklearn(
            model,
            "scikit-learn PowerTransformer",
            [("input_float", FloatTensorType([None, None]))],
            target_opset=TARGET_OPSET,
        )
        self.assertIsNotNone(model_onnx)
        dump_data_and_model(data, model, model_onnx, basename="PowerTransformer")


if __name__ == "__main__":
    unittest.main()
