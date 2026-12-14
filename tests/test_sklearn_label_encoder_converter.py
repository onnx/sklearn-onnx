# SPDX-License-Identifier: Apache-2.0

"""Tests scikit-LabelEncoder converter"""

import unittest
import packaging.version as pv
import numpy as np
from onnxruntime import InferenceSession, __version__ as ort_version
from sklearn.preprocessing import LabelEncoder
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import (
    BooleanTensorType,
    FloatTensorType,
    Int32TensorType,
    Int64TensorType,
    StringTensorType,
    UInt8TensorType,
)
from test_utils import dump_data_and_model, TARGET_OPSET

ort_version = ".".join(ort_version.split(".")[:2])


class TestSklearnLabelEncoderConverter(unittest.TestCase):
    def test_integral_label_inputs(self):
        for dtype, tensor_type, fit_dtype in [
            (np.bool_, BooleanTensorType, np.bool_),
            (np.int32, Int32TensorType, np.int32),
            (np.int32, Int32TensorType, np.float64),
            (np.uint8, UInt8TensorType, np.uint8),
        ]:
            with self.subTest(dtype=dtype, fit_dtype=fit_dtype):
                data = np.array([255, 0, 1, 255], dtype=dtype)
                model = LabelEncoder().fit(data.astype(fit_dtype))
                converted = convert_sklearn(
                    model,
                    initial_types=[("input", tensor_type([None]))],
                    target_opset=TARGET_OPSET,
                )
                session = InferenceSession(
                    converted.SerializeToString(), providers=["CPUExecutionProvider"]
                )
                actual = session.run(None, {"input": data})[0]
                np.testing.assert_array_equal(actual, model.transform(data))

    @unittest.skipIf(
        pv.Version(ort_version) < pv.Version("0.3.0"), reason="onnxruntime too old"
    )
    def test_model_label_encoder(self):
        model = LabelEncoder()
        data = ["str3", "str2", "str0", "str1", "str3"]
        model.fit(data)
        model_onnx = convert_sklearn(
            model,
            "scikit-learn label encoder",
            [("input", StringTensorType([None]))],
            target_opset=TARGET_OPSET,
        )
        self.assertTrue(model_onnx is not None)
        self.assertTrue(model_onnx.graph.node is not None)
        if model_onnx.ir_version >= 7 and TARGET_OPSET < 12:
            raise AssertionError("Incompatbilities")
        dump_data_and_model(
            np.array(data), model, model_onnx, basename="SklearnLabelEncoder"
        )

    @unittest.skipIf(
        pv.Version(ort_version) < pv.Version("0.3.0"), reason="onnxruntime too old"
    )
    def test_model_label_encoder_float(self):
        model = LabelEncoder()
        data = np.array([1.2, 3.4, 5.4, 1.2], dtype=np.float32)
        model.fit(data)
        model_onnx = convert_sklearn(
            model,
            "scikit-learn label encoder",
            [("input", FloatTensorType([None]))],
            target_opset=TARGET_OPSET,
        )
        self.assertTrue(model_onnx is not None)
        self.assertTrue(model_onnx.graph.node is not None)
        if model_onnx.ir_version >= 7 and TARGET_OPSET < 12:
            raise AssertionError("Incompatbilities")
        dump_data_and_model(
            data, model, model_onnx, basename="SklearnLabelEncoderFloat"
        )

    @unittest.skipIf(
        pv.Version(ort_version) < pv.Version("0.3.0"), reason="onnxruntime too old"
    )
    @unittest.skipIf(TARGET_OPSET < 12, reason="not available")
    def test_model_label_encoder_int(self):
        model = LabelEncoder()
        data = np.array([10, 3, 5, -34, 0], dtype=np.int64)
        model.fit(data)
        for op in sorted(set([9, 10, 11, 12, TARGET_OPSET])):
            if op > TARGET_OPSET:
                continue
            with self.subTest(opset=op):
                model_onnx = convert_sklearn(
                    model,
                    "scikit-learn label encoder",
                    [("input", Int64TensorType([None]))],
                    target_opset=op,
                )
                self.assertTrue(model_onnx is not None)
                self.assertTrue(model_onnx.graph.node is not None)
                if model_onnx.ir_version >= 7 and TARGET_OPSET < 12:
                    raise AssertionError("Incompatbilities")
                dump_data_and_model(
                    data, model, model_onnx, basename="SklearnLabelEncoderInt"
                )


if __name__ == "__main__":
    unittest.main()
