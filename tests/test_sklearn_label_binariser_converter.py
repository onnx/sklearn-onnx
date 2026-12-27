# SPDX-License-Identifier: Apache-2.0

"""
Tests scikit-learn's Label Binariser converter.
"""

import unittest
import numpy as np
from numpy.testing import assert_almost_equal
from sklearn.preprocessing import LabelBinarizer
from onnxruntime import InferenceSession
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import Int64TensorType
from test_utils import dump_data_and_model, TARGET_OPSET


class TestSklearnLabelBinariser(unittest.TestCase):
    def test_exported_indicator_values(self):
        from skl2onnx import to_onnx
        from test_utils import InferenceSessionEx

        cases = [
            (np.array([0, 1, 0]), 1, 0),
            (np.array([7, 7, 7]), 1, 0),
            (np.array([7, 7, 7]), 5, -2),
            (np.array([1, 2, 3]), 16777217, -16777217),
            (np.array([[0, 1], [1, 0], [1, 1]]), 1, -2),
            (np.array([[0, 2], [2, 0]]), 1, -2),
        ]
        for values, positive, negative in cases:
            x = values.astype(np.int64)
            model = LabelBinarizer(pos_label=positive, neg_label=negative).fit(x)
            graph = to_onnx(model, x[:1], target_opset=18)
            result = InferenceSessionEx(graph.SerializeToString()).run(None, {"X": x})[
                0
            ]
            expected = model.transform(x)
            shape = graph.graph.output[0].type.tensor_type.shape
            self.assertEqual(shape.dim[1].dim_value, expected.shape[1])
            np.testing.assert_array_equal(result, expected)

    def test_model_label_binariser_default(self):
        X = np.array([1, 2, 6, 4, 2])
        model = LabelBinarizer().fit(X)
        model_onnx = convert_sklearn(
            model,
            "scikit-learn label binariser",
            [("input", Int64TensorType([None]))],
            target_opset=TARGET_OPSET,
        )
        self.assertTrue(model_onnx is not None)
        dump_data_and_model(
            X.astype(np.int64),
            model,
            model_onnx,
            basename="SklearnLabelBinariserDefault",
        )

    def test_model_label_binariser_neg_label(self):
        X = np.array([1, 2, 6, 4, 2])
        model = LabelBinarizer(neg_label=-101).fit(X)
        model_onnx = convert_sklearn(
            model,
            "scikit-learn label binariser",
            [("input", Int64TensorType([None]))],
            target_opset=TARGET_OPSET,
        )
        self.assertTrue(model_onnx is not None)
        dump_data_and_model(
            X.astype(np.int64),
            model,
            model_onnx,
            basename="SklearnLabelBinariserNegLabel",
        )

    def test_model_label_binariser_pos_label(self):
        X = np.array([1, 2, 6, 4, 2])
        model = LabelBinarizer(pos_label=123).fit(X)
        model_onnx = convert_sklearn(
            model,
            "scikit-learn label binariser",
            [("input", Int64TensorType([None]))],
            target_opset=TARGET_OPSET,
        )
        self.assertTrue(model_onnx is not None)
        dump_data_and_model(
            X.astype(np.int64),
            model,
            model_onnx,
            basename="SklearnLabelBinariserPosLabel",
        )

    def test_model_label_binariser_neg_pos_label(self):
        X = np.array([1, 2, 6, 4, 2])
        model = LabelBinarizer(neg_label=10, pos_label=20).fit(X)
        model_onnx = convert_sklearn(
            model,
            "scikit-learn label binariser",
            [("input", Int64TensorType([None]))],
            target_opset=TARGET_OPSET,
        )
        self.assertTrue(model_onnx is not None)
        dump_data_and_model(
            X.astype(np.int64),
            model,
            model_onnx,
            basename="SklearnLabelBinariserNegPosLabel",
        )

    def test_model_label_binariser_binary_labels(self):
        X = np.array([1, 0, 0, 0, 1])
        model = LabelBinarizer().fit(X)
        model_onnx = convert_sklearn(
            model,
            "scikit-learn label binariser",
            [("input", Int64TensorType([None]))],
            target_opset=TARGET_OPSET,
        )
        self.assertTrue(model_onnx is not None)
        dump_data_and_model(
            X.astype(np.int64),
            model,
            model_onnx,
            basename="SklearnLabelBinariserBinaryLabels",
        )

    def test_model_label_binariser_2d(self):
        X1 = np.array([[0, 1, 1], [1, 0, 0]], dtype=np.int64)
        model = LabelBinarizer().fit(X1)
        onnx_fs = convert_sklearn(
            model,
            "lb",
            [("float_input", Int64TensorType([None, X1.shape[1]]))],
            target_opset=TARGET_OPSET,
        )
        sess = InferenceSession(
            onnx_fs.SerializeToString(), providers=["CPUExecutionProvider"]
        )

        res = sess.run(None, input_feed={"float_input": X1})
        exp = model.transform(X1)
        got = res[0]
        assert_almost_equal(exp, got)


if __name__ == "__main__":
    unittest.main()
