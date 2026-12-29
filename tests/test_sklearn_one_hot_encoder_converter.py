# SPDX-License-Identifier: Apache-2.0

"""Tests scikit-learn's OneHotEncoder converter."""

import unittest
from itertools import product
import sys
import packaging.version as pv
import numpy
from numpy.testing import assert_almost_equal
from onnx.defs import onnx_opset_version
import pandas

try:
    from onnx.reference import ReferenceEvaluator
except ImportError:
    ReferenceEvaluator = None
from onnxruntime import InferenceSession, __version__ as ort_version
from onnxruntime.capi.onnxruntime_pybind11_state import Fail as OrtFail
from sklearn import __version__ as sklearn_version
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import make_pipeline, Pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from skl2onnx import convert_sklearn, to_onnx
from skl2onnx.common.data_types import (
    DoubleTensorType,
    FloatTensorType,
    Int32TensorType,
    Int64TensorType,
    StringTensorType,
)
from skl2onnx.algebra.type_helper import guess_initial_types

try:
    # scikit-learn >= 0.22
    from sklearn.utils._testing import ignore_warnings
except ImportError:
    # scikit-learn < 0.22
    from sklearn.utils.testing import ignore_warnings
from test_utils import dump_data_and_model, TARGET_OPSET


def one_hot_encoder_supports_string():
    # pv.Version does not work with development versions
    vers = ".".join(sklearn_version.split(".")[:2])
    return pv.Version(vers) >= pv.Version("0.20.0")


def one_hot_encoder_supports_drop():
    # pv.Version does not work with development versions
    vers = ".".join(sklearn_version.split(".")[:2])
    return pv.Version(vers) >= pv.Version("0.21.0")


def skl12():
    # pv.Version does not work with development versions
    vers = ".".join(sklearn_version.split(".")[:2])
    return pv.Version(vers) >= pv.Version("1.2")


class TestSklearnOneHotEncoderConverter(unittest.TestCase):
    def test_exported_unknown_numeric_categories(self):
        import numpy as np
        from skl2onnx import to_onnx
        from test_utils import InferenceSessionEx

        train = np.array([[-1.0], [0.0], [1.0]], np.float32)
        x = np.array([[-1.75], [0.0], [0.5], [5.0]], np.float32)
        for mode in ("ignore", "infrequent_if_exist"):
            model = OneHotEncoder(handle_unknown=mode).fit(train)
            graph = to_onnx(model, train[:1], target_opset=18)
            result = InferenceSessionEx(graph.SerializeToString()).run(None, {"X": x})[
                0
            ]
            np.testing.assert_array_equal(result, model.transform(x).toarray())

    def test_default_policy_rejects_unknown_numeric_category(self):
        train = numpy.array([[0.0], [1.0]], dtype=numpy.float32)
        known = train[:1]
        unknown = numpy.array([[0.5]], dtype=numpy.float32)
        model = OneHotEncoder().fit(train)
        for opset in (8, 18):
            with self.subTest(opset=opset):
                graph = to_onnx(model, known, target_opset=opset)
                sess = InferenceSession(
                    graph.SerializeToString(), providers=["CPUExecutionProvider"]
                )
                result = sess.run(None, {"X": known})[0]
                numpy.testing.assert_array_equal(
                    result, model.transform(known).toarray()
                )
                with self.assertRaisesRegex(OrtFail, "(?i)unknown category"):
                    sess.run(None, {"X": unknown})

    def test_numeric_unknowns_at_older_opsets(self):
        for dtype in (numpy.float32, numpy.float64):
            train = numpy.array([[0], [1], [-(2**63)]], dtype=dtype)
            model = OneHotEncoder(handle_unknown="ignore").fit(train)
            x = numpy.array(
                [[1], [0.5], [1e20], [-1e20], [-(2**63)], [2**63]], dtype=dtype
            )
            for opset in (7, 8, 18):
                with self.subTest(dtype=dtype, opset=opset):
                    graph = to_onnx(model, train[:1], target_opset=opset)
                    operators = {node.op_type for node in graph.graph.node}
                    self.assertNotIn("ArgMax", operators)
                    self.assertNotIn("OneHotEncoder", operators)
                    sess = InferenceSession(
                        graph.SerializeToString(), providers=["CPUExecutionProvider"]
                    )
                    result = sess.run(None, {"X": x})[0]
                    numpy.testing.assert_array_equal(
                        result, model.transform(x).toarray()
                    )

    @unittest.skipIf(ReferenceEvaluator is None, "requires ONNX reference evaluator")
    def test_opset6_float_category_broadcast(self):
        import onnx

        for dtype in (numpy.float32, numpy.float64):
            train = numpy.array([[1], [2], [3]], dtype=dtype)
            x = numpy.array([[2], [0.5], [1], [3]], dtype=dtype)
            model = OneHotEncoder(handle_unknown="ignore").fit(train)
            graph = to_onnx(model, train[:1], target_opset=6)
            onnx.checker.check_model(graph, full_check=True)
            sub = next(node for node in graph.graph.node if node.op_type == "Sub")
            attrs = {attr.name: attr.i for attr in sub.attribute}
            self.assertEqual((attrs.get("broadcast"), attrs.get("axis")), (1, 1))
            result = ReferenceEvaluator(graph).run(None, {"X": x})[0]
            numpy.testing.assert_array_equal(result, model.transform(x).toarray())

    def test_infrequent_integer_and_string_unknowns(self):
        for dtype, tensor in (
            (numpy.int32, Int32TensorType),
            (numpy.int64, Int64TensorType),
            (str, StringTensorType),
        ):
            train = numpy.array(
                [[1, 4, 1], [1, 4, 2], [2, 4, 3], [3, 4, 4]], dtype=dtype
            )
            data = numpy.array([[1, 4, 1], [2, 4, 2], [9, 9, 9]], dtype=dtype)
            for policy, opset in product(
                ("ignore", "infrequent_if_exist", "error"), (11, 18)
            ):
                with self.subTest(dtype=dtype, policy=policy, opset=opset):
                    model = OneHotEncoder(min_frequency=2, handle_unknown=policy)
                    model.fit(train)
                    graph = convert_sklearn(
                        model,
                        initial_types=[
                            ("A", tensor([None, 1])),
                            ("B", tensor([None, 2])),
                        ],
                        target_opset=opset,
                    )
                    sess = InferenceSession(
                        graph.SerializeToString(), providers=["CPUExecutionProvider"]
                    )
                    if policy == "error":
                        with self.assertRaisesRegex(OrtFail, "(?i)unknown category"):
                            sess.run(None, {"A": data[:, :1], "B": data[:, 1:]})
                        known = data[:-1]
                    else:
                        known = data
                    result = sess.run(None, {"A": known[:, :1], "B": known[:, 1:]})[0]
                    numpy.testing.assert_array_equal(
                        result, model.transform(known).toarray()
                    )
                    self.assertEqual(
                        graph.graph.output[0].type.tensor_type.shape.dim[1].dim_value, 4
                    )

    def test_compact_float_infrequent_codes(self):
        train = numpy.array([[i, 0] for i in range(40)] + [[1, 0]] * 4, numpy.float32)
        data = numpy.array([[1, 0], [2, 0], [39, 0], [0.5, 0]], numpy.float32)
        for policy in ("ignore", "infrequent_if_exist", "error"):
            with self.subTest(policy=policy):
                model = OneHotEncoder(max_categories=2, handle_unknown=policy).fit(
                    train
                )
                graph = convert_sklearn(
                    model,
                    initial_types=[
                        ("A", FloatTensorType([None, 1])),
                        ("B", FloatTensorType([None, 1])),
                    ],
                    target_opset=18,
                )
                for node in graph.graph.node:
                    self.assertNotIn(node.op_type, {"Split", "ReduceSum"})
                    for attr in node.attribute:
                        if attr.name == "cats_int64s":
                            self.assertLessEqual(len(attr.ints), 2)
                sess = InferenceSession(
                    graph.SerializeToString(), providers=["CPUExecutionProvider"]
                )
                if policy == "error":
                    with self.assertRaisesRegex(OrtFail, "(?i)unknown category"):
                        sess.run(None, {"A": data[:, :1], "B": data[:, 1:]})
                    known = data[:-1]
                else:
                    known = data
                result = sess.run(None, {"A": known[:, :1], "B": known[:, 1:]})[0]
                numpy.testing.assert_array_equal(
                    result, model.transform(known).toarray()
                )

    def test_numeric_unknown_with_infrequent_bucket(self):
        train = numpy.array([[0, 2], [1, 2], [1, 2]], numpy.float32)
        x = numpy.array([[0.5, 2.5], [4, 2], [0, 2], [1, 2], [1e20, 2]], numpy.float32)
        policies = ["ignore", "infrequent_if_exist"]
        if pv.Version(sklearn_version).release[:2] >= (1, 6):
            policies.append("warn")
        for policy in policies:
            with self.subTest(policy=policy):
                model = OneHotEncoder(min_frequency=2, handle_unknown=policy).fit(train)
                graph = convert_sklearn(
                    model,
                    initial_types=[
                        ("A", FloatTensorType([None, 1])),
                        ("B", FloatTensorType([None, 1])),
                    ],
                    target_opset=18,
                )
                sess = InferenceSession(
                    graph.SerializeToString(), providers=["CPUExecutionProvider"]
                )
                result = sess.run(None, {"A": x[:, :1], "B": x[:, 1:]})[0]
                numpy.testing.assert_array_equal(result, model.transform(x).toarray())

    @unittest.skipIf(
        pv.Version(ort_version) <= pv.Version("0.4.0"), reason="issues with shapes"
    )
    @unittest.skipIf(
        not one_hot_encoder_supports_string(),
        reason="OneHotEncoder did not have categories_ before 0.20",
    )
    def test_model_one_hot_encoder(self):
        model = OneHotEncoder(categories="auto")
        data = numpy.array(
            [[1, 2, 3], [4, 3, 0], [0, 1, 4], [0, 5, 6]], dtype=numpy.int64
        )
        model.fit(data)
        model_onnx = convert_sklearn(
            model,
            "scikit-learn one-hot encoder",
            [("input", Int64TensorType([None, 3]))],
            target_opset=TARGET_OPSET,
        )
        self.assertTrue(model_onnx is not None)
        dump_data_and_model(
            data, model, model_onnx, basename="SklearnOneHotEncoderInt64-SkipDim1"
        )

    @unittest.skipIf(
        pv.Version(ort_version) <= pv.Version("0.4.0"), reason="issues with shapes"
    )
    @unittest.skipIf(
        not one_hot_encoder_supports_string(),
        reason="OneHotEncoder did not have categories_ before 0.20",
    )
    def test_model_one_hot_encoder_int32(self):
        model = OneHotEncoder(categories="auto")
        data = numpy.array(
            [[1, 2, 3], [4, 3, 0], [0, 1, 4], [0, 5, 6]], dtype=numpy.int32
        )
        model.fit(data)
        model_onnx = convert_sklearn(
            model,
            "scikit-learn one-hot encoder",
            [("input", Int32TensorType([None, 3]))],
            target_opset=TARGET_OPSET,
        )
        str_model_onnx = str(model_onnx)
        assert "int64_data" in str_model_onnx
        self.assertTrue(model_onnx is not None)
        dump_data_and_model(
            data, model, model_onnx, basename="SklearnOneHotEncoderInt32-SkipDim1"
        )

    @unittest.skipIf(
        pv.Version(ort_version) <= pv.Version("0.4.0"), reason="issues with shapes"
    )
    @unittest.skipIf(
        not one_hot_encoder_supports_string(),
        reason="OneHotEncoder did not have categories_ before 0.20",
    )
    @ignore_warnings(category=FutureWarning)
    @unittest.skipIf(not skl12(), reason="sparse_output")
    def test_model_one_hot_encoder_int32_scaler(self):
        model = make_pipeline(
            OneHotEncoder(categories="auto", sparse_output=False), RobustScaler()
        )
        data = numpy.array(
            [[1, 2, 3], [4, 3, 0], [0, 1, 4], [0, 5, 6]], dtype=numpy.int32
        )
        model.fit(data)
        model_onnx = convert_sklearn(
            model,
            "scikit-learn one-hot encoder",
            [("input", Int32TensorType([None, 3]))],
            target_opset=TARGET_OPSET,
        )
        str_model_onnx = str(model_onnx)
        assert "int64_data" in str_model_onnx
        self.assertTrue(model_onnx is not None)
        dump_data_and_model(
            data, model, model_onnx, basename="SklearnOneHotEncoderInt32Scaler-SkipDim1"
        )

    @unittest.skipIf(
        pv.Version(ort_version) <= pv.Version("0.4.0"), reason="issues with shapes"
    )
    @unittest.skipIf(
        not one_hot_encoder_supports_drop(),
        reason="OneHotEncoder does not support drop in scikit versions < 0.21",
    )
    def test_one_hot_encoder_mixed_string_int_drop(self):
        data = [
            ["c0.4", "c0.2", 3],
            ["c1.4", "c1.2", 0],
            ["c0.2", "c2.2", 1],
            ["c0.2", "c2.2", 1],
            ["c0.2", "c2.2", 1],
            ["c0.2", "c2.2", 1],
        ]
        test = [["c0.2", "c2.2", 1]]
        model = OneHotEncoder(categories="auto", drop=["c0.4", "c0.2", 3])
        model.fit(data)
        inputs = [
            ("input1", StringTensorType([None, 2])),
            ("input2", Int64TensorType([None, 1])),
        ]
        model_onnx = convert_sklearn(
            model, "one-hot encoder", inputs, target_opset=TARGET_OPSET
        )
        self.assertTrue(model_onnx is not None)
        dump_data_and_model(
            test,
            model,
            model_onnx,
            verbose=False,
            basename="SklearnOneHotEncoderMixedStringIntDrop",
        )

    @unittest.skipIf(
        pv.Version(ort_version) <= pv.Version("0.4.0"), reason="issues with shapes"
    )
    @unittest.skipIf(
        not one_hot_encoder_supports_string(),
        reason="OneHotEncoder does not support strings in 0.19",
    )
    def test_one_hot_encoder_onecat(self):
        data = [["cat"], ["cat"]]
        model = OneHotEncoder(categories="auto")
        model.fit(data)
        inputs = [("input1", StringTensorType([None, 1]))]
        model_onnx = convert_sklearn(
            model, "one-hot encoder one string cat", inputs, target_opset=TARGET_OPSET
        )
        self.assertTrue(model_onnx is not None)
        dump_data_and_model(
            data, model, model_onnx, basename="SklearnOneHotEncoderOneStringCat"
        )

    @unittest.skipIf(
        pv.Version(ort_version) <= pv.Version("0.4.0"), reason="issues with shapes"
    )
    @unittest.skipIf(
        not one_hot_encoder_supports_string(),
        reason="OneHotEncoder does not support strings in 0.19",
    )
    def test_one_hot_encoder_twocats(self):
        data = [["cat2"], ["cat1"]]
        model = OneHotEncoder(categories="auto")
        model.fit(data)
        inputs = [("input1", StringTensorType([None, 1]))]
        model_onnx = convert_sklearn(
            model, "one-hot encoder two string cats", inputs, target_opset=TARGET_OPSET
        )
        self.assertTrue(model_onnx is not None)
        dump_data_and_model(
            data, model, model_onnx, basename="SklearnOneHotEncoderTwoStringCat"
        )

    @unittest.skipIf(
        pv.Version(ort_version) <= pv.Version("0.4.0"), reason="issues with shapes"
    )
    @unittest.skipIf(
        not one_hot_encoder_supports_drop(),
        reason="OneHotEncoder does not support drop in scikit versions < 0.21",
    )
    def test_one_hot_encoder_string_drop_first(self):
        data = [["Male", "First"], ["Female", "First"], ["Female", "Second"]]
        test_data = [["Male", "Second"]]
        model = OneHotEncoder(drop="first", categories="auto")
        model.fit(data)
        inputs = [
            ("input1", StringTensorType([None, 1])),
            ("input2", StringTensorType([None, 1])),
        ]
        model_onnx = convert_sklearn(
            model, "one-hot encoder", inputs, target_opset=TARGET_OPSET
        )
        self.assertTrue(model_onnx is not None)
        dump_data_and_model(
            test_data, model, model_onnx, basename="SklearnOneHotEncoderStringDropFirst"
        )

    @unittest.skipIf(
        pv.Version(ort_version) <= pv.Version("0.4.0"), reason="issues with shapes"
    )
    @unittest.skipIf(
        not one_hot_encoder_supports_string(),
        reason="OneHotEncoder does not support this in 0.19",
    )
    @ignore_warnings(category=FutureWarning)
    @unittest.skipIf(not skl12(), reason="sparse_output")
    def test_model_one_hot_encoder_list_sparse(self):
        model = OneHotEncoder(
            categories=[[0, 1, 4, 5], [1, 2, 3, 5], [0, 3, 4, 6]], sparse_output=True
        )
        data = numpy.array(
            [[1, 2, 3], [4, 3, 0], [0, 1, 4], [0, 5, 6]], dtype=numpy.int64
        )
        model.fit(data)
        model_onnx = convert_sklearn(
            model,
            "scikit-learn one-hot encoder",
            [("input1", Int64TensorType([None, 3]))],
            target_opset=TARGET_OPSET,
        )
        self.assertTrue(model_onnx is not None)
        dump_data_and_model(
            data, model, model_onnx, basename="SklearnOneHotEncoderCatSparse-SkipDim1"
        )

    @unittest.skipIf(
        pv.Version(ort_version) <= pv.Version("0.4.0"), reason="issues with shapes"
    )
    @unittest.skipIf(
        not one_hot_encoder_supports_string(),
        reason="OneHotEncoder does not support this in 0.19",
    )
    @ignore_warnings(category=FutureWarning)
    @unittest.skipIf(not skl12(), reason="sparse_output")
    def test_model_one_hot_encoder_list_dense(self):
        model = OneHotEncoder(
            categories=[[0, 1, 4, 5], [1, 2, 3, 5], [0, 3, 4, 6]], sparse_output=False
        )
        data = numpy.array(
            [[1, 2, 3], [4, 3, 0], [0, 1, 4], [0, 5, 6]], dtype=numpy.int64
        )
        model.fit(data)
        model_onnx = convert_sklearn(
            model,
            "scikit-learn one-hot encoder",
            [("input", Int64TensorType([None, 3]))],
            target_opset=TARGET_OPSET,
        )
        self.assertTrue(model_onnx is not None)
        dump_data_and_model(
            data, model, model_onnx, basename="SklearnOneHotEncoderCatDense-SkipDim1"
        )

    @unittest.skipIf(
        pv.Version(ort_version) <= pv.Version("0.4.0"), reason="issues with shapes"
    )
    @unittest.skipIf(
        not one_hot_encoder_supports_drop(),
        reason="OneHotEncoder does not support drop in scikit versions < 0.21",
    )
    def test_one_hot_encoder_int_drop(self):
        data = [
            [1, 2, 3],
            [4, 1, 0],
            [0, 2, 1],
            [2, 2, 1],
            [0, 4, 0],
            [0, 3, 3],
        ]
        test = numpy.array([[2, 2, 1], [4, 2, 1]], dtype=numpy.int64)
        model = OneHotEncoder(categories="auto", drop=[0, 1, 3], dtype=numpy.float32)
        model.fit(data)
        inputs = [
            ("input1", Int64TensorType([None, 3])),
        ]
        model_onnx = convert_sklearn(
            model, "one-hot encoder", inputs, target_opset=TARGET_OPSET
        )
        self.assertTrue(model_onnx is not None)
        dump_data_and_model(
            test, model, model_onnx, basename="SklearnOneHotEncoderIntDrop"
        )

    @unittest.skipIf(
        pv.Version(ort_version) <= pv.Version("0.4.0"), reason="issues with shapes"
    )
    @unittest.skipIf(
        not one_hot_encoder_supports_drop(),
        reason="OneHotEncoder does not support drop in scikit versions < 0.21",
    )
    def test_one_hot_encoder_int_drop_first(self):
        data = [
            [1, 2, 3],
            [4, 1, 0],
            [0, 2, 1],
            [2, 2, 1],
            [0, 4, 0],
            [0, 3, 3],
        ]
        test = numpy.array([[2, 2, 1], [1, 3, 3]], dtype=numpy.int64)
        model = OneHotEncoder(categories="auto", drop="first", dtype=numpy.int64)
        model.fit(data)
        inputs = [
            ("input1", Int64TensorType([None, 3])),
        ]
        model_onnx = convert_sklearn(
            model, "one-hot encoder", inputs, target_opset=TARGET_OPSET
        )
        self.assertTrue(model_onnx is not None)
        dump_data_and_model(
            test, model, model_onnx, basename="SklearnOneHotEncoderIntDropFirst"
        )

    @unittest.skipIf(
        pv.Version(ort_version) <= pv.Version("0.4.0"), reason="issues with shapes"
    )
    @unittest.skipIf(
        not one_hot_encoder_supports_drop(),
        reason="OneHotEncoder does not support drop in scikit versions < 0.21",
    )
    def test_one_hot_encoder_string_drop_first_2(self):
        data = [["Male", "First"], ["Female", "First"], ["Female", "Second"]]
        model = OneHotEncoder(drop="first")
        model.fit(data)
        inputs = [
            ("input", StringTensorType([None, 2])),
        ]
        model_onnx = convert_sklearn(
            model, "one-hot encoder", inputs, target_opset=TARGET_OPSET
        )
        self.assertTrue(model_onnx is not None)
        dump_data_and_model(
            data, model, model_onnx, basename="SklearnOneHotEncoderStringDropFirst2"
        )

    def _shape_inference(self, engine):
        cat_columns_openings = ["cat_1", "cat_2"]
        num_columns_openings = ["num_1", "num_2", "num_3", "num_4"]

        regression_aperturas = LinearRegression()

        numeric_transformer = SimpleImputer(strategy="median")
        categorical_transformer = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="constant", fill_value=-1)),
                ("onehot", OneHotEncoder(handle_unknown="ignore")),
            ]
        )

        preprocessor = ColumnTransformer(
            transformers=[
                ("num", numeric_transformer, num_columns_openings),
                ("cat", categorical_transformer, cat_columns_openings),
            ]
        )

        model = Pipeline(
            steps=[("preprocessor", preprocessor), ("regressor", regression_aperturas)]
        )

        # Create sample df
        num_data = numpy.random.rand(100, 4)
        cat_data = numpy.random.randint(11, size=(100, 2))
        df = pandas.DataFrame(
            numpy.hstack((num_data, cat_data)),
            columns=["num_1", "num_2", "num_3", "num_4", "cat_1", "cat_2"],
        )
        df[num_columns_openings] = df[num_columns_openings].astype(float)
        df[cat_columns_openings] = df[cat_columns_openings].astype(int)
        df["target"] = numpy.random.rand(100)
        df["target"] = df["target"].astype(float)
        X = df.drop("target", axis=1)
        y = df["target"]
        model.fit(X, y)
        X = X[:10]
        expected = model.predict(X).reshape((-1, 1))

        initial_type = [
            ("num_1", FloatTensorType([None, 1])),
            ("num_2", FloatTensorType([None, 1])),
            ("num_3", FloatTensorType([None, 1])),
            ("num_4", FloatTensorType([None, 1])),
            ("cat_1", Int64TensorType([None, 1])),
            ("cat_2", Int64TensorType([None, 1])),
        ]

        model_onnx = convert_sklearn(
            model, initial_types=initial_type, target_opset=TARGET_OPSET
        )
        if TARGET_OPSET < 19:
            model_onnx.ir_version = 8

        feeds = dict(
            [
                ("num_1", X.iloc[:, 0:1].values.astype(numpy.float32)),
                ("num_2", X.iloc[:, 1:2].values.astype(numpy.float32)),
                ("num_3", X.iloc[:, 2:3].values.astype(numpy.float32)),
                ("num_4", X.iloc[:, 3:4].values.astype(numpy.float32)),
                ("cat_1", X.iloc[:, 4:5].values.astype(numpy.int64)),
                ("cat_2", X.iloc[:, 5:6].values.astype(numpy.int64)),
            ]
        )

        # onnxruntime
        if engine == "onnxruntime":
            ref = InferenceSession(
                model_onnx.SerializeToString(), providers=["CPUExecutionProvider"]
            )
        else:
            ref = ReferenceEvaluator(model_onnx)

        res = ref.run(None, feeds)
        self.assertEqual(1, len(res))
        self.assertEqual(expected.shape, res[0].shape)
        assert_almost_equal(expected, res[0])

    @unittest.skipIf(
        onnx_opset_version() < 19, reason="missing ops in reference implementation"
    )
    @ignore_warnings(category=RuntimeWarning)
    @unittest.skipIf(sys.platform == "darwin", "interesting discrepancy")
    def test_shape_inference_onnx(self):
        self._shape_inference("onnx")

    @unittest.skipIf(
        onnx_opset_version() < 19, reason="missing ops in reference implementation"
    )
    @ignore_warnings(category=RuntimeWarning)
    @unittest.skipIf(sys.platform == "darwin", "interesting discrepancy")
    def test_shape_inference_onnxruntime(self):
        self._shape_inference("onnxruntime")

    @unittest.skipIf(not skl12(), reason="sparse output not available")
    def test_min_frequency(self):
        data = pandas.DataFrame(
            [
                dict(CAT1="aa", CAT2="ba", num1=0.5, num2=0.6, y=0),
                dict(CAT1="ab", CAT2="bb", num1=0.4, num2=0.8, y=1),
                dict(CAT1="ac", CAT2="bb", num1=0.4, num2=0.8, y=1),
                dict(CAT1="ab", CAT2="bc", num1=0.5, num2=0.56, y=0),
                dict(CAT1="ab", CAT2="bd", num1=0.55, num2=0.56, y=1),
                dict(CAT1="ab", CAT2="bd", num1=0.35, num2=0.86, y=0),
                dict(CAT1="ab", CAT2="bd", num1=0.5, num2=0.68, y=1),
            ]
        )
        cat_cols = ["CAT1", "CAT2"]
        train_data = data.drop("y", axis=1)
        for c in train_data.columns:
            if c not in cat_cols:
                train_data[c] = train_data[c].astype(numpy.float32)

        pipe = Pipeline(
            [
                (
                    "preprocess",
                    ColumnTransformer(
                        transformers=[
                            (
                                "cat",
                                Pipeline(
                                    [
                                        (
                                            "onehot",
                                            OneHotEncoder(
                                                min_frequency=2,
                                                sparse_output=False,
                                                handle_unknown="ignore",
                                            ),
                                        )
                                    ]
                                ),
                                cat_cols,
                            )
                        ],
                        remainder="passthrough",
                    ),
                ),
            ]
        )
        pipe.fit(train_data, data["y"])

        init = guess_initial_types(train_data, None)
        self.assertEqual([i[0] for i in init], "CAT1 CAT2 num1 num2".split())
        for t in init:
            self.assertEqual(t[1].shape, [None, 1])
        onx2 = to_onnx(pipe, initial_types=init, target_opset=TARGET_OPSET)
        sess2 = InferenceSession(
            onx2.SerializeToString(), providers=["CPUExecutionProvider"]
        )

        inputs = {c: train_data[[c]].values for c in train_data.columns}
        got2 = sess2.run(None, inputs)

        expected = pipe.transform(train_data)
        assert_almost_equal(expected, got2[0])

    @unittest.skipIf(
        not one_hot_encoder_supports_drop(),
        reason="OneHotEncoder does not support drop in scikit versions < 0.21",
    )
    def test_one_hot_encoder_drop_if_binary(self):
        data = [
            ["c0.4", "c0.2", 0],
            ["c1.4", "c1.2", 0],
            ["c0.2", "c2.2", 1],
            ["c0.2", "c2.2", 1],
            ["c0.2", "c2.2", 1],
            ["c0.2", "c2.2", 1],
        ]
        test = [["c0.2", "c2.2", 1]]
        model = OneHotEncoder(categories="auto", drop="if_binary")
        model.fit(data)
        inputs = [
            ("input1", StringTensorType([None, 2])),
            ("input2", Int64TensorType([None, 1])),
        ]
        model_onnx = convert_sklearn(
            model, "one-hot encoder", inputs, target_opset=TARGET_OPSET
        )
        self.assertTrue(model_onnx is not None)
        dump_data_and_model(
            test,
            model,
            model_onnx,
            verbose=False,
            basename="SklearnOneHotEncoderMixedStringIntDrop",
        )

    @unittest.skipIf(
        not skl12(), reason="min_frequency / max_categories require scikit-learn >= 1.2"
    )
    def test_single_input_infrequent_categories(self):
        import onnx

        # Single-column input (issue #1026)
        train_1d = numpy.array(["a", "a", "b", "b", "c"]).reshape(-1, 1)
        test_1d = numpy.array(["a", "b", "c", "d"]).reshape(-1, 1)
        model_1d = OneHotEncoder(
            sparse_output=False,
            handle_unknown="infrequent_if_exist",
            max_categories=2,
        ).fit(train_1d)
        onx_1d = convert_sklearn(
            model_1d,
            initial_types=[("catfeat", StringTensorType(shape=[None, 1]))],
            target_opset=TARGET_OPSET,
        )
        onnx.checker.check_model(onx_1d, full_check=True)
        expected_1d = model_1d.transform(test_1d)
        self.assertEqual(
            onx_1d.graph.output[0].type.tensor_type.shape.dim[1].dim_value,
            expected_1d.shape[1],
        )
        sess_1d = InferenceSession(
            onx_1d.SerializeToString(), providers=["CPUExecutionProvider"]
        )
        got_1d = sess_1d.run(None, {"catfeat": test_1d})[0]
        numpy.testing.assert_array_equal(got_1d, expected_1d)

        # Single multi-column 2D input across dtypes, policies, and opsets
        for dtype, tensor in (
            (numpy.int32, Int32TensorType),
            (numpy.int64, Int64TensorType),
            (str, StringTensorType),
            (numpy.float32, FloatTensorType),
            (numpy.float64, DoubleTensorType),
        ):
            train = numpy.array(
                [[1, 4, 1], [1, 4, 2], [2, 4, 3], [3, 4, 4]], dtype=dtype
            )
            data = numpy.array([[1, 4, 1], [2, 4, 2], [9, 9, 9]], dtype=dtype)
            for policy, opset in product(
                ("ignore", "infrequent_if_exist", "error"), (11, 18)
            ):
                with self.subTest(dtype=dtype, policy=policy, opset=opset):
                    model = OneHotEncoder(
                        min_frequency=2, handle_unknown=policy, sparse_output=False
                    ).fit(train)
                    graph = convert_sklearn(
                        model,
                        initial_types=[("X", tensor([None, 3]))],
                        target_opset=opset,
                    )
                    onnx.checker.check_model(graph, full_check=True)
                    sess = InferenceSession(
                        graph.SerializeToString(), providers=["CPUExecutionProvider"]
                    )
                    if policy == "error":
                        with self.assertRaisesRegex(OrtFail, "(?i)unknown category"):
                            sess.run(None, {"X": data})
                        known = data[:-1]
                    else:
                        known = data
                    result = sess.run(None, {"X": known})[0]
                    numpy.testing.assert_array_equal(result, model.transform(known))
                    self.assertEqual(
                        graph.graph.output[0].type.tensor_type.shape.dim[1].dim_value, 4
                    )

        # Integer output dtype and Pipeline / ColumnTransformer wrapping single-input OHE
        train_ct = numpy.array([["a", "x"], ["a", "y"], ["b", "y"], ["c", "z"]])
        test_ct = numpy.array([["a", "x"], ["b", "z"], ["unseen", "unseen"]])
        pipe = Pipeline(
            [
                (
                    "ct",
                    ColumnTransformer(
                        [
                            (
                                "ohe",
                                OneHotEncoder(
                                    min_frequency=2,
                                    handle_unknown="infrequent_if_exist",
                                    dtype=numpy.int64,
                                    sparse_output=False,
                                ),
                                [0, 1],
                            )
                        ]
                    ),
                )
            ]
        ).fit(train_ct)
        onx_pipe = to_onnx(pipe, train_ct[:1], target_opset=TARGET_OPSET)
        onnx.checker.check_model(onx_pipe, full_check=True)
        sess_pipe = InferenceSession(
            onx_pipe.SerializeToString(), providers=["CPUExecutionProvider"]
        )
        got_pipe = sess_pipe.run(None, {"X": test_ct})[0]
        expected_pipe = pipe.transform(test_ct)
        self.assertEqual(got_pipe.dtype, numpy.int64)
        numpy.testing.assert_array_equal(got_pipe, expected_pipe)

        # Opset 7 with all-infrequent feature + infrequent_if_exist
        train_rare = numpy.array([["a"], ["b"], ["c"]])
        model_rare = OneHotEncoder(
            min_frequency=2, handle_unknown="infrequent_if_exist", sparse_output=False
        ).fit(train_rare)
        onx_op7 = convert_sklearn(
            model_rare,
            initial_types=[("X", StringTensorType([None, 1]))],
            target_opset=7,
        )
        onnx.checker.check_model(onx_op7, full_check=True)
        sess_op7 = InferenceSession(
            onx_op7.SerializeToString(), providers=["CPUExecutionProvider"]
        )
        got_op7 = sess_op7.run(None, {"X": numpy.array([["a"], ["unseen"]])})[0]
        numpy.testing.assert_array_equal(
            got_op7, model_rare.transform(numpy.array([["a"], ["unseen"]]))
        )

    @unittest.skipIf(
        not skl12(), reason="min_frequency / max_categories require scikit-learn >= 1.2"
    )
    @ignore_warnings(category=UserWarning)
    def test_infrequent_categories_with_drop(self):
        import onnx

        # Feature 1 has infrequent 'x' at index 0 before frequent 'y', 'z',
        # so drop_idx_[1] != _drop_idx_after_grouping[1].
        train = numpy.array(
            [
                ["a", "x", "p"],
                ["a", "y", "p"],
                ["b", "y", "q"],
                ["a", "z", "r"],
                ["a", "z", "s"],
                ["c", "z", "t"],
            ]
        )
        test = numpy.array(
            [
                ["a", "x", "p"],
                ["b", "y", "q"],
                ["c", "z", "t"],
                ["unseen", "unseen", "unseen"],
            ]
        )
        for drop, policy, opset in product(
            ("first", "if_binary", ["a", "z", "p"]),
            ("ignore", "infrequent_if_exist", "error"),
            (11, 18),
        ):
            with self.subTest(drop=drop, policy=policy, opset=opset):
                model = OneHotEncoder(
                    min_frequency=2,
                    drop=drop,
                    handle_unknown=policy,
                    sparse_output=False,
                ).fit(train)
                onx = to_onnx(model, train[:1], target_opset=opset)
                onnx.checker.check_model(onx, full_check=True)
                sess = InferenceSession(
                    onx.SerializeToString(), providers=["CPUExecutionProvider"]
                )
                if policy == "error":
                    with self.assertRaisesRegex(OrtFail, "(?i)unknown category"):
                        sess.run(None, {"X": test})
                    sample = test[:-1]
                else:
                    sample = test
                expected = model.transform(sample)
                self.assertEqual(
                    onx.graph.output[0].type.tensor_type.shape.dim[1].dim_value,
                    expected.shape[1],
                )
                got = sess.run(None, {"X": sample})[0]
                numpy.testing.assert_array_equal(got, expected)

        # Float32 and float64 inputs with infrequent categories + drop='first'
        for dtype in (numpy.float32, numpy.float64):
            with self.subTest(dtype=dtype):
                train_f = numpy.array(
                    [[1, 10], [1, 20], [2, 20], [1, 30], [1, 30], [3, 30]],
                    dtype=dtype,
                )
                test_f = numpy.array([[1, 10], [2, 20], [3, 30], [99, 99]], dtype=dtype)
                model_f = OneHotEncoder(
                    min_frequency=2,
                    drop="first",
                    handle_unknown="infrequent_if_exist",
                    sparse_output=False,
                ).fit(train_f)
                onx_f = to_onnx(model_f, train_f[:1], target_opset=TARGET_OPSET)
                onnx.checker.check_model(onx_f, full_check=True)
                expected_f = model_f.transform(test_f)
                self.assertEqual(
                    onx_f.graph.output[0].type.tensor_type.shape.dim[1].dim_value,
                    expected_f.shape[1],
                )
                sess_f = InferenceSession(
                    onx_f.SerializeToString(), providers=["CPUExecutionProvider"]
                )
                got_f = sess_f.run(None, {"X": test_f})[0]
                numpy.testing.assert_array_equal(got_f, expected_f)

        # Multi-input where one feature has all infrequent categories + drop='first'
        train_mix = numpy.array([["a", "x"], ["b", "x"], ["c", "y"], ["d", "y"]])
        model_mix = OneHotEncoder(
            min_frequency=2,
            drop="first",
            handle_unknown="ignore",
            sparse_output=False,
        ).fit(train_mix)
        onx_mix = convert_sklearn(
            model_mix,
            initial_types=[
                ("A", StringTensorType([None, 1])),
                ("B", StringTensorType([None, 1])),
            ],
            target_opset=TARGET_OPSET,
        )
        onnx.checker.check_model(onx_mix, full_check=True)
        expected_mix = model_mix.transform(train_mix)
        self.assertEqual(
            onx_mix.graph.output[0].type.tensor_type.shape.dim[1].dim_value,
            expected_mix.shape[1],
        )
        sess_mix = InferenceSession(
            onx_mix.SerializeToString(), providers=["CPUExecutionProvider"]
        )
        got_mix = sess_mix.run(None, {"A": train_mix[:, :1], "B": train_mix[:, 1:]})[0]
        numpy.testing.assert_array_equal(got_mix, expected_mix)

        # All features all-infrequent + drop='first' -> 0 output columns across opsets
        train_zero = numpy.array([["a"], ["b"], ["c"]])
        model_zero = OneHotEncoder(
            min_frequency=2,
            drop="first",
            handle_unknown="infrequent_if_exist",
            sparse_output=False,
        ).fit(train_zero)
        for opset in (7, 11, 18):
            with self.subTest(all_dropped_opset=opset):
                onx_zero = convert_sklearn(
                    model_zero,
                    initial_types=[("X", StringTensorType([None, 1]))],
                    target_opset=opset,
                )
                onnx.checker.check_model(onx_zero, full_check=True)
                expected_zero = model_zero.transform(train_zero)
                self.assertEqual(
                    onx_zero.graph.output[0].type.tensor_type.shape.dim[1].dim_value,
                    0,
                )
                sess_zero = InferenceSession(
                    onx_zero.SerializeToString(), providers=["CPUExecutionProvider"]
                )
                got_zero = sess_zero.run(None, {"X": train_zero})[0]
                self.assertEqual(got_zero.shape, expected_zero.shape)
                numpy.testing.assert_array_equal(got_zero, expected_zero)


if __name__ == "__main__":
    import logging

    for name in ["skl2onnx"]:
        log = logging.getLogger(name)
        log.setLevel(logging.ERROR)
    # TestSklearnOneHotEncoderConverter().test_min_frequency()
    # TestSklearnOneHotEncoderConverter().test_one_hot_encoder_drop_if_binary()
    unittest.main(verbosity=2)
