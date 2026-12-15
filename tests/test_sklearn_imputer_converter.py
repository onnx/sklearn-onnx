# SPDX-License-Identifier: Apache-2.0

"""
Tests scikit-imputer converter.
"""

import unittest
import packaging.version as pv
import numpy as np
import pandas as pd
from numpy.testing import assert_almost_equal
import sklearn
from sklearn.tree import DecisionTreeRegressor
from sklearn.pipeline import Pipeline

try:
    from sklearn.preprocessing import Imputer
except ImportError:
    Imputer = None

try:
    from sklearn.impute import SimpleImputer
except ImportError:
    # changed in 0.20
    SimpleImputer = None

try:
    from sklearn.impute import IterativeImputer
except ImportError:
    IterativeImputer = None

from onnxruntime import __version__ as ort_version

from skl2onnx.sklapi import CastTransformer
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import (
    DoubleTensorType,
    FloatTensorType,
    Int64TensorType,
    StringTensorType,
)
from test_utils import (
    dump_data_and_model,
    TARGET_OPSET,
    InferenceSessionEx as InferenceSession,
)

skl_ver = ".".join(sklearn.__version__.split(".")[:2])
ort_version = ort_version.split("+")[0]


class TestSklearnImputerConverter(unittest.TestCase):
    def test_empty_training_columns(self):
        X = np.array([[0, np.nan, 1], [2, np.nan, 3]], dtype=np.float32)
        query = np.array([[np.nan, 7, np.nan], [4, np.nan, 8]], dtype=np.float32)
        for train, keep, strategy in [
            (X, False, "mean"),
            (X, True, "mean"),
            (np.full_like(X, np.nan), False, "mean"),
            (X, False, "constant"),
        ]:
            if keep and pv.Version(skl_ver) < pv.Version("1.2"):
                continue
            with self.subTest(keep=keep, strategy=strategy, train=train.tolist()):
                model = SimpleImputer(strategy=strategy)
                if keep:
                    model.set_params(keep_empty_features=True)
                model.fit(train)
                graph = convert_sklearn(
                    model,
                    initial_types=[("X", FloatTensorType([None, 3]))],
                    target_opset=TARGET_OPSET,
                )
                session = InferenceSession(
                    graph.SerializeToString(), providers=["CPUExecutionProvider"]
                )
                actual = session.run(None, {"X": query})[0]
                expected = model.transform(query)
                width = graph.graph.output[0].type.tensor_type.shape.dim[1]
                self.assertTrue(width.HasField("dim_value"))
                self.assertEqual(width.dim_value, expected.shape[1])
                np.testing.assert_array_equal(actual, expected)

    def test_empty_string_training_column(self):
        train = [["a", "?", "b"], ["c", "?", "b"]]
        query = [["?", "present", "?"], ["c", "?", "a"]]
        model = SimpleImputer(strategy="most_frequent", missing_values="?").fit(train)
        graph = convert_sklearn(
            model,
            initial_types=[("input", StringTensorType([None, 3]))],
            target_opset=TARGET_OPSET,
        )
        self._check_outputs_strings(model, graph, query)

    def _check_outputs_ints(self, model, model_onnx, data):
        sess = InferenceSession(
            model_onnx.SerializeToString(), providers=["CPUExecutionProvider"]
        )
        idata = {"input": np.array(data).astype(np.int64)}
        res = sess.run(None, idata)[0]
        exp = model.transform(data)
        assert_almost_equal(res, exp)

    def _check_outputs_floats(self, model, model_onnx, data):
        sess = InferenceSession(
            model_onnx.SerializeToString(), providers=["CPUExecutionProvider"]
        )
        idata = {"input": np.array(data).astype(np.float32)}
        res = sess.run(None, idata)[0]
        exp = model.transform(data)
        assert_almost_equal(res, exp)

    def _check_outputs_strings(self, model, model_onnx, data, verbose=0):
        idata = {"input": np.array(data).astype(np.str_)}
        sess = InferenceSession(
            model_onnx.SerializeToString(),
            providers=["CPUExecutionProvider"],
            verbose=verbose,
        )
        res = sess.run(None, idata)[0]
        exp = model.transform(data)
        if list(exp.ravel()) != list(res.ravel()):
            raise AssertionError("Unexpected output expected %r != %r." % (exp, res))

    @unittest.skipIf(Imputer is None, reason="Imputer removed in 0.21")
    def test_imputer_float_inputs(self):
        model = Imputer(missing_values="NaN", strategy="mean", axis=0)
        data = [[1, 2], [np.nan, 3], [7, 6]]
        model.fit(data)

        model_onnx = convert_sklearn(
            model, "scikit-learn imputer", [("input", FloatTensorType([None, 2]))]
        )
        self.assertTrue(model_onnx.graph.node is not None)

        # should contain only node
        self.assertEqual(len(model_onnx.graph.node), 1)

        # last node should contain the Imputer
        outputs = model_onnx.graph.output
        self.assertEqual(len(outputs), 1)
        self.assertEqual(outputs[0].type.tensor_type.shape.dim[-1].dim_value, 2)
        dump_data_and_model(
            np.array(data, dtype=np.float32),
            model,
            model_onnx,
            basename="SklearnImputerMeanFloat32",
        )

    @unittest.skipIf(SimpleImputer is None, reason="SimpleImputer changed in 0.20")
    def test_simple_imputer_float_inputs(self):
        model = SimpleImputer(strategy="mean", fill_value="nan")
        data = [[1, 2], [np.nan, 3], [7, 6]]
        model.fit(data)

        model_onnx = convert_sklearn(
            model,
            "scikit-learn simple imputer",
            [("input", FloatTensorType([None, 2]))],
            target_opset=TARGET_OPSET,
        )
        self.assertTrue(model_onnx.graph.node is not None)

        # should contain only node
        self.assertEqual(len(model_onnx.graph.node), 1)

        # last node should contain the Imputer
        outputs = model_onnx.graph.output
        self.assertEqual(len(outputs), 1)
        self.assertEqual(outputs[0].type.tensor_type.shape.dim[-1].dim_value, 2)
        dump_data_and_model(
            np.array(data, dtype=np.float32),
            model,
            model_onnx,
            basename="SklearnSimpleImputerMeanFloat32",
        )

    @unittest.skipIf(SimpleImputer is None, reason="SimpleImputer changed in 0.20")
    @unittest.skipIf(
        pv.Version(skl_ver) <= pv.Version("1.4.0"),
        reason="unexpected pipeline + transform",
    )
    def test_simple_imputer_double_inputs(self):
        model = Pipeline(
            [
                ("cast32", CastTransformer(dtype=np.float32)),
                ("imputer", SimpleImputer()),
                ("dt", DecisionTreeRegressor(max_depth=2)),
            ]
        )
        data = np.array([[1, 2], [np.nan, 3], [7, 6]], dtype=np.float64)
        y = [0, 1, 0]
        model.fit(data, y)

        model_onnx = convert_sklearn(
            model,
            "double",
            [("input", DoubleTensorType([None, 2]))],
            final_types=[("y", FloatTensorType([None, 1]))],
            target_opset=TARGET_OPSET,
        )
        dump_data_and_model(
            np.array(data, dtype=np.float64),
            model,
            model_onnx,
            basename="SklearnSimpleImputerDoubleInputs",
        )

    @unittest.skipIf(SimpleImputer is None, reason="SimpleImputer changed in 0.20")
    @unittest.skipIf(
        pv.Version(ort_version) <= pv.Version("1.11.0"),
        reason="onnxruntime not recent enough",
    )
    @unittest.skipIf(
        pv.Version(skl_ver) <= pv.Version("1.1.0"),
        reason="sklearn fails on windows",
    )
    def test_simple_imputer_float_inputs_int_mostf(self):
        model = SimpleImputer(strategy="most_frequent", fill_value="nan")
        data = [[1, 2], [np.nan, 3], [7, 6], [8, np.nan]]
        model.fit(data)

        model_onnx = convert_sklearn(
            model,
            "scikit-learn simple imputer",
            [("input", Int64TensorType([None, 2]))],
            target_opset=TARGET_OPSET,
        )
        self.assertTrue(model_onnx.graph.node is not None)

        # should contain only node
        self.assertEqual(len(model_onnx.graph.node), 1)

        # last node should contain the Imputer
        outputs = model_onnx.graph.output
        self.assertEqual(len(outputs), 1)
        self._check_outputs_ints(model, model_onnx, data)

    @unittest.skipIf(SimpleImputer is None, reason="SimpleImputer changed in 0.20")
    def test_simple_imputer_float_inputs_int_mean(self):
        model = SimpleImputer(strategy="mean", fill_value="nan")
        data = [[1, 2], [np.nan, 3], [7, 6], [8, np.nan]]
        model.fit(data)

        try:
            convert_sklearn(
                model,
                "scikit-learn simple imputer",
                [("input", Int64TensorType([None, 2]))],
                target_opset=TARGET_OPSET,
            )
        except RuntimeError as e:
            assert "nan values are replaced by float" in str(e)

    @unittest.skipIf(SimpleImputer is None, reason="SimpleImputer changed in 0.20")
    @unittest.skipIf(
        pv.Version(skl_ver) < pv.Version("0.24"),
        reason="SimpleImputer does not support strings",
    )
    def test_simple_imputer_string_inputs_int_mostf(self):
        model = SimpleImputer(
            strategy="most_frequent", fill_value="nan", missing_values=""
        )
        data = [["s1", "s2"], ["", "s3"], ["s7", "s6"], ["s8", ""]]
        model.fit(data)
        model_onnx = convert_sklearn(
            model,
            "scikit-learn simple imputer",
            [("input", StringTensorType([None, 2]))],
            target_opset=TARGET_OPSET,
        )
        self.assertIn("ai.onnx.ml", str(model_onnx))
        self.assertTrue(model_onnx.graph.node is not None)
        self.assertEqual(len(model_onnx.graph.output), 1)
        self._check_outputs_strings(model, model_onnx, data)

    @unittest.skipIf(SimpleImputer is None, reason="SimpleImputer changed in 0.20")
    @unittest.skipIf(
        pv.Version(skl_ver) < pv.Version("0.24"),
        reason="SimpleImputer does not support strings",
    )
    def test_simple_imputer_string_inputs_int_mostf_default(self):
        model = SimpleImputer(strategy="most_frequent", missing_values="")
        data = pd.DataFrame(
            [["s1", "s2"], ["s1", "s2"], ["", "s3"], ["s7", "s6"], ["s8", ""]]
        )
        model.fit(data)
        model_onnx = convert_sklearn(
            model,
            "scikit-learn simple imputer",
            [("input", StringTensorType([None, 2]))],
            target_opset=TARGET_OPSET,
        )
        self.assertIn("ai.onnx.ml", str(model_onnx))
        self.assertTrue(model_onnx.graph.node is not None)
        self.assertEqual(len(model_onnx.graph.output), 1)
        self._check_outputs_strings(model, model_onnx, data)

    @unittest.skipIf(SimpleImputer is None, reason="SimpleImputer changed in 0.20")
    def test_simple_imputer_numeric_missing_values(self):
        X = np.array(
            [[0, 1, 5], [2, 0, 5], [3, 4, 0], [0, 4, 7], [-1, 6, 8]], dtype=np.float32
        )
        query = np.array([[0, 2, 5], [1, 0, 0], [-1, 3, 4]], dtype=np.float32)
        for missing_values in [0, -1, np.float32(0), np.int64(-1)]:
            for strategy in ["mean", "most_frequent", "constant"]:
                with self.subTest(missing_values=missing_values, strategy=strategy):
                    model = SimpleImputer(
                        missing_values=missing_values, strategy=strategy
                    ).fit(X)
                    model_onnx = convert_sklearn(
                        model,
                        "simple imputer",
                        [("input", FloatTensorType([None, 3]))],
                        target_opset=TARGET_OPSET,
                    )
                    sess = InferenceSession(
                        model_onnx.SerializeToString(),
                        providers=["CPUExecutionProvider"],
                    )
                    got = sess.run(None, {"input": query})[0]
                    assert_almost_equal(model.transform(query), got, decimal=5)

    @unittest.skipIf(SimpleImputer is None, reason="SimpleImputer changed in 0.20")
    def test_simple_imputer_int64_input_numeric_missing_values(self):
        X = np.array([[0, 1], [2, 0], [3, 4], [0, 4]], dtype=np.int64)
        query = np.array([[0, 2], [1, 0]], dtype=np.int64)
        model = SimpleImputer(missing_values=0, strategy="most_frequent").fit(X)
        model_onnx = convert_sklearn(
            model,
            "simple imputer",
            [("input", Int64TensorType([None, 2]))],
            target_opset=TARGET_OPSET,
        )
        sess = InferenceSession(
            model_onnx.SerializeToString(), providers=["CPUExecutionProvider"]
        )
        got = sess.run(None, {"input": query})[0]
        assert_almost_equal(model.transform(query), got)

    @unittest.skipIf(SimpleImputer is None, reason="SimpleImputer changed in 0.20")
    def test_simple_imputer_float_constant_default_fill_value(self):
        model = SimpleImputer(strategy="constant")
        data = [[1, 2], [np.nan, 3], [7, 6]]
        model.fit(data)

        model_onnx = convert_sklearn(
            model,
            "scikit-learn simple imputer",
            [("input", FloatTensorType([None, 2]))],
            target_opset=TARGET_OPSET,
        )
        self.assertIsNotNone(model_onnx.graph.node)

        # should contain only node
        self.assertEqual(len(model_onnx.graph.node), 1)

        # last node should contain the Imputer
        outputs = model_onnx.graph.output
        self.assertEqual(len(outputs), 1)
        self._check_outputs_floats(model, model_onnx, data)

    @unittest.skipIf(SimpleImputer is None, reason="SimpleImputer changed in 0.20")
    def test_simple_imputer_float_constant_provided_fill_value(self):
        model = SimpleImputer(strategy="constant", fill_value=99.0)
        data = [[1, 2], [np.nan, 3], [7, 6]]
        model.fit(data)

        model_onnx = convert_sklearn(
            model,
            "scikit-learn simple imputer",
            [("input", FloatTensorType([None, 2]))],
            target_opset=TARGET_OPSET,
        )
        self.assertIsNotNone(model_onnx.graph.node)

        # should contain only node
        self.assertEqual(len(model_onnx.graph.node), 1)

        # last node should contain the Imputer
        outputs = model_onnx.graph.output
        self.assertEqual(len(outputs), 1)
        self._check_outputs_floats(model, model_onnx, data)

    @unittest.skipIf(SimpleImputer is None, reason="SimpleImputer changed in 0.20")
    def test_simple_imputer_int_constant_default_fill_value(self):
        model = SimpleImputer(strategy="constant")
        data = [[1, 2], [np.nan, 3], [7, 6], [8, np.nan]]
        model.fit(data)

        model_onnx = convert_sklearn(
            model,
            "scikit-learn simple imputer",
            [("input", Int64TensorType([None, 2]))],
            target_opset=TARGET_OPSET,
        )
        self.assertIsNotNone(model_onnx.graph.node)

        # should contain only node
        self.assertEqual(len(model_onnx.graph.node), 1)

        # last node should contain the Imputer
        outputs = model_onnx.graph.output
        self.assertEqual(len(outputs), 1)
        self._check_outputs_ints(model, model_onnx, data)

    @unittest.skipIf(SimpleImputer is None, reason="SimpleImputer changed in 0.20")
    def test_simple_imputer_int_constant_provided_fill_value(self):
        model = SimpleImputer(strategy="constant", fill_value=99)
        data = [[1, 2], [np.nan, 3], [7, 6], [8, np.nan]]
        model.fit(data)

        model_onnx = convert_sklearn(
            model,
            "scikit-learn simple imputer",
            [("input", Int64TensorType([None, 2]))],
            target_opset=TARGET_OPSET,
        )
        self.assertIsNotNone(model_onnx.graph.node)

        # should contain only node
        self.assertEqual(len(model_onnx.graph.node), 1)

        # last node should contain the Imputer
        outputs = model_onnx.graph.output
        self.assertEqual(len(outputs), 1)
        self._check_outputs_ints(model, model_onnx, data)

    @unittest.skipIf(SimpleImputer is None, reason="SimpleImputer changed in 0.20")
    @unittest.skipIf(
        pv.Version(skl_ver) < pv.Version("0.24"),
        reason="SimpleImputer does not support strings",
    )
    def test_simple_imputer_string_inputs_constant_provided_fill_value(self):
        model = SimpleImputer(
            strategy="constant", missing_values="", fill_value="missing"
        )
        data = pd.DataFrame(
            [["s1", "s2"], ["s1", "s2"], ["", "s3"], ["s7", "s6"], ["s8", ""]]
        )
        model.fit(data)
        model_onnx = convert_sklearn(
            model,
            "scikit-learn simple imputer",
            [("input", StringTensorType([None, 2]))],
            target_opset=TARGET_OPSET,
        )
        self.assertIn("ai.onnx.ml", str(model_onnx))
        self.assertIsNotNone(model_onnx.graph.node)
        self.assertEqual(len(model_onnx.graph.output), 1)
        self._check_outputs_strings(model, model_onnx, data)

    @unittest.skipIf(SimpleImputer is None, reason="SimpleImputer changed in 0.20")
    @unittest.skipIf(
        pv.Version(skl_ver) < pv.Version("0.24"),
        reason="SimpleImputer does not support strings",
    )
    def test_simple_imputer_string_inputs_constant_default_fill_value(self):
        model = SimpleImputer(strategy="constant", missing_values="")
        data = pd.DataFrame(
            [["s1", "s2"], ["s1", "s2"], ["", "s3"], ["s7", "s6"], ["s8", ""]]
        )
        model.fit(data)
        model_onnx = convert_sklearn(
            model,
            "scikit-learn simple imputer",
            [("input", StringTensorType([None, 2]))],
            target_opset=TARGET_OPSET,
        )
        self.assertIn("ai.onnx.ml", str(model_onnx))
        self.assertIsNotNone(model_onnx.graph.node)
        self.assertEqual(len(model_onnx.graph.output), 1)
        self._check_outputs_strings(model, model_onnx, data)

    @unittest.skipIf(SimpleImputer is None, reason="SimpleImputer changed in 0.20")
    def test_simple_imputer_add_indicator(self):
        X = np.array(
            [[1, 2, np.nan], [np.nan, 3, 4], [7, 6, 5], [4, 1, np.nan]],
            dtype=np.float32,
        )
        test = np.array([[np.nan, np.nan, 1], [2, 3, np.nan]], dtype=np.float32)
        for missing_values, x, xt in [
            (np.nan, X, test),
            (-1.0, np.nan_to_num(X, nan=-1), np.nan_to_num(test, nan=-1)),
        ]:
            with self.subTest(missing_values=missing_values):
                # Column 1 has no missing value at fit time, so it gets no indicator.
                model = SimpleImputer(missing_values=missing_values, add_indicator=True)
                model.fit(x)
                model_onnx = convert_sklearn(
                    model,
                    "simple imputer",
                    [("input", FloatTensorType([None, x.shape[1]]))],
                    target_opset=TARGET_OPSET,
                )
                sess = InferenceSession(
                    model_onnx.SerializeToString(), providers=["CPUExecutionProvider"]
                )
                got = sess.run(None, {"input": xt})[0]
                assert_almost_equal(model.transform(xt), got)

    @unittest.skipIf(SimpleImputer is None, reason="SimpleImputer changed in 0.20")
    def test_simple_imputer_add_indicator_numeric_sentinel_needs_opset_11(self):
        data = np.array([[1, -1], [2, 3]], dtype=np.float32)
        model = SimpleImputer(missing_values=-1.0, add_indicator=True).fit(data)
        for opset in (9, 10):
            with self.subTest(opset=opset), self.assertRaisesRegex(
                RuntimeError, "require opset 11 or later"
            ):
                convert_sklearn(
                    model,
                    initial_types=[("input", FloatTensorType([None, 2]))],
                    target_opset=opset,
                )

    @unittest.skipIf(SimpleImputer is None, reason="SimpleImputer changed in 0.20")
    def test_simple_imputer_add_indicator_with_empty_features(self):
        for first_column in ([1, 2], [np.nan, np.nan]):
            with self.subTest(first_column=first_column):
                data = np.array([first_column, [np.nan, np.nan]], dtype=np.float32).T
                model = SimpleImputer(add_indicator=True).fit(data)
                graph = convert_sklearn(
                    model,
                    initial_types=[("input", FloatTensorType([None, 2]))],
                    target_opset=TARGET_OPSET,
                )
                session = InferenceSession(
                    graph.SerializeToString(), providers=["CPUExecutionProvider"]
                )
                expected = model.transform(data)
                self.assertEqual(session.get_outputs()[0].shape[1], expected.shape[1])
                assert_almost_equal(expected, session.run(None, {"input": data})[0])


@unittest.skipIf(IterativeImputer is None, reason="IterativeImputer not available")
class TestSklearnIterativeImputerConverter(unittest.TestCase):
    def _run_test(self, model, data, decimal=4):
        X = np.array(data, dtype=np.float32)
        model_onnx = convert_sklearn(
            model,
            "iterative_imputer",
            [("input", FloatTensorType([None, X.shape[1]]))],
            target_opset=TARGET_OPSET,
        )
        self.assertIsNotNone(model_onnx.graph.node)
        sess = InferenceSession(
            model_onnx.SerializeToString(),
            providers=["CPUExecutionProvider"],
        )
        result = sess.run(None, {"input": X})[0]
        expected = model.transform(X).astype(np.float32)
        assert_almost_equal(expected, result, decimal=decimal)

    def test_iterative_imputer_default(self):
        model = IterativeImputer(random_state=0)
        data = [[1, 2], [np.nan, 3], [7, 6]]
        model.fit(data)
        self._run_test(model, data)

    def test_iterative_imputer_some_missing(self):
        model = IterativeImputer(random_state=0, max_iter=2)
        data = [[1, 2, 3], [np.nan, 3, 5], [7, 6, np.nan], [4, np.nan, 2]]
        model.fit(data)
        self._run_test(model, data)

    def test_iterative_imputer_add_indicator(self):
        model = IterativeImputer(random_state=0, max_iter=2, add_indicator=True)
        data = [[1, 2, 3], [np.nan, 3, 5], [7, 6, np.nan], [4, 8, 2]]
        model.fit(data)
        self._run_test(model, data)

    def test_iterative_imputer_no_missing_in_test(self):
        """Transform data with no missing values (pass through unchanged)."""
        model = IterativeImputer(random_state=0)
        train = [[1, 2], [np.nan, 3], [7, 6]]
        model.fit(train)
        test = [[2, 3], [5, 6], [1, 4]]
        self._run_test(model, test)

    def test_iterative_imputer_in_pipeline(self):
        model = Pipeline(
            [
                ("imputer", IterativeImputer(random_state=0, max_iter=1)),
                ("dt", DecisionTreeRegressor(max_depth=2)),
            ]
        )
        data = np.array([[1, 2], [np.nan, 3], [7, 6]], dtype=np.float32)
        y = [0, 1, 0]
        model.fit(data, y)
        model_onnx = convert_sklearn(
            model,
            "iterative_imputer_pipeline",
            [("input", FloatTensorType([None, 2]))],
            target_opset=TARGET_OPSET,
        )
        self.assertIsNotNone(model_onnx.graph.node)
        sess = InferenceSession(
            model_onnx.SerializeToString(),
            providers=["CPUExecutionProvider"],
        )
        result = sess.run(None, {"input": data})[0]
        expected = model.predict(data).reshape(-1, 1).astype(np.float32)
        assert_almost_equal(expected, result, decimal=4)


if __name__ == "__main__":
    unittest.main()
