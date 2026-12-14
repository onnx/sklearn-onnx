# SPDX-License-Identifier: Apache-2.0

import unittest

from io import BytesIO
from unittest import mock
import numpy as np
from numpy.testing import assert_almost_equal
import onnx
from onnx import helper, TensorProto, load_model
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.datasets import load_iris
from sklearn.utils.extmath import row_norms
from skl2onnx import convert_sklearn
from skl2onnx.common._topology import Variable
from skl2onnx.common.data_types import FloatTensorType, guess_numpy_type
from skl2onnx.algebra.onnx_operator import OnnxOperator
from skl2onnx.algebra.onnx_ops import (
    OnnxSub,
    OnnxDiv,
    OnnxReshapeApi13,
    OnnxReduceSumSquareApi18,
    OnnxGemm,
    OnnxAdd,
    OnnxArgMin,
    OnnxSqrt,
    OnnxArrayFeatureExtractor,
    OnnxIdentity,
    OnnxMul,
    OnnxPad,
    OnnxBatchNormalization,
    OnnxConstantOfShape,
    OnnxMatMul,
    OnnxSoftmax,
)
from test_utils import (
    dump_data_and_model,
    TARGET_OPSET,
    InferenceSessionEx as InferenceSession,
)


class TestOnnxOperators(unittest.TestCase):
    def test_sub(self):
        class CustomOpTransformer(BaseEstimator, TransformerMixin):
            def __init__(self, op_version=None):
                self.op_version = op_version

            def fit(self, X, y=None):
                self.W = np.mean(X, axis=0)
                return self

            def transform(self, X):
                return X - self.W

        mat = np.array([[0.0, 1.0], [1.0, 2.0], [3.0, 4.0]])
        tr = CustomOpTransformer(op_version=None)
        tr.fit(mat)
        z = tr.transform(mat)

        def conv(scope, operator, container):
            dtype = guess_numpy_type(operator.inputs[0].type)
            W = operator.raw_operator.W.astype(dtype)
            op = OnnxSub(
                operator.inputs[0],
                W,
                output_names=operator.outputs,
                op_version=TARGET_OPSET,
            )
            op.add_to(scope, container)
            container.nodes[-1].doc_string = "Subtract the fitted mean."
            text = str(container)
            if 'name:"Su_Sub"' not in text:
                raise AssertionError("Unnamed operator: '{}'".format(text))
            nin = list(op.enumerate_initial_types())
            nno = list(op.enumerate_nodes())
            nva = list(op.enumerate_variables())
            self.assertEqual(len(nin), 1)
            self.assertEqual(nin[0][0], "input")
            self.assertEqual(nin[0][1].shape, [None, 2])
            self.assertEqual(len(nno), 1)
            self.assertEqual(nno[0].output_names[0].onnx_name, "variable")
            self.assertEqual(len(nva), 1)
            assert isinstance(nva[0], tuple)
            self.assertEqual(nva[0][1], 0)

        def shape(operator):
            N = operator.inputs[0].type.shape[0]
            W = operator.raw_operator.W
            operator.outputs[0].type.shape = [N, W.shape[0]]

        model_onnx = convert_sklearn(
            tr,
            "a-sub",
            [("input", FloatTensorType([None, 2]))],
            custom_shape_calculators={CustomOpTransformer: shape},
            custom_conversion_functions={CustomOpTransformer: conv},
            target_opset=TARGET_OPSET,
        )
        self.assertEqual(
            model_onnx.graph.node[0].doc_string,
            f"Subtract the fitted mean.\n{conv.__qualname__}",
        )

        sess = InferenceSession(
            model_onnx.SerializeToString(), providers=["CPUExecutionProvider"]
        )
        z2 = sess.run(None, {"input": mat.astype(np.float32)})[0]
        assert_almost_equal(z, z2)

    def test_sub_div(self):
        class CustomOpTransformer(BaseEstimator, TransformerMixin):
            def __init__(self):
                pass

            def fit(self, X, y=None):
                self.W = np.mean(X, axis=0)
                self.S = np.std(X, axis=0)
                return self

            def transform(self, X):
                return (X - self.W) / self.S

        mat = np.array([[0.0, 1.0], [0.0, 1.0], [2.0, 2.0]])
        tr = CustomOpTransformer()
        tr.fit(mat)
        z = tr.transform(mat)

        def conv(scope, operator, container):
            W = operator.raw_operator.W.astype(np.float32)
            S = operator.raw_operator.S.astype(np.float32)
            X = operator.inputs[0]
            out = operator.outputs
            op = OnnxDiv(
                OnnxSub(X, W, op_version=container.target_opset),
                S,
                output_names=out,
                op_version=container.target_opset,
            )
            op.add_to(scope, container)

        def shape(operator):
            N = operator.inputs[0].type.shape[0]
            W = operator.raw_operator.W
            operator.outputs[0].type.shape = [N, W.shape[0]]

        model_onnx = convert_sklearn(
            tr,
            "a-sub-div",
            [("input", FloatTensorType([None, 2]))],
            custom_shape_calculators={CustomOpTransformer: shape},
            custom_conversion_functions={CustomOpTransformer: conv},
            target_opset=TARGET_OPSET,
        )

        try:
            sess = InferenceSession(
                model_onnx.SerializeToString(), providers=["CPUExecutionProvider"]
            )
        except RuntimeError as e:
            raise AssertionError(
                "Cannot load model\n---\n{}\n---".format(model_onnx)
            ) from e
        z2 = sess.run(None, {"input": mat.astype(np.float32)})[0]
        assert_almost_equal(z, z2)

    def test_sub_kmeans(self):
        def conv(scope, operator, container):
            X = operator.inputs[0]
            out = operator.outputs
            op = operator.raw_operator
            dtype = guess_numpy_type(X.type)

            C = op.cluster_centers_
            C2 = row_norms(C, squared=True).astype(dtype)
            C = C.astype(dtype)

            rs = OnnxReduceSumSquareApi18(
                X, axes=[1], keepdims=1, op_version=container.target_opset
            )

            N = X.type.shape[0]
            if isinstance(N, int):
                zeros = np.zeros((N,))
            else:
                zeros = OnnxMul(
                    rs,
                    np.array([0], dtype=np.float32),
                    op_version=container.target_opset,
                )

            z = OnnxAdd(
                rs,
                OnnxGemm(
                    X, C, zeros, alpha=-2.0, transB=1, op_version=container.target_opset
                ),
                op_version=container.target_opset,
            )
            y2 = OnnxAdd(C2, z, op_version=container.target_opset)
            lo = OnnxArgMin(
                y2,
                axis=1,
                keepdims=0,
                output_names=out[:1],
                op_version=container.target_opset,
            )
            y2s = OnnxSqrt(y2, output_names=out[1:], op_version=container.target_opset)

            lo.add_to(scope, container)
            y2s.add_to(scope, container)

        data = load_iris()
        X = data.data
        model = KMeans(n_clusters=3)
        model.fit(X)
        model_onnx = convert_sklearn(
            model,
            "a-kmeans",
            [("input", FloatTensorType([None, X.shape[1]]))],
            custom_conversion_functions={KMeans: conv},
            target_opset=TARGET_OPSET,
        )

        dump_data_and_model(
            X.astype(np.float32)[40:60],
            model,
            model_onnx,
            basename="SklearnKMeansCustom-Dec4",
        )

    def test_unscoped(self):
        var2 = OnnxOperator.UnscopedVariable("a")
        var1 = OnnxOperator.UnscopedVariable("a")
        self.assertEqual(var1, var2)
        self.assertEqual(var1, "a")
        self.assertEqual(repr(var1), "UnscopedVariable('a')")

    def test_constant(self):
        cst = OnnxOperator.ConstantVariable("a")
        self.assertEqual(cst.value, "a")

    def test_constant_of_shape(self):
        for opset in range(20, 8, -1):
            if opset > TARGET_OPSET:
                continue
            for value in [
                np.array([5], dtype=np.float32),
                np.array(5, dtype=np.float32),
            ]:
                with self.subTest(opset=opset, value=value):
                    tensor_value = onnx.helper.make_tensor(
                        "value", onnx.TensorProto.FLOAT, [1], [5]
                    )

                    cst = OnnxConstantOfShape(
                        "X", value=tensor_value, op_version=opset, output_names=["Y"]
                    )
                    shape = np.array([3, 4], dtype=np.int64)
                    onx = cst.to_onnx(
                        {"X": shape},
                        target_opset=opset,
                        outputs=[("Y", FloatTensorType())],
                    )
                    sess = InferenceSession(
                        onx.SerializeToString(), providers=["CPUExecutionProvider"]
                    )
                    res = sess.run(None, {"X": shape})
                    assert_almost_equal(
                        res[0], np.full(tuple(shape), 5, dtype=np.float32)
                    )

                    cst = OnnxConstantOfShape(
                        "X", value=value, op_version=opset, output_names=["Y"]
                    )
                    shape = np.array([3, 4], dtype=np.int64)
                    onx = cst.to_onnx(
                        {"X": shape},
                        target_opset=opset,
                        outputs=[("Y", FloatTensorType())],
                    )
                    sess = InferenceSession(
                        onx.SerializeToString(), providers=["CPUExecutionProvider"]
                    )
                    res = sess.run(None, {"X": shape})
                    assert_almost_equal(
                        res[0], np.full(tuple(shape), 5, dtype=np.float32)
                    )

        for opset in [TARGET_OPSET]:
            for value in [5, np.float32(5)]:
                with self.subTest(opset=opset, value=value), self.assertRaises(
                    TypeError
                ):
                    OnnxConstantOfShape(
                        "X", value=value, op_version=opset, output_names=["Y"]
                    )

    @unittest.skipIf(TARGET_OPSET < 10, reason="not available")
    def test_onnx_reversed_order(self):
        idi = np.identity(2)
        idi2 = np.identity(2) * 2

        onx = OnnxAdd(
            OnnxAdd("X", idi.astype(np.float32), op_version=TARGET_OPSET),
            idi2.astype(np.float32),
            output_names=["Y"],
            op_version=TARGET_OPSET,
        )
        model_def = onx.to_onnx({"X": idi.astype(np.float32)})
        self.assertEqual(len(model_def.graph.output), 1)
        onx = OnnxAdd(
            idi2.astype(np.float32),
            OnnxAdd("X", idi.astype(np.float32), op_version=TARGET_OPSET),
            output_names=["Y"],
            op_version=TARGET_OPSET,
        )
        model_def = onx.to_onnx({"X": idi.astype(np.float32)})
        onnx2 = model_def.SerializeToString()
        self.assertIsInstance(onx.outputs, list)
        self.assertEqual(len(onx.outputs), 1)
        self.assertIsInstance(onx.outputs[0], (Variable, tuple))
        if isinstance(onx.outputs[0], tuple):
            self.assertEqual(len(onx.outputs[0]), 2)
            self.assertIsInstance(onx.outputs[0][1], FloatTensorType)
        else:
            self.assertIsInstance(onx.outputs[0].type, FloatTensorType)
        # There should be 2 outputs here, bug in ONNX?
        self.assertEqual(len(model_def.graph.output), 1)
        reload = load_model(BytesIO(onnx2))
        self.assertEqual(len(reload.graph.output), 1)
        assert reload is not None

    def test_onnx_reversed_order_second(self):
        X = helper.make_tensor_value_info("X", TensorProto.FLOAT, [2, 2])
        Y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [2, 2])

        nodes = [
            helper.make_node("Add", ["X", "idi"], ["temp"]),
            helper.make_node("Add", ["temp", "idi2"], ["Y"]),
        ]
        graph_def = helper.make_graph(nodes, "t1", [X], [Y])
        model_def = helper.make_model(graph_def, producer_name="A")
        self.assertEqual(len(model_def.graph.output), 1)

        nodes = [
            helper.make_node("Add", ["X", "idi"], ["temp"]),
            helper.make_node("Add", ["idi2", "temp"], ["Y"]),
        ]
        graph_def = helper.make_graph(nodes, "t1", [X], [Y])
        model_def = helper.make_model(graph_def, producer_name="A")
        self.assertEqual(len(model_def.graph.output), 1)

    @unittest.skipIf(TARGET_OPSET < 10, reason="not available")
    def test_onnxt_array_feature_extractor(self):
        onx = OnnxArrayFeatureExtractor(
            "X", np.array([1], dtype=np.int64), output_names=["Y"], op_version=1
        )
        X = np.array([[1, 2], [3, 4]], dtype=np.float32)
        model_def = onx.to_onnx(
            {"X": X}, outputs=[("Y", FloatTensorType([2]))], target_opset=TARGET_OPSET
        )
        sess = InferenceSession(
            model_def.SerializeToString(), providers=["CPUExecutionProvider"]
        )
        got = sess.run(None, {"X": X})[0]
        self.assertEqual(got.shape, (2, 1))
        assert_almost_equal(X[:, 1:2], got)

    @unittest.skipIf(TARGET_OPSET < 10, reason="not available")
    def test_container_init(self):
        onx = OnnxReshapeApi13(
            OnnxReshapeApi13(
                "X", np.array([1, -1], dtype=np.int64), op_version=TARGET_OPSET
            ),
            np.array([1, -1], dtype=np.int64),
            output_names=["Y"],
            op_version=TARGET_OPSET,
        )
        X = np.array([[1, 2], [3, 4]], dtype=np.float32)
        model_def = onx.to_onnx(
            {"X": X},
            outputs=[("Y", FloatTensorType([1, None]))],
            target_opset=TARGET_OPSET,
        )
        sess = InferenceSession(
            model_def.SerializeToString(), providers=["CPUExecutionProvider"]
        )
        got = sess.run(None, {"X": X})[0]
        assert_almost_equal(X.reshape((1, -1)), got)
        inits = [
            row
            for row in str(model_def).split("\n")
            if row.startswith("  initializer {")
        ]
        self.assertEqual(len(inits), 1)

    @unittest.skipIf(TARGET_OPSET < 10, reason="not available")
    def test_default(self):
        pad = OnnxPad(mode="constant", value=1.5, pads=[0, 1, 0, 1], op_version=10)

        X = helper.make_tensor_value_info("X", onnx.TensorProto.FLOAT, [None, 2])
        model_def = pad.to_onnx({pad.inputs[0].name: X}, target_opset=10)
        onnx.checker.check_model(model_def)

    @unittest.skipIf(TARGET_OPSET < 10, reason="not available")
    def test_batch_normalization(self):
        def _batchnorm_test_mode(x, s, bias, mean, var, epsilon=1e-5):
            dims_x = len(x.shape)
            dim_ones = (1,) * (dims_x - 2)
            s = s.reshape(-1, *dim_ones)
            bias = bias.reshape(-1, *dim_ones)
            mean = mean.reshape(-1, *dim_ones)
            var = var.reshape(-1, *dim_ones)
            return s * (x - mean) / np.sqrt(var + epsilon) + bias

        # input size: (1, 2, 1, 3)
        x = np.array([[[[-1, 0, 1]], [[2, 3, 4]]]]).astype(np.float32)
        s = np.array([1.0, 1.5]).astype(np.float32)
        bias = np.array([0, 1]).astype(np.float32)
        mean = np.array([0, 3]).astype(np.float32)
        var = np.array([1, 1.5]).astype(np.float32)
        y = _batchnorm_test_mode(x, s, bias, mean, var).astype(np.float32)

        onx = OnnxBatchNormalization(
            "X", s, bias, mean, var, output_names=["Y"], op_version=TARGET_OPSET
        )
        model_def = onx.to_onnx({"X": x.astype(np.float32)}, target_opset=TARGET_OPSET)
        oinf = InferenceSession(
            model_def.SerializeToString(), providers=["CPUExecutionProvider"]
        )
        got = oinf.run(None, {"X": x})
        assert_almost_equal(y, got[0], decimal=5)

        # input size: (2, 3, 4, 5)
        x = np.random.randn(2, 3, 4, 5).astype(np.float32)
        s = np.random.randn(3).astype(np.float32)
        bias = np.random.randn(3).astype(np.float32)
        mean = np.random.randn(3).astype(np.float32)
        var = np.random.rand(3).astype(np.float32)
        epsilon = 1e-2
        y = _batchnorm_test_mode(x, s, bias, mean, var, epsilon).astype(np.float32)

        onx = OnnxBatchNormalization(
            "X",
            s,
            bias,
            mean,
            var,
            output_names=["Y"],
            epsilon=epsilon,
            op_version=TARGET_OPSET,
        )
        model_def = onx.to_onnx({"X": x.astype(np.float32)}, target_opset=TARGET_OPSET)
        oinf = InferenceSession(
            model_def.SerializeToString(), providers=["CPUExecutionProvider"]
        )
        got = oinf.run(None, {"X": x})
        assert_almost_equal(y, got[0], decimal=5)

    @unittest.skipIf(TARGET_OPSET < 11, reason="not available")
    def test_onnxt_runtime_pad(self):
        data = np.array([[1.0, 1.2], [2.3, 3.4], [4.5, 5.7]], dtype=np.float32)
        pads = np.array([0, 2, 0, 0], dtype=np.int64)
        constant_value = np.array([0.0], dtype=np.float32)
        exp = np.array(
            [[0.0, 0.0, 1.0, 1.2], [0.0, 0.0, 2.3, 3.4], [0.0, 0.0, 4.5, 5.7]],
            dtype=np.float32,
        )
        onx = OnnxPad(
            "data", "pads", constant_value, output_names=["Y"], op_version=TARGET_OPSET
        )
        model_def = onx.to_onnx({"data": data, "pads": pads}, target_opset=TARGET_OPSET)
        oinf = InferenceSession(
            model_def.SerializeToString(), providers=["CPUExecutionProvider"]
        )
        got = oinf.run(None, {"data": data, "pads": pads})
        assert_almost_equal(exp, got[0])

        data = np.array([[1.0, 1.2], [2.3, 3.4], [4.5, 5.7]], dtype=np.float32)
        pads = np.array([0, 1, 0, 0], dtype=np.int64)
        exp = np.array(
            [[1.2, 1.0, 1.2], [3.4, 2.3, 3.4], [5.7, 4.5, 5.7]],
            dtype=np.float32,
        )
        onx = OnnxPad(
            "data", "pads", output_names=["Y"], mode="reflect", op_version=TARGET_OPSET
        )
        model_def = onx.to_onnx({"data": data, "pads": pads}, target_opset=TARGET_OPSET)
        oinf = InferenceSession(
            model_def.SerializeToString(), providers=["CPUExecutionProvider"]
        )
        got = oinf.run(None, {"data": data, "pads": pads})
        assert_almost_equal(exp, got[0])

        data = np.array([[1.0, 1.2], [2.3, 3.4], [4.5, 5.7]], dtype=np.float32)
        pads = np.array([0, 2, 0, 0], dtype=np.int64)
        constant_value = np.array([0.0], dtype=np.float32)
        exp = np.array(
            [[1.0, 1.0, 1.0, 1.2], [2.3, 2.3, 2.3, 3.4], [4.5, 4.5, 4.5, 5.7]],
            dtype=np.float32,
        )
        onx = OnnxPad(
            "data", "pads", output_names=["Y"], mode="edge", op_version=TARGET_OPSET
        )
        model_def = onx.to_onnx({"data": data, "pads": pads}, target_opset=TARGET_OPSET)
        oinf = InferenceSession(
            model_def.SerializeToString(), providers=["CPUExecutionProvider"]
        )
        got = oinf.run(None, {"data": data, "pads": pads})
        assert_almost_equal(exp, got[0])

    def test_softmax(self):
        X = np.random.randn(100, 4).astype(np.float32)
        y = X.sum(axis=1) + np.random.randn(100) / 10
        y = y.astype(np.float32)
        self.assertEqual(y.shape, (100,))
        weight = np.random.randn(4, 1).astype(np.float32)
        intercept = np.random.randn(1).astype(np.float32)

        node = OnnxAdd(
            OnnxMatMul("X", weight, op_version=TARGET_OPSET),
            intercept,
            op_version=TARGET_OPSET,
        )
        nn_onnx = node.to_onnx({"X": X}, target_opset=TARGET_OPSET)
        with open("debug_ort_add.onnx", "wb") as f:
            f.write(nn_onnx.SerializeToString())
        self.assertEqual(len(nn_onnx.graph.output), 1)

        node = OnnxMatMul("X", weight, op_version=TARGET_OPSET)
        nn_onnx = node.to_onnx({"X": X}, target_opset=TARGET_OPSET)
        self.assertEqual(len(nn_onnx.graph.output), 1)

        node = OnnxSoftmax(
            OnnxAdd(
                OnnxMatMul("X", weight, op_version=TARGET_OPSET),
                intercept,
                op_version=TARGET_OPSET,
            ),
            op_version=TARGET_OPSET,
        )
        nn_onnx = node.to_onnx({"X": X}, target_opset=TARGET_OPSET)
        self.assertEqual(len(nn_onnx.graph.output), 1)

    def test_verify_add_to_raises_without_state(self):
        node = OnnxAdd("X", "X", op_version=TARGET_OPSET)
        with self.assertRaises(RuntimeError):
            node._verify_add_to_()

    def test_verify_add_to_is_memoized_on_shared_dag_nodes(self):
        # Builds a chain where every level reuses the SAME previous node as
        # both of its own inputs. This is the shape a ColumnTransformer or
        # Pipeline produces when a step (e.g. an imputer or cast) feeds more
        # than one downstream consumer: a DAG, not a tree. A naive
        # _verify_add_to_ walk revisits that shared node once per path
        # reaching it, which doubles at every level.
        n_levels = 20
        node = OnnxIdentity("X", op_version=TARGET_OPSET)
        for i in range(n_levels):
            kwargs = {"op_version": TARGET_OPSET}
            if i == n_levels - 1:
                kwargs["output_names"] = ["Y"]
            node = OnnxAdd(node, node, **kwargs)

        X = np.array([[1.0, 2.0]], dtype=np.float32)
        call_count = 0
        original = OnnxOperator._verify_add_to_

        def counting_verify(self):
            nonlocal call_count
            call_count += 1
            return original(self)

        with mock.patch.object(OnnxOperator, "_verify_add_to_", counting_verify):
            node.to_onnx(
                {"X": X},
                outputs=[("Y", FloatTensorType([None, 2]))],
                target_opset=TARGET_OPSET,
            )

        # Memoized: each node is verified once; building the graph also
        # triggers a handful of redundant add_to() calls on already-built
        # shared nodes, each a cheap no-op short-circuit, so this stays a
        # small multiple of n_levels. Unmemoized, this chain triggers
        # 2 ** (n_levels + 1) - 1 calls (2097151 for n_levels=20), so a
        # generous linear bound still leaves an enormous, unmistakable
        # margin below any exponential blowup.
        self.assertLessEqual(call_count, 5 * n_levels + 10)
        self.assertGreater(call_count, n_levels)

        # Once a node has been verified, re-verifying it directly is O(1):
        # the fix doesn't just make a single walk linear, it makes every
        # later verification of an already-built node an instant no-op.
        call_count = 0
        with mock.patch.object(OnnxOperator, "_verify_add_to_", counting_verify):
            node._verify_add_to_()
        self.assertEqual(call_count, 1)

    def test_verify_add_to_does_not_memoize_a_node_whose_descendant_fails(self):
        # Constructs "parent built, child not" directly (bypassing add_to/
        # to_onnx) to isolate _verify_add_to_'s own bookkeeping. If the
        # memo were set before recursing into inputs, the parent would get
        # marked verified even though the walk is about to fail on the
        # child, and a retry on the same graph (e.g. after fixing the
        # child) would then wrongly skip re-checking it.
        child = OnnxIdentity("X", op_version=TARGET_OPSET)  # state is None: unbuilt
        parent = OnnxAdd(child, child, op_version=TARGET_OPSET)
        parent.state = object()  # mark only the parent as already built

        with self.assertRaises(RuntimeError):
            parent._verify_add_to_()
        # Must raise again: a prior failed walk must not leave the parent
        # memoized as verified.
        with self.assertRaises(RuntimeError):
            parent._verify_add_to_()

    def test_clean_attributes_resets_verification_flag(self):
        # _clean_attributes("state") is to_onnx()'s way of marking a node
        # unbuilt again so it can be reconverted. _add_to_verified has to be
        # invalidated in lockstep, or _verify_add_to_ would short-circuit
        # past the state-is-None check this cleanup exists to re-arm.
        node = OnnxIdentity("X", op_version=TARGET_OPSET)
        node.state = object()
        node._verify_add_to_()
        self.assertTrue(node._add_to_verified)

        node._clean_attributes("state")
        self.assertIsNone(node.state)
        self.assertFalse(
            node._add_to_verified,
            "clearing state must also invalidate memoized verification",
        )
        with self.assertRaises(RuntimeError):
            node._verify_add_to_()


if __name__ == "__main__":
    # import logging
    # logger = logging.getLogger('skl2onnx')
    # logger.setLevel(logging.DEBUG)
    # logging.basicConfig(level=logging.DEBUG)
    # TestOnnxOperators().test_softmax()
    unittest.main()
