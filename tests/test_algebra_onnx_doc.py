# SPDX-License-Identifier: Apache-2.0

import builtins
import unittest
import sys
from unittest.mock import patch
import numpy as np
from numpy.testing import assert_almost_equal
import onnx
from skl2onnx.algebra.onnx_ops import dynamic_class_creation
from skl2onnx.algebra import automation
from skl2onnx.algebra.automation import get_rst_doc_sklearn
from test_utils import TARGET_OPSET


class TestSklearnDocWithoutJinja(unittest.TestCase):
    def test_fallback_renders_classes(self):
        class Example:
            """Summary.
            Documentation with <angle> & symbols.
            """

            operator_name = "Example"

            def _fct_shape_calc():
                pass

            def _fct_converter():
                pass

        class NoName:
            """Summary.
            Documentation for a registered converter.
            """

            operator_name = "NoName"
            _fct_shape_calc = object()
            _fct_converter = object()

        classes = {"NoName": NoName, "Example": Example}
        original_import = builtins.__import__

        def import_without_jinja(name, *args, **kwargs):
            if name == "jinja2":
                raise ImportError("jinja2 is not installed")
            return original_import(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=import_without_jinja):
            fallback = automation._get_doc_template_sklearn()

        with patch.object(automation, "_template_operator_sklearn", fallback):
            with patch(
                "skl2onnx.algebra.sklearn_ops.dynamic_class_creation_sklearn",
                return_value=classes,
            ):
                rst = get_rst_doc_sklearn()
            with patch(
                "skl2onnx.algebra.sklearn_ops.dynamic_class_creation_sklearn",
                return_value={},
            ):
                empty_rst = get_rst_doc_sklearn()

        self.assertIn(".. _l-sklops-Example:", rst)
        self.assertIn("**Example**.", rst)
        self.assertIn("* Shape calculator: *_fct_shape_calc*", rst)
        self.assertIn("* Converter: *_fct_converter*", rst)
        self.assertIn("Documentation with <angle> & symbols.", rst)
        self.assertIn("* Shape calculator: **", rst)
        self.assertIn("* Converter: **", rst)
        self.assertLess(
            rst.index(".. _l-sklops-Example:"), rst.index(".. _l-sklops-NoName:")
        )
        self.assertEqual(empty_rst, "\n")

        try:
            import jinja2  # noqa: F401
        except ImportError:
            return
        template = automation._get_doc_template_sklearn()
        with patch.object(automation, "_template_operator_sklearn", template), patch(
            "skl2onnx.algebra.sklearn_ops.dynamic_class_creation_sklearn",
            return_value=classes,
        ):
            self.assertEqual(rst, get_rst_doc_sklearn())


class TestAlgebraOnnxDoc(unittest.TestCase):
    def setUp(self):
        self._algebra = dynamic_class_creation()

    def predict_with_onnxruntime(self, model_def, *inputs):
        import onnxruntime as ort

        sess = ort.InferenceSession(
            model_def.SerializeToString(), providers=["CPUExecutionProvider"]
        )
        names = [i.name for i in sess.get_inputs()]
        input = {name: input for name, input in zip(names, inputs)}
        res = sess.run(None, input)
        names = [o.name for o in sess.get_outputs()]
        return {name: output for name, output in zip(names, res)}

    @unittest.skipIf(TARGET_OPSET < 10, reason="not available")
    def test_transpose2(self):
        from skl2onnx.algebra.onnx_ops import OnnxTranspose

        node = OnnxTranspose(
            OnnxTranspose("X", perm=[1, 0, 2], op_version=TARGET_OPSET),
            perm=[1, 0, 2],
            output_names=["Y"],
            op_version=TARGET_OPSET,
        )
        X = np.arange(2 * 3 * 4).reshape((2, 3, 4)).astype(np.float32)

        model_def = node.to_onnx({"X": X})
        onnx.checker.check_model(model_def)
        res = self.predict_with_onnxruntime(model_def, X)
        assert_almost_equal(res["Y"], X)

    @unittest.skipIf(
        sys.platform.startswith("win"), reason="onnx schema are incorrect on Windows"
    )
    @unittest.skipIf(TARGET_OPSET <= 20, reason="not available")
    def test_doc_sklearn(self):
        rst = get_rst_doc_sklearn()
        assert ".. _l-sklops-OnnxSklearnBernoulliNB:" in rst, (
            f"Unable to find a substring in {rst}"
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
