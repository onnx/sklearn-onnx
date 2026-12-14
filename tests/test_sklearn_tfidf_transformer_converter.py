# SPDX-License-Identifier: Apache-2.0

# coding: utf-8
"""
Tests scikit-learn's TfidfTransformer converter.
"""

import unittest
import numpy
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from skl2onnx import convert_sklearn, to_onnx
from skl2onnx.common.data_types import FloatTensorType
from test_utils import dump_data_and_model, InferenceSessionEx, TARGET_OPSET


class TestSklearnTfidfTransformerConverter(unittest.TestCase):
    def test_sublinear_tf_old_opsets(self):
        data = numpy.array([[0, 1, 3], [0.25, 0, 0]], dtype=numpy.float32)
        model = TfidfTransformer(norm=None, use_idf=False, sublinear_tf=True).fit(data)
        for opset in (7, 8):
            with self.subTest(opset=opset):
                graph = to_onnx(model, data, target_opset=opset)
                session = InferenceSessionEx(graph.SerializeToString())
                result = session.run(None, {"X": data})[0]
                numpy.testing.assert_allclose(result, model.transform(data).toarray())

    def test_model_tfidf_transform(self):
        corpus = numpy.array(
            [
                "This is the first first first document.",
                "This document is the second document.",
                "And this is the third one.",
                "Is this the first document?",
                "Troisième document en français",
            ]
        ).reshape((5, 1))
        data = (
            CountVectorizer(ngram_range=(1, 1)).fit_transform(corpus.ravel()).todense()
        )
        data = numpy.array(data.astype(numpy.float32))

        for sublinear_tf in (False, True):
            for norm in (None, "l1", "l2"):
                for smooth_idf in (False, True):
                    for use_idf in (False, True):
                        model = TfidfTransformer(
                            norm=norm,
                            use_idf=use_idf,
                            smooth_idf=smooth_idf,
                            sublinear_tf=sublinear_tf,
                        )
                        model.fit(data)
                        model_onnx = convert_sklearn(
                            model,
                            "TfidfTransformer",
                            [("input", FloatTensorType([None, data.shape[1]]))],
                            target_opset=TARGET_OPSET,
                        )
                        self.assertTrue(model_onnx is not None)
                        suffix = norm.upper() if norm else ""
                        suffix += "Sub" if sublinear_tf else ""
                        suffix += "Idf" if use_idf else ""
                        suffix += "Smooth" if smooth_idf else ""
                        dump_data_and_model(
                            data,
                            model,
                            model_onnx,
                            basename="SklearnTfidfTransform" + suffix,
                        )


if __name__ == "__main__":
    unittest.main()
