# SPDX-License-Identifier: Apache-2.0


import numpy as np
from ..common._apply_operation import apply_cast
from ..common.data_types import FloatTensorType, Int64TensorType, StringTensorType
from ..proto import onnx_proto
from ..common._registration import register_converter
from ..common._topology import Scope, Operator
from ..common._container import ModelComponentContainer


def convert_sklearn_label_encoder(
    scope: Scope, operator: Operator, container: ModelComponentContainer
):
    op = operator.raw_operator
    op_type = "LabelEncoder"
    attrs = {"name": scope.get_unique_operator_name(op_type)}
    inputs = operator.input_full_names
    classes = op.classes_
    if np.issubdtype(classes.dtype, np.floating):
        attrs["keys_floats"] = classes
    elif np.issubdtype(classes.dtype, np.integer) or classes.dtype == np.bool_:
        attrs["keys_int64s"] = [int(i) for i in classes]
    else:
        attrs["keys_strings"] = np.array([s.encode("utf-8") for s in classes])
    # LabelEncoder v2 requires narrow integral inputs to match the key type.
    if "keys_strings" not in attrs and not isinstance(
        operator.inputs[0].type, (FloatTensorType, Int64TensorType, StringTensorType)
    ):
        cast = scope.get_unique_variable_name("label_input")
        to = (
            onnx_proto.TensorProto.FLOAT
            if "keys_floats" in attrs
            else onnx_proto.TensorProto.INT64
        )
        apply_cast(scope, inputs[0], cast, container, to=to)
        inputs = [cast]
    attrs["values_int64s"] = np.arange(len(classes))

    cop = container.target_opset_any_domain("ai.onnx.ml")
    if cop is not None and cop < 2:
        raise RuntimeError(
            "LabelEncoder requires at least opset 2 for domain 'ai.onnx.ml' "
            "not {}".format(cop)
        )

    container.add_node(
        op_type,
        inputs,
        operator.output_full_names,
        op_domain="ai.onnx.ml",
        op_version=2,
        **attrs,
    )


register_converter("SklearnLabelEncoder", convert_sklearn_label_encoder)
