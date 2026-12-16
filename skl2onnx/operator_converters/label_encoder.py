# SPDX-License-Identifier: Apache-2.0


import numpy as np
from ..common._apply_operation import apply_cast
from ..common.data_types import (
    BooleanTensorType,
    FloatTensorType,
    Int64TensorType,
    StringTensorType,
)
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
    values = np.arange(len(classes))
    input_type = operator.inputs[0].type
    if classes.dtype == np.bool_ and not isinstance(
        input_type, (BooleanTensorType, FloatTensorType, StringTensorType)
    ):
        # LabelEncoder.transform casts to the fitted dtype before lookup:
        # every nonzero integer is True, not an unknown label.
        boolean = scope.get_unique_variable_name("label_bool")
        apply_cast(scope, inputs[0], boolean, container, to=onnx_proto.TensorProto.BOOL)
        inputs = [boolean]
        input_type = BooleanTensorType()

    narrow_input = not isinstance(
        input_type, (FloatTensorType, Int64TensorType, StringTensorType)
    )
    if (
        narrow_input
        and np.issubdtype(classes.dtype, np.floating)
        and classes.dtype.itemsize > 4
    ):
        # FLOAT would merge distinct integers above 2**24. Only integral
        # classes can match these inputs, but keep their original indices.
        valid = (
            (classes == np.trunc(classes)) & (classes >= -(2**63)) & (classes < 2**63)
        )
        if not valid.any():
            raise RuntimeError("LabelEncoder has no classes representable as int64.")
        classes = classes[valid].astype(np.int64)
        values = values[valid]

    if np.issubdtype(classes.dtype, np.floating):
        attrs["keys_floats"] = classes
    elif np.issubdtype(classes.dtype, np.integer) or classes.dtype == np.bool_:
        attrs["keys_int64s"] = [int(i) for i in classes]
    else:
        attrs["keys_strings"] = np.array([s.encode("utf-8") for s in classes])
    # LabelEncoder v2 requires narrow integral inputs to match the key type.
    if "keys_strings" not in attrs and narrow_input:
        cast = scope.get_unique_variable_name("label_input")
        to = (
            onnx_proto.TensorProto.FLOAT
            if "keys_floats" in attrs
            else onnx_proto.TensorProto.INT64
        )
        apply_cast(scope, inputs[0], cast, container, to=to)
        inputs = [cast]
    attrs["values_int64s"] = values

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
