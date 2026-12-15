# SPDX-License-Identifier: Apache-2.0


from ..proto import onnx_proto
from ..common.data_types import DoubleTensorType, Int64TensorType
from ..common._apply_operation import apply_cast
from ..common._registration import register_converter
from ..common._topology import Scope, Operator
from ..common._container import ModelComponentContainer
from .common import concatenate_variables


def convert_sklearn_binarizer(
    scope: Scope, operator: Operator, container: ModelComponentContainer
):
    feature_name = concatenate_variables(scope, operator.inputs, container)

    if isinstance(operator.inputs[0].type, DoubleTensorType):
        name0 = scope.get_unique_variable_name("cst0")
        name1 = scope.get_unique_variable_name("cst1")
        thres = scope.get_unique_variable_name("th")
        container.add_initializer(name0, onnx_proto.TensorProto.DOUBLE, [], [0.0])
        container.add_initializer(name1, onnx_proto.TensorProto.DOUBLE, [], [1.0])
        container.add_initializer(
            thres,
            onnx_proto.TensorProto.DOUBLE,
            [],
            [float(operator.raw_operator.threshold)],
        )
        binbool = scope.get_unique_variable_name("binbool")
        container.add_node(
            "Greater",
            [feature_name, thres],
            binbool,
            name=scope.get_unique_operator_name("Greater"),
        )
        container.add_node(
            "Where", [binbool, name1, name0], operator.output_full_names, name="Where"
        )
        return

    is_int64 = isinstance(operator.inputs[0].type, Int64TensorType)
    output_name = operator.outputs[0].full_name
    if is_int64:
        # ONNX Runtime only implements Binarizer for float inputs.
        cast_name = scope.get_unique_variable_name("cast_input")
        apply_cast(
            scope, feature_name, cast_name, container, to=onnx_proto.TensorProto.FLOAT
        )
        feature_name = cast_name
        output_name = scope.get_unique_variable_name("binarized")

    op_type = "Binarizer"
    attrs = {
        "name": scope.get_unique_operator_name(op_type),
        "threshold": float(operator.raw_operator.threshold),
    }
    container.add_node(
        op_type,
        feature_name,
        output_name,
        op_domain="ai.onnx.ml",
        **attrs,
    )
    if is_int64:
        apply_cast(
            scope,
            output_name,
            operator.output_full_names,
            container,
            to=onnx_proto.TensorProto.INT64,
        )


register_converter("SklearnBinarizer", convert_sklearn_binarizer)
