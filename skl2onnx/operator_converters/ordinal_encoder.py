# SPDX-License-Identifier: Apache-2.0
import copy

import numpy as np

from ..common._apply_operation import apply_cast, apply_concat, apply_reshape
from ..common._container import ModelComponentContainer
from ..common.data_types import (
    BooleanTensorType,
    DoubleTensorType,
    FloatTensorType,
    Int64TensorType,
    Int32TensorType,
    Int16TensorType,
)
from ..common._registration import register_converter
from ..common._topology import Scope, Operator
from ..proto import onnx_proto


def _lookup_double_codes(scope, container, column, categories, codes, default, output):
    # Numeric OrdinalEncoder categories are sorted; a fitted NaN is last.
    # Find the first key >= each input, keeping one index pair per row.
    def constant(name, proto, array):
        result = scope.get_unique_variable_name(name)
        container.add_initializer(result, proto, list(array.shape), array.ravel())
        return result

    def node(op, *inputs):
        result = scope.get_unique_variable_name(op.lower())
        container.add_node(op, list(inputs), result)
        return result

    i64 = onnx_proto.TensorProto.INT64
    code_type = onnx_proto.TensorProto.FLOAT if codes.dtype == np.float32 else i64
    keys = constant(
        "keys", onnx_proto.TensorProto.DOUBLE, np.append(categories, np.nan)
    )
    values = constant("codes", code_type, np.append(codes, default).astype(codes.dtype))
    lo = constant("first", i64, np.array(0))
    end = constant("end", i64, np.array(len(categories)))
    hi = end
    one = constant("one", i64, np.array(1))
    two = constant("two", i64, np.array(2))
    for _ in range(len(categories).bit_length()):
        mid = node("Div", node("Add", lo, hi), two)
        below = node("Less", node("Gather", keys, mid), column)
        lo = node("Where", below, node("Add", mid, one), lo)
        hi = node("Where", below, hi, mid)
    match = node("Equal", column, node("Gather", keys, lo))
    # The trailing NaN also provides a valid index for inputs above all keys.
    index = node("Where", match, lo, end)
    container.add_node("Gather", [values, index], output)


def convert_sklearn_ordinal_encoder(
    scope: Scope, operator: Operator, container: ModelComponentContainer
):
    ordinal_op = operator.raw_operator
    result = []
    input_idx = 0
    dimension_idx = 0

    # handle the 'handle_unknown=use_encoded_value' case
    use_float = (
        False
        if ordinal_op.unknown_value is None
        else isinstance(ordinal_op.unknown_value, float)
        or np.isnan(ordinal_op.unknown_value)
    )
    # A missing category may require a floating result even when the unknown
    # category has an integral code.
    if getattr(ordinal_op, "_missing_indices", {}) and np.issubdtype(
        ordinal_op.dtype, np.floating
    ):
        use_float = True
    default_value = (
        None
        if ordinal_op.handle_unknown == "error"
        else (
            float(ordinal_op.unknown_value)
            if use_float
            else int(ordinal_op.unknown_value)
        )
    )

    ordinal_categories = ordinal_op.categories_
    cast_inputs = {}

    for feature_idx, categories in enumerate(ordinal_categories):
        if len(categories) == 0:
            continue

        if (
            hasattr(ordinal_op, "_infrequent_enabled")
            and ordinal_op._infrequent_enabled
        ):
            default_to_infrequent_mappings = ordinal_op._default_to_infrequent_mappings[
                feature_idx
            ]
        else:
            default_to_infrequent_mappings = None

        current_input = operator.inputs[input_idx]
        if isinstance(current_input.type, BooleanTensorType):
            # Neither ArrayFeatureExtractor nor LabelEncoder accepts bool.
            # Cast the whole input once, before extracting individual columns.
            if input_idx not in cast_inputs:
                cast_input = scope.declare_local_variable(
                    "boolean_as_int64",
                    Int64TensorType(copy.copy(current_input.type.shape)),
                )
                apply_cast(
                    scope,
                    current_input.onnx_name,
                    cast_input.onnx_name,
                    container,
                    to=onnx_proto.TensorProto.INT64,
                )
                cast_inputs[input_idx] = cast_input
            current_input = cast_inputs[input_idx]
        if current_input.get_second_dimension() == 1:
            feature_column = current_input
            input_idx += 1
        else:
            index_name = scope.get_unique_variable_name("index")
            container.add_initializer(
                index_name, onnx_proto.TensorProto.INT64, [], [dimension_idx]
            )

            feature_column = scope.declare_local_variable(
                "feature_column",
                current_input.type.__class__([current_input.get_first_dimension(), 1]),
            )

            container.add_node(
                "ArrayFeatureExtractor",
                [current_input.onnx_name, index_name],
                feature_column.onnx_name,
                op_domain="ai.onnx.ml",
                name=scope.get_unique_operator_name("ArrayFeatureExtractor"),
            )

            dimension_idx += 1
            if dimension_idx == current_input.get_second_dimension():
                dimension_idx = 0
                input_idx += 1

        to = None
        double_keys = (
            isinstance(current_input.type, DoubleTensorType)
            and container.target_opset >= 11
        )
        if isinstance(current_input.type, DoubleTensorType) and not double_keys:
            to = onnx_proto.TensorProto.FLOAT
        if isinstance(current_input.type, (Int16TensorType, Int32TensorType)):
            to = onnx_proto.TensorProto.INT64
        if to is not None:
            dtype = (
                Int64TensorType
                if to == onnx_proto.TensorProto.INT64
                else FloatTensorType
            )
            casted_feature_column = scope.declare_local_variable(
                "casted_feature_column", dtype(copy.copy(feature_column.type.shape))
            )

            apply_cast(
                scope,
                feature_column.onnx_name,
                casted_feature_column.onnx_name,
                container,
                to=to,
            )

            feature_column = casted_feature_column

        attrs = {"name": scope.get_unique_operator_name("LabelEncoder")}

        if isinstance(feature_column.type, FloatTensorType):
            attrs["keys_floats"] = np.array(
                [float(s) for s in categories], dtype=np.float32
            )
        elif isinstance(feature_column.type, Int64TensorType):
            attrs["keys_int64s"] = np.array(
                [int(s) for s in categories], dtype=np.int64
            )
        elif not double_keys:
            attrs["keys_strings"] = np.array(
                [str(s).encode("utf-8") for s in categories]
            )

        # hanlde encoded_missing_value
        key = "values_floats" if use_float else "values_int64s"
        dtype = np.float32 if use_float else np.int64
        fitted_missing = feature_idx in getattr(ordinal_op, "_missing_indices", {})
        if fitted_missing:
            encoded_missing_value = np.array(
                [ordinal_op.encoded_missing_value], dtype=dtype
            )

            # handle max_categories or min_frequency
            if default_to_infrequent_mappings is not None:
                attrs[key] = np.concatenate(
                    (
                        np.array(default_to_infrequent_mappings, dtype=dtype),
                        encoded_missing_value,
                    )
                )
            else:
                attrs[key] = np.concatenate(
                    (
                        np.arange(len(categories) - 1).astype(dtype),
                        encoded_missing_value,
                    )
                )
        else:
            # handle max_categories or min_frequency
            if default_to_infrequent_mappings is not None:
                attrs[key] = np.array(default_to_infrequent_mappings, dtype=dtype)
            else:
                attrs[key] = np.arange(len(categories)).astype(dtype)

        if default_value or (
            isinstance(default_value, float) and np.isnan(default_value)
        ):
            attrs["default_float" if use_float else "default_int64"] = default_value

        result.append(scope.get_unique_variable_name("ordinal_output"))
        label_encoder_output = scope.get_unique_variable_name("label_encoder")

        if double_keys:
            _lookup_double_codes(
                scope,
                container,
                feature_column.onnx_name,
                categories,
                attrs[key],
                (
                    default_value
                    if default_value is not None
                    else (-0.0 if use_float else -1)
                ),
                label_encoder_output,
            )
        else:
            container.add_node(
                "LabelEncoder",
                feature_column.onnx_name,
                label_encoder_output,
                op_domain="ai.onnx.ml",
                op_version=2,
                **attrs,
            )
        if fitted_missing and isinstance(
            feature_column.type, (FloatTensorType, DoubleTensorType)
        ):
            missing = scope.get_unique_variable_name("is_missing")
            missing_code = scope.get_unique_variable_name("missing_code")
            masked = scope.get_unique_variable_name("encoded_column")
            container.add_node("IsNaN", feature_column.onnx_name, missing)
            container.add_initializer(
                missing_code,
                (
                    onnx_proto.TensorProto.FLOAT
                    if use_float
                    else onnx_proto.TensorProto.INT64
                ),
                [],
                encoded_missing_value,
            )
            container.add_node(
                "Where", [missing, missing_code, label_encoder_output], masked
            )
            label_encoder_output = masked
        apply_reshape(
            scope,
            label_encoder_output,
            result[-1],
            container,
            desired_shape=(-1, 1),
        )

    concat_result_name = scope.get_unique_variable_name("concat_result")
    apply_concat(scope, result, concat_result_name, container, axis=1)
    cast_type = (
        onnx_proto.TensorProto.FLOAT
        if np.issubdtype(ordinal_op.dtype, np.floating)
        else onnx_proto.TensorProto.INT64
    )
    apply_cast(
        scope, concat_result_name, operator.output_full_names, container, to=cast_type
    )


register_converter("SklearnOrdinalEncoder", convert_sklearn_ordinal_encoder)
