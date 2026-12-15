# SPDX-License-Identifier: Apache-2.0


import numpy as np
from ..proto import onnx_proto
from ..common.utils_sklearn import imputer_feature_indices
from ..common._registration import register_converter
from ..common.data_types import Int64TensorType, StringTensorType, guess_proto_type
from ..common._topology import Scope, Operator
from ..common._container import ModelComponentContainer
from ..common._apply_operation import apply_concat
from .common import concatenate_variables


def append_missing_indicator(scope, container, operator, input_name, imputed_name):
    """
    Appends the columns of the fitted *MissingIndicator* to the imputed
    values, as scikit-learn does when ``add_indicator=True``.
    """
    op = operator.raw_operator
    features = np.asarray(op.indicator_.features_, dtype=np.int64)
    if features.size == 0:
        container.add_node("Identity", [imputed_name], [operator.outputs[0].full_name])
        return
    mask = scope.get_unique_variable_name("missing_mask")
    missing = op.missing_values
    if isinstance(missing, (float, np.floating)) and np.isnan(missing):
        container.add_node("IsNaN", [input_name], [mask])
    else:
        input_type = guess_proto_type(operator.inputs[0].type)
        if container.target_opset < 11 and input_type in (
            onnx_proto.TensorProto.FLOAT,
            onnx_proto.TensorProto.DOUBLE,
            onnx_proto.TensorProto.FLOAT16,
        ):
            raise RuntimeError(
                "Missing indicators for a numeric sentinel on floating-point inputs "
                "require opset 11 or later."
            )
        value = scope.get_unique_variable_name("missing_value")
        container.add_initializer(value, input_type, [], [missing])
        container.add_node("Equal", [input_name, value], [mask])
    indices = scope.get_unique_variable_name("indicator_features")
    container.add_initializer(
        indices, onnx_proto.TensorProto.INT64, [len(features)], features.tolist()
    )
    selected = scope.get_unique_variable_name("indicator_mask")
    container.add_node("Gather", [mask, indices], [selected], axis=1)
    indicator = scope.get_unique_variable_name("indicator")
    container.add_node(
        "Cast", [selected], [indicator], to=guess_proto_type(operator.outputs[0].type)
    )
    apply_concat(
        scope,
        [imputed_name, indicator],
        operator.outputs[0].full_name,
        container,
        axis=1,
    )


def convert_sklearn_imputer(
    scope: Scope, operator: Operator, container: ModelComponentContainer
):
    op_type = "Imputer"
    attrs = {"name": scope.get_unique_operator_name(op_type)}
    op = operator.raw_operator
    if not hasattr(op, "statistics_"):
        raise RuntimeError("Member statistics_ is not present, was the model fitted?")

    add_indicator = getattr(op, "add_indicator", False)
    if add_indicator and isinstance(operator.inputs[0].type, StringTensorType):
        raise NotImplementedError(
            "add_indicator=True is not supported for string inputs."
        )
    original_features = concatenate_variables(scope, operator.inputs, container)
    concatenated_feature = original_features
    imputed = (
        scope.get_unique_variable_name("imputed")
        if add_indicator
        else operator.outputs[0].full_name
    )
    statistics = op.statistics_
    indices = imputer_feature_indices(op)
    if len(indices) != len(statistics):
        index_name = scope.get_unique_variable_name("retained_columns")
        container.add_initializer(
            index_name, onnx_proto.TensorProto.INT64, [len(indices)], indices
        )
        selected = (
            scope.get_unique_variable_name("selected") if len(indices) else imputed
        )
        container.add_node(
            "Gather", [concatenated_feature, index_name], selected, axis=1
        )
        if not len(indices):
            if add_indicator:
                append_missing_indicator(
                    scope, container, operator, original_features, imputed
                )
            return
        concatenated_feature = selected
        statistics = statistics[indices]

    if isinstance(operator.inputs[0].type, StringTensorType):
        if not isinstance(op.missing_values, (str, np.str_)):
            raise NotImplementedError(
                "The converter is implemented when the missing values "
                "are string not %r." % type(op.missing_values)
            )

        zero = scope.get_unique_variable_name("zero")
        container.add_initializer(zero, onnx_proto.TensorProto.INT64, [1], [0])

        names = []
        for i in range(statistics.size):
            # loop on features
            fill_value = scope.get_unique_variable_name("fillvalue")
            if op.fill_value is None:
                skl_fill_value = statistics[i]
            else:
                skl_fill_value = op.fill_value
            container.add_node(
                "LabelEncoder",
                [zero],
                [fill_value],
                keys_int64s=[0],
                values_strings=[statistics[i]],
                default_string=skl_fill_value,
                op_domain="ai.onnx.ml",
                op_version=2,
            )
            init = scope.get_unique_variable_name("i%d" % i)
            container.add_initializer(init, onnx_proto.TensorProto.INT64, [1], [i])
            name = scope.get_unique_variable_name("impi%d" % i)
            container.add_node(
                "ArrayFeatureExtractor",
                [concatenated_feature, init],
                [name],
                op_domain="ai.onnx.ml",
            )
            cond = scope.get_unique_variable_name("impc%d" % i)
            container.add_node(
                "LabelEncoder",
                [name],
                [cond],
                keys_strings=[str(op.missing_values)],
                values_int64s=[1],
                default_int64=0,
                op_domain="ai.onnx.ml",
                op_version=2,
            )
            condb = scope.get_unique_variable_name("impc%d" % i)
            container.add_node("Cast", [cond], [condb], to=onnx_proto.TensorProto.BOOL)

            repli = scope.get_unique_variable_name("nomiss%d" % i)
            container.add_node("Where", [condb, fill_value, name], [repli])
            names.append(repli)

        apply_concat(scope, names, operator.outputs[0].full_name, container, axis=1)
    else:
        if (
            hasattr(op, "fill_value")
            and isinstance(op.fill_value, str)
            and op.fill_value.lower() != "nan"
        ):
            raise RuntimeError(
                "Imputer cannot fill missing values with a string '%s'." % op.fill_value
            )
        if isinstance(operator.inputs[0].type, Int64TensorType):
            attrs["imputed_value_int64s"] = statistics.astype(np.int64)
            use_int = True
            delta = np.max(np.abs(attrs["imputed_value_int64s"] - statistics))
            if delta != 0:
                raise RuntimeError(
                    "SimpleImputer takes integer as input but nan values are "
                    "replaced by float {} != {}.".format(
                        attrs["imputed_value_int64s"], statistics
                    )
                )
        else:
            attrs["imputed_value_floats"] = statistics.astype(np.float32)
            use_int = False

        if isinstance(op.missing_values, str) and op.missing_values == "NaN":
            attrs["replaced_value_float"] = np.NaN
        elif isinstance(op.missing_values, (int, float, np.integer, np.floating)):
            if use_int:
                ar = np.array([op.missing_values]).astype(np.int64)
                attrs["replaced_value_int64"] = ar[0]
            else:
                attrs["replaced_value_float"] = float(op.missing_values)
        else:
            raise RuntimeError(
                "Unsupported proposed value '{0}'. You may raise an issue at "
                "https://github.com/onnx/sklearn-onnx/issues."
                "".format(op.missing_values)
            )

        container.add_node(
            op_type,
            concatenated_feature,
            imputed,
            op_domain="ai.onnx.ml",
            **attrs,
        )
        if add_indicator:
            append_missing_indicator(
                scope, container, operator, original_features, imputed
            )


register_converter("SklearnImputer", convert_sklearn_imputer)
register_converter("SklearnSimpleImputer", convert_sklearn_imputer)
