# SPDX-License-Identifier: Apache-2.0


from onnx.helper import make_tensor
from onnx import TensorProto
from ..proto import onnx_proto
from ..common._apply_operation import apply_concat, apply_cast
from ..common._registration import register_converter
from ..common._topology import Scope, Operator
from ..common._container import ModelComponentContainer


def convert_sklearn_polynomial_features(
    scope: Scope, operator: Operator, container: ModelComponentContainer
):
    op = operator.raw_operator
    transformed_columns = [None] * (op.n_output_features_)

    n_features = op.n_features_in_ if hasattr(op, "n_features_in_") else op.n_features_
    if hasattr(op, "_min_degree"):
        # scikit-learn >= 1.0
        combinations = op._combinations(
            n_features,
            op._min_degree,
            op._max_degree,
            op.interaction_only,
            op.include_bias,
        )
    else:
        combinations = op._combinations(
            n_features, op.degree, op.interaction_only, op.include_bias
        )

    input_type = operator.inputs[0].type._get_element_onnx_type()
    product_type = TensorProto.DOUBLE if input_type == TensorProto.INT64 else input_type
    input_name = operator.inputs[0].full_name
    if input_type != product_type:
        input_name = scope.get_unique_variable_name("wide_input")
        apply_cast(
            scope, operator.inputs[0].full_name, input_name, container, to=product_type
        )

    # Build each monomial from its prefix. Mul supports double precision on
    # runtimes that do not provide a double ReduceProd kernel.
    columns = []
    for feature in range(n_features):
        index = scope.get_unique_variable_name("index")
        container.add_initializer(index, TensorProto.INT64, [1], [feature])
        column = scope.get_unique_variable_name("column")
        container.add_node("Gather", [input_name, index], column, axis=1)
        columns.append(column)

    products = {(i,): column for i, column in enumerate(columns)}
    for i, comb in enumerate(combinations):
        if not comb:
            shape = scope.get_unique_variable_name("shape")
            unit = scope.get_unique_variable_name("unit")
            container.add_node("Shape", columns[0], shape)
            container.add_node(
                "ConstantOfShape",
                shape,
                unit,
                value=make_tensor("ONE", product_type, [1], [1.0]),
                op_version=9,
            )
            transformed_columns[i] = unit
            continue

        for length in range(2, len(comb) + 1):
            prefix = comb[:length]
            if prefix not in products:
                product = scope.get_unique_variable_name("prod")
                container.add_node(
                    "Mul", [products[prefix[:-1]], columns[prefix[-1]]], product
                )
                products[prefix] = product
        transformed_columns[i] = products[comb]

    if input_type == TensorProto.INT64:
        concat_result_name = scope.get_unique_variable_name("concat_result")

        apply_concat(
            scope,
            list(transformed_columns),
            concat_result_name,
            container,
            axis=1,
        )
        apply_cast(
            scope,
            concat_result_name,
            operator.outputs[0].full_name,
            container,
            to=onnx_proto.TensorProto.INT64,
        )
    else:
        apply_concat(
            scope,
            list(transformed_columns),
            operator.outputs[0].full_name,
            container,
            axis=1,
        )


register_converter("SklearnPolynomialFeatures", convert_sklearn_polynomial_features)
