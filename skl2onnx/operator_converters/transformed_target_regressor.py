# SPDX-License-Identifier: Apache-2.0

import numpy as np
from sklearn.preprocessing import FunctionTransformer

from ..common._apply_operation import apply_exp, apply_identity
from ..common._container import ModelComponentContainer
from ..common._registration import register_converter
from ..common._topology import Operator, Scope


def convert_sklearn_transformed_target_regressor(
    scope: Scope, operator: Operator, container: ModelComponentContainer
):
    transform = operator.raw_operator.transformer_
    if type(transform) is not FunctionTransformer or transform.inv_kw_args:
        raise RuntimeError(
            "TransformedTargetRegressor only supports a FunctionTransformer "
            "without inverse keyword arguments."
        )
    if transform.inverse_func is None:
        apply = apply_identity
    elif transform.inverse_func is np.exp:
        apply = apply_exp
    else:
        raise RuntimeError(
            "TransformedTargetRegressor only supports identity or numpy.exp "
            "as the inverse function."
        )
    apply(scope, operator.inputs[0].full_name, operator.outputs[0].full_name, container)


register_converter(
    "SklearnTransformedTargetRegressor", convert_sklearn_transformed_target_regressor
)
