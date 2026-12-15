# SPDX-License-Identifier: Apache-2.0


import numpy as np
from ..common.data_types import DoubleTensorType, guess_numpy_type
from ..common._registration import register_shape_calculator


def random_projection_shape_calculator(operator):
    """Shape calculator for PowerTransformer"""
    inputs = operator.inputs[0]
    op = operator.raw_operator
    n = inputs.get_first_dimension()
    c = op.components_.shape[0]
    dtype = guess_numpy_type(inputs.type)
    if dtype == np.float64 or np.issubdtype(dtype, np.integer):
        operator.outputs[0].type = DoubleTensorType([n, c])
    else:
        operator.outputs[0].type.shape = [n, c]


register_shape_calculator(
    "SklearnGaussianRandomProjection", random_projection_shape_calculator
)
