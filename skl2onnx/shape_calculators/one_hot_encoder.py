# SPDX-License-Identifier: Apache-2.0


import numpy as np
from ..common._registration import register_shape_calculator
from ..common.data_types import FloatTensorType, Int64TensorType


def calculate_sklearn_one_hot_encoder_output_shapes(operator):
    op = operator.raw_operator
    categories_len = 0
    for index, categories in enumerate(op.categories_):
        categories_len += len(categories)
        if getattr(op, "_infrequent_enabled", False):
            infrequent = op._infrequent_indices[index]
            if infrequent is not None:
                categories_len -= len(infrequent) - 1
        drop_indices = getattr(op, "_drop_idx_after_grouping", None)
        if drop_indices is None:
            drop_indices = getattr(op, "drop_idx_", None)
        if drop_indices is not None and drop_indices[index] is not None:
            categories_len -= 1
    instances = operator.inputs[0].get_first_dimension()
    if np.issubdtype(op.dtype, np.signedinteger):
        operator.outputs[0].type = Int64TensorType([instances, categories_len])
    else:
        operator.outputs[0].type = FloatTensorType([instances, categories_len])


register_shape_calculator(
    "SklearnOneHotEncoder", calculate_sklearn_one_hot_encoder_output_shapes
)
