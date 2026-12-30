# SPDX-License-Identifier: Apache-2.0


import numpy as np
from sklearn import __version__ as sklearn_version
from ..common._apply_operation import (
    apply_cast,
    apply_concat,
    apply_reducesum,
    apply_reshape,
    apply_sub,
)
from ..common.data_types import (
    Int64TensorType,
    StringTensorType,
    Int32TensorType,
    FloatTensorType,
    DoubleTensorType,
)
from ..common._registration import register_converter
from ..common._topology import Scope, Operator
from ..common._container import ModelComponentContainer
from ..proto import onnx_proto


def convert_sklearn_one_hot_encoder(
    scope: Scope, operator: Operator, container: ModelComponentContainer
):
    """
    Converts *OneHotEncoder* into ONNX.
    It supports multiple inputs of types
    string or int64.

    Set ``options={id(encoder): {"nan": True}}`` to emit NaN instead of
    zero for inactive categories, including ignored unknown categories.
    Use this only when a downstream estimator such as XGBoost learned
    to treat absent sparse entries as missing. A ColumnTransformer may
    densify its output, so check its fitted ``sparse_output_`` first.
    The default is to emit zeros.
    """
    ohe_op = operator.raw_operator

    if len(operator.inputs) > 1:
        all_shapes = [inp.type.shape[1] for inp in operator.inputs]
        if any(map(lambda x: not isinstance(x, int) or x < 1, all_shapes)):
            raise RuntimeError(
                "Shapes must be known when OneHotEncoder is converted. "
                "There are {} inputs with the following number of columns "
                "{}.".format(len(operator.inputs), all_shapes)
            )
        total = sum(all_shapes)
        if total != len(ohe_op.categories_):
            raise RuntimeError(
                "Mismatch between the number of sets of categories {} and "
                "the total number of inputs columns {}.".format(
                    len(ohe_op.categories_), total
                )
            )

        enum_cats = []
        index_inputs = 0

        for index, cats in enumerate(ohe_op.categories_):
            n_cats = None
            if ohe_op._infrequent_enabled:
                infrequent = ohe_op._infrequent_indices[index]
                if infrequent is not None:
                    frequent = np.delete(cats, infrequent)
                    n_cats = len(frequent)
                    cats = np.concatenate((frequent, cats[infrequent]))
            while sum(all_shapes[: index_inputs + 1]) <= index:
                index_inputs += 1
            index_in_input = index - sum(all_shapes[:index_inputs])

            inp = operator.inputs[index_inputs]
            assert isinstance(
                inp.type,
                (
                    Int64TensorType,
                    StringTensorType,
                    Int32TensorType,
                    FloatTensorType,
                    DoubleTensorType,
                ),
            ), (
                f"{type(inp.type)} input datatype not yet supported. "
                f"You may raise an issue at "
                f"https://github.com/onnx/sklearn-onnx/issues"
            )

            if all_shapes[index_inputs] == 1:
                assert index_in_input == 0
                afeat = False
            else:
                afeat = True
            enum_cats.append(
                (afeat, index_in_input, inp.full_name, cats, inp.type, n_cats)
            )
    else:
        inp = operator.inputs[0]
        assert isinstance(
            inp.type,
            (
                Int64TensorType,
                StringTensorType,
                Int32TensorType,
                FloatTensorType,
                DoubleTensorType,
            ),
        ), (
            f"{type(inp.type)} input datatype not yet supported. "
            f"You may raise an issue at "
            f"https://github.com/onnx/sklearn-onnx/issues"
        )

        enum_cats = []
        for index, cats in enumerate(ohe_op.categories_):
            if (
                ohe_op._infrequent_enabled
                and ohe_op._infrequent_indices[index] is not None
            ):
                raise NotImplementedError(
                    f"Infrequent categories are not implemented for {cats}."
                )
            enum_cats.append((True, index, inp.full_name, cats, inp.type, None))

    unknown_mode = ohe_op.handle_unknown
    if unknown_mode == "warn":
        # "warn" started grouping unknowns in scikit-learn 1.8.
        release = tuple(int(part) for part in sklearn_version.split(".")[:2])
        unknown_mode = "infrequent_if_exist" if release >= (1, 8) else "ignore"

    result, categories_len = [], 0
    for index, enum_c in enumerate(enum_cats):
        afeat, index_in, name, categories, inp_type, n_cats = enum_c
        container.debug(
            "[conv.OneHotEncoder] cat %r/%r name=%r type=%r",
            index + 1,
            len(enum_cats),
            name,
            inp_type,
        )
        if len(categories) == 0:
            continue
        if afeat:
            index_name = scope.get_unique_variable_name(name + str(index_in))
            container.add_initializer(
                index_name, onnx_proto.TensorProto.INT64, [1], [index_in]
            )
            out_name = scope.get_unique_variable_name(name + str(index_in))
            container.add_node(
                "Gather",
                [name, index_name],
                out_name,
                axis=1,
                name=scope.get_unique_operator_name("Gather"),
            )
            name = out_name

        attrs = {"name": scope.get_unique_operator_name("OneHotEncoder")}
        group_unknown = unknown_mode == "infrequent_if_exist"
        attrs["zeros"] = int(unknown_mode == "ignore" or group_unknown)

        # When unknowns share the rare bucket, only frequent keys need columns.
        if (
            group_unknown
            and n_cats
            and isinstance(
                inp_type, (Int32TensorType, Int64TensorType, StringTensorType)
            )
        ):
            categories = categories[:n_cats]

        ohe_output = None
        if isinstance(inp_type, (Int64TensorType, Int32TensorType)):
            attrs["cats_int64s"] = categories.astype(np.int64)
        elif isinstance(inp_type, StringTensorType):
            attrs["cats_strings"] = np.array(
                [str(s).encode("utf-8") for s in categories]
            )
        elif isinstance(inp_type, (FloatTensorType, DoubleTensorType)):
            # The ML OneHotEncoder consumes integer codes. Match the original
            # floating values first, so fractions and out-of-range values never
            # pass through a float-to-int cast. Index zero is the unknown code.
            double = isinstance(inp_type, DoubleTensorType)
            dtype = np.float64 if double else np.float32
            proto = (
                onnx_proto.TensorProto.DOUBLE
                if double
                else onnx_proto.TensorProto.FLOAT
            )
            direct_output = n_cats is None and attrs["zeros"]
            lookup_keys = [] if direct_output else [np.nan]
            for c in categories:
                if not (-(2**63) <= int(c) < 2**63 and int(c) == c):
                    raise RuntimeError(f"Category {c!r} is not an int64.")
                # A key that the input type cannot represent must never match.
                key = dtype(c)
                lookup_keys.append(key if int(key) == int(c) else np.nan)
            keys = scope.get_unique_variable_name("category_keys")
            container.add_initializer(keys, proto, [len(lookup_keys)], lookup_keys)
            matches = scope.get_unique_variable_name("matches")
            if container.target_opset >= 11:
                container.add_node("Equal", [name, keys], matches)
            else:
                # Floating-point Equal is unavailable before opset 11.
                diff = scope.get_unique_variable_name("difference")
                different = scope.get_unique_variable_name("different")
                if container.target_opset < 7:
                    # Sub-6 broadcasts only its right input.
                    column = scope.get_unique_variable_name("repeated_column")
                    apply_concat(
                        scope, [name] * len(lookup_keys), column, container, axis=1
                    )
                    apply_sub(
                        scope, [column, keys], diff, container, axis=1, broadcast=1
                    )
                else:
                    apply_sub(scope, [name, keys], diff, container)
                apply_cast(
                    scope, diff, different, container, to=onnx_proto.TensorProto.BOOL
                )
                container.add_node("Not", different, matches)
            flags = scope.get_unique_variable_name("matched_categories")
            apply_cast(
                scope, matches, flags, container, to=onnx_proto.TensorProto.FLOAT
            )
            if direct_output:
                ohe_output = scope.get_unique_variable_name("one_hot")
                apply_reshape(
                    scope,
                    flags,
                    ohe_output,
                    container,
                    desired_shape=[-1, 1, len(categories)],
                )
            else:
                codes = scope.get_unique_variable_name("category_index")
                if container.target_opset < 12:
                    fallback_bias = scope.get_unique_variable_name("fallback_bias")
                    scores = scope.get_unique_variable_name("category_scores")
                    container.add_initializer(
                        fallback_bias,
                        onnx_proto.TensorProto.FLOAT,
                        [len(lookup_keys)],
                        [-0.5] + [0.0] * len(categories),
                    )
                    apply_sub(
                        scope,
                        [flags, fallback_bias],
                        scores,
                        container,
                        axis=1,
                        broadcast=1,
                    )
                    flags = scores
                container.add_node("ArgMax", flags, codes, axis=1, keepdims=1)
                name = codes
                if n_cats is not None:
                    # Code zero stays unknown for ignore/error. All fitted rare
                    # categories share the last code before one-hot expansion.
                    bucket = n_cats + 1
                    lookup = scope.get_unique_variable_name("category_codes")
                    name = scope.get_unique_variable_name("grouped_category")
                    mapping = np.minimum(np.arange(len(categories) + 1), bucket)
                    if group_unknown:
                        mapping[0] = bucket
                    container.add_initializer(
                        lookup, onnx_proto.TensorProto.INT64, mapping.shape, mapping
                    )
                    container.add_node("Gather", [lookup, codes], name)
                    categories = categories[:bucket]

                attrs["cats_int64s"] = np.arange(1, len(categories) + 1, dtype=np.int64)
        else:
            raise RuntimeError(
                f"Input type {inp_type} is not supported for OneHotEncoder. "
                f"Ideally, it should either be integer or strings."
            )

        if isinstance(inp_type, (Int32TensorType, Int64TensorType)):
            cast_feature = scope.get_unique_variable_name("cast")
            apply_cast(
                scope, name, cast_feature, container, to=onnx_proto.TensorProto.INT64
            )
            name = cast_feature

        if ohe_output is None:
            ohe_output = scope.get_unique_variable_name(name + "out")
            container.add_node(
                "OneHotEncoder", name, ohe_output, op_domain="ai.onnx.ml", **attrs
            )

        if (
            hasattr(ohe_op, "drop_idx_")
            and ohe_op.drop_idx_ is not None
            and ohe_op.drop_idx_[index] is not None
        ):
            assert n_cats is None, (
                "drop_idx_ not implemented where there infrequent_categories"
            )
            extracted_outputs_name = scope.get_unique_variable_name("extracted_outputs")
            indices_to_keep_name = scope.get_unique_variable_name("indices_to_keep")
            indices_to_keep = np.delete(
                np.arange(len(categories)), ohe_op.drop_idx_[index]
            )
            container.add_initializer(
                indices_to_keep_name,
                onnx_proto.TensorProto.INT64,
                indices_to_keep.shape,
                indices_to_keep,
            )
            container.add_node(
                "Gather",
                [ohe_output, indices_to_keep_name],
                extracted_outputs_name,
                axis=-1,
                name=scope.get_unique_operator_name("Gather"),
            )
            ohe_output, categories = extracted_outputs_name, indices_to_keep
        elif n_cats is not None and not isinstance(
            inp_type, (FloatTensorType, DoubleTensorType)
        ):
            frequent = ohe_output
            rare = scope.get_unique_variable_name("rare")
            if group_unknown:
                count = scope.get_unique_variable_name("frequent_match")
                one = scope.get_unique_variable_name("one")
                container.add_initializer(one, onnx_proto.TensorProto.FLOAT, [1], [1.0])
                apply_reducesum(scope, frequent, count, container, axes=[2])
                if n_cats:
                    # No frequent match means the value is rare or unseen.
                    apply_sub(scope, [one, count], rare, container)
                else:
                    # All values, including unseen ones, share the only bucket.
                    container.add_node("Max", [one, count], rare)
            else:
                tail = ohe_output
                if n_cats:
                    frequent = scope.get_unique_variable_name("frequent")
                    tail = scope.get_unique_variable_name("infrequent")
                    sizes = [n_cats, len(categories) - n_cats]
                    if container.target_opset < 13:
                        container.add_node(
                            "Split", ohe_output, [frequent, tail], axis=2, split=sizes
                        )
                    else:
                        split_name = scope.get_unique_variable_name("split_name")
                        container.add_initializer(
                            split_name, onnx_proto.TensorProto.INT64, [2], sizes
                        )
                        container.add_node(
                            "Split", [ohe_output, split_name], [frequent, tail], axis=2
                        )
                apply_reducesum(scope, tail, rare, container, axes=[2])
            if n_cats:
                ohe_output = scope.get_unique_variable_name("grouped")
                apply_concat(scope, [frequent, rare], ohe_output, container, axis=-1)
            else:
                ohe_output = rare

        result.append(ohe_output)
        categories_len += len(categories) if n_cats is None else n_cats + 1

    if len(result) == 1:
        concat_result_name = result[0]
    else:
        concat_result_name = scope.get_unique_variable_name("concat_result")
        apply_concat(scope, result, concat_result_name, container, axis=-1)

    reshape_input = concat_result_name
    if container.get_options(ohe_op, dict(nan=False))["nan"]:
        if not np.issubdtype(ohe_op.dtype, np.floating):
            raise ValueError("OneHotEncoder with nan=True requires a floating dtype.")
        if container.target_opset < 9:
            raise ValueError("OneHotEncoder with nan=True requires opset >= 9.")
        # Apply once after dropping and grouping categories, while values
        # are still binary. Casting to bool also works before Equal opset 11.
        active = scope.get_unique_variable_name("active")
        apply_cast(
            scope, concat_result_name, active, container, to=onnx_proto.TensorProto.BOOL
        )
        missing = scope.get_unique_variable_name("missing")
        container.add_initializer(missing, onnx_proto.TensorProto.FLOAT, [1], [np.nan])
        reshape_input = scope.get_unique_variable_name("encoded")
        container.add_node(
            "Where", [active, concat_result_name, missing], reshape_input
        )
    elif np.issubdtype(ohe_op.dtype, np.signedinteger):
        reshape_input = scope.get_unique_variable_name("cast")
        apply_cast(
            scope,
            concat_result_name,
            reshape_input,
            container,
            to=onnx_proto.TensorProto.INT64,
        )
    apply_reshape(
        scope,
        reshape_input,
        operator.output_full_names,
        container,
        desired_shape=(-1, categories_len),
    )


register_converter(
    "SklearnOneHotEncoder",
    convert_sklearn_one_hot_encoder,
    options={"nan": [True, False]},
)
