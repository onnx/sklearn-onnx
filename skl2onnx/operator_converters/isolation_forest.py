# SPDX-License-Identifier: Apache-2.0

import numpy as np

from ..common._registration import register_converter
from ..common.data_types import FloatTensorType, guess_numpy_type
from ..common.tree_ensemble import (
    add_tree_to_attribute_pairs,
    get_default_tree_regressor_attribute_pairs,
)
from ..proto import onnx_proto
from ..algebra.onnx_ops import (
    OnnxTreeEnsembleRegressor_1,
    OnnxAdd,
    OnnxCast,
    OnnxDiv,
    OnnxIdentity,
    OnnxLess,
    OnnxMul,
    OnnxNeg,
    OnnxPow,
    OnnxReduceSumApi11,
)


def _average_path_length(n_samples):
    """
    Average path length of an unsuccessful search in a binary search
    tree built from *n_samples* points, as defined by scikit-learn's
    ``IsolationForest``: 0 for n <= 1, 1 for n == 2 and
    ``2 * (log(n - 1) + euler_gamma) - 2 * (n - 1) / n`` otherwise.
    """
    n = np.asarray(n_samples, dtype=np.float64)
    res = np.zeros(n.shape, dtype=np.float64)
    res[n == 2] = 1.0
    big = n > 2
    res[big] = (
        2.0 * (np.log(n[big] - 1.0) + np.euler_gamma) - 2.0 * (n[big] - 1.0) / n[big]
    )
    return res


def _split_leaf_values(values, n_trees):
    """
    Splits non-negative float64 *values* into float32 parts.

    Returns an array *parts* of shape ``(n_parts, len(values))`` such that
    ``parts.sum(axis=0) == values`` and every part is exactly representable
    as a float32 holding ``24 - ceil(log2(n_trees))`` significant bits at a
    fixed position. Any sum of *n_trees* parts of the same row is then exact
    in float32, so TreeEnsembleRegressor sums the parts of the leaves reached
    by a sample without rounding, in any order.
    """
    values = np.asarray(values, dtype=np.float64)
    bits = int(np.ceil(np.log2(n_trees))) if n_trees > 1 else 0
    if bits >= 24 or not np.all(np.isfinite(values)) or values.min() < 0:
        raise RuntimeError(
            "Unable to split leaf values for %d trees, min=%r, max=%r."
            % (n_trees, values.min(), values.max())
        )
    vmax = values.max()
    if vmax == 0:
        return np.zeros((1, values.shape[0]), dtype=np.float64)
    # Every value is below 2**exp, a sum of n_trees values below
    # 2**(exp + bits): a multiple of quantum below it holds on 24 bits.
    exp = int(np.frexp(vmax)[1])
    quantum = np.ldexp(1.0, exp + bits - 24)
    parts = []
    rest = values
    while np.any(rest != 0):
        if len(parts) > 64 or quantum < np.ldexp(1.0, -126):
            raise RuntimeError("Unable to split leaf values, max=%r." % vmax)
        part = np.floor(rest / quantum) * quantum
        parts.append(part)
        # rest - part is exact and below quantum, a sum of n_trees of them
        # is below 2**bits * quantum.
        rest = rest - part
        quantum = np.ldexp(quantum, bits - 24)
    return np.array(parts)


def _node_depths(tree):
    """Depth of every node, the root being at depth 1 as in scikit-learn."""
    depths = np.zeros(tree.node_count, dtype=np.float64)
    depths[0] = 1.0
    stack = [0]
    while stack:
        node = stack.pop()
        for child in (tree.children_left[node], tree.children_right[node]):
            if child != -1:
                depths[child] = depths[node] + 1.0
                stack.append(child)
    return depths


def convert_sklearn_isolation_forest(
    scope,
    operator,
    container,
    op_type="TreeEnsembleRegressor",
    op_domain="ai.onnx.ml",
    op_version=1,
):
    """
    Converts an *IsolationForest*.

    For every sample, scikit-learn sums over all trees the depth of the
    leaf the sample falls into, adjusted by the average path length of the
    training samples left in that leaf. That value only depends on the
    leaf, so it is computed here once per leaf in float64 and split into a
    few float32 parts. A single *TreeEnsembleRegressor* sums every part over
    the trees without rounding, one output per part, and the parts are then
    added in float64. The graph node count therefore does not grow with
    the number of trees.
    """
    op = operator.raw_operator
    outputs = operator.outputs
    opv = container.target_opset
    if opv < 7:
        # Add and Mul only support numpy-style broadcasting since opset 7.
        raise RuntimeError(
            "This converter requires at least opset 7 for the main domain, got %r."
            % opv
        )
    options = container.get_options(op, dict(score_samples=None))

    dtype = guess_numpy_type(operator.inputs[0].type)
    proto_dtype = (
        onnx_proto.TensorProto.DOUBLE
        if dtype == np.float64
        else onnx_proto.TensorProto.FLOAT
    )

    # scikit-learn evaluates the trees on a float32 copy of the features.
    input_name = operator.inputs[0]
    if not isinstance(operator.inputs[0].type, FloatTensorType):
        input_name = OnnxCast(
            input_name, to=onnx_proto.TensorProto.FLOAT, op_version=opv
        )

    # score_samples = -2 ** (-depth_sum / (n_estimators * c(max_samples)))
    norm = _average_path_length([op.max_samples_])[0]
    n_estimators = len(op.estimators_)
    label_tolerance = 0.0

    if norm == 0 or all(e.tree_.node_count == 1 for e in op.estimators_):
        # Every sample gets the same score: either max_samples is 1 and
        # scikit-learn sets the normalized depth to 1 (score -0.5) whatever
        # the depth of trees kept by warm_start, or every tree is a single
        # leaf (constant training data). The decision is then close to 0 and
        # its sign depends on scikit-learn's float64 rounding, so score and
        # decision are computed here the same way and stored as constants.
        if norm == 0:
            score = -0.5
        else:
            depths = 0.0
            for estimator in op.estimators_:
                n_root = estimator.tree_.n_node_samples[:1]
                depths += 1.0 + _average_path_length(n_root)[0] - 1.0
            score = -(2.0 ** (-depths / (n_estimators * norm)))
        # A tree made of a single leaf of weight 0 gives a zero for every
        # sample, missing values included, without evaluating the forest.
        attrs = get_default_tree_regressor_attribute_pairs()
        attrs.update(
            n_targets=1,
            nodes_treeids=[0],
            nodes_nodeids=[0],
            nodes_featureids=[0],
            nodes_modes=["LEAF"],
            nodes_values=[0.0],
            nodes_truenodeids=[0],
            nodes_falsenodeids=[0],
            nodes_missing_value_tracks_true=[0],
            nodes_hitrates=[1.0],
            target_treeids=[0],
            target_nodeids=[0],
            target_ids=[0],
            target_weights=[0.0],
        )
        zeros = OnnxCast(
            OnnxTreeEnsembleRegressor_1(input_name, op_version=1, **attrs),
            to=onnx_proto.TensorProto.DOUBLE,
            op_version=opv,
        )
        score_samples = OnnxAdd(
            zeros, np.array([score], dtype=np.float64), op_version=opv
        )
        decision = OnnxAdd(
            zeros, np.array([score - op.offset_], dtype=np.float64), op_version=opv
        )
    else:
        # TreeEnsembleRegressor-1 only works in float32, too coarse for leaf
        # values such as depth + c(n) - 1: once rounded, a decision equal to
        # 0 in scikit-learn becomes slightly negative and the label flips.
        # Every leaf value is therefore split into a few float32 parts (see
        # _split_leaf_values), the ensemble sums each part over the trees in
        # a separate output without any rounding, and the parts are added
        # in float64.
        attrs = get_default_tree_regressor_attribute_pairs()
        attrs["post_transform"] = "NONE"
        attrs["aggregate_function"] = "SUM"
        leaves = []
        leaf_values = []
        for tree_id, (estimator, features) in enumerate(
            zip(op.estimators_, op.estimators_features_)
        ):
            tree = estimator.tree_
            first_node = len(attrs["nodes_featureids"])
            first_leaf = len(attrs["target_nodeids"])
            add_tree_to_attribute_pairs(
                attrs, False, tree, tree_id, 1.0, 0, False, True, dtype=np.float32
            )
            # Each tree is trained on a subset of the features: map its
            # feature indices back to the columns of the input.
            features = np.asarray(features, dtype=np.int64)
            attrs["nodes_featureids"][first_node:] = [
                int(features[f]) for f in attrs["nodes_featureids"][first_node:]
            ]
            # Value of a leaf: depth of the leaf + average path length of the
            # training samples in the leaf - 1, as in
            # IsolationForest._compute_score_samples.
            values = (
                _node_depths(tree) + _average_path_length(tree.n_node_samples) - 1.0
            )
            for node_id in attrs["target_nodeids"][first_leaf:]:
                leaves.append((tree_id, node_id))
                leaf_values.append(values[node_id])
            # The leaf weights are added below, once split.
            for key in ["target_treeids", "target_nodeids", "target_ids"]:
                del attrs[key][first_leaf:]
            del attrs["target_weights"][first_leaf:]

        parts = _split_leaf_values(leaf_values, n_estimators)
        attrs["n_targets"] = parts.shape[0]
        for target_id, part in enumerate(parts):
            for (tree_id, node_id), weight in zip(leaves, part):
                if weight != 0:
                    attrs["target_treeids"].append(tree_id)
                    attrs["target_nodeids"].append(node_id)
                    attrs["target_ids"].append(target_id)
                    attrs["target_weights"].append(float(weight))

        # The parts are added in float64, ReduceSum may not add them in the
        # order scikit-learn adds the trees, so the sum may differ by one ulp,
        # which only matters for a decision of exactly 0 in scikit-learn.
        depths = OnnxReduceSumApi11(
            OnnxCast(
                OnnxTreeEnsembleRegressor_1(input_name, op_version=1, **attrs),
                to=onnx_proto.TensorProto.DOUBLE,
                op_version=opv,
            ),
            axes=[1],
            keepdims=1,
            op_version=opv,
        )
        norm_depth = OnnxDiv(
            depths, np.array([n_estimators * norm], dtype=np.float64), op_version=opv
        )
        score_samples = OnnxNeg(
            OnnxPow(
                np.array([2], dtype=np.float64),
                OnnxNeg(norm_depth, op_version=opv),
                op_version=opv,
            ),
            op_version=opv,
        )
        # decision_function = score_samples - offset_
        decision = OnnxAdd(
            score_samples, np.array([-op.offset_], dtype=np.float64), op_version=opv
        )
        # The split representation reconstructs the mathematical depth sum
        # more accurately than scikit-learn's sequential float64 additions.
        # At an exact contamination boundary the two orders can differ by a
        # few ulps. Apply a forward-error bound only to the label comparison;
        # the score and decision outputs remain unmodified. Constant forests
        # use the exact scikit-learn calculation above and need no tolerance.
        label_tolerance = np.finfo(np.float64).eps * (n_estimators + 4)

    # predict = -1 for outliers, 1 otherwise. The label is taken from the
    # float64 decision, before it is cast to float32.
    less = OnnxLess(
        decision, np.array([-label_tolerance], dtype=np.float64), op_version=opv
    )
    predict = OnnxAdd(
        OnnxMul(
            OnnxCast(less, op_version=opv, to=onnx_proto.TensorProto.INT64),
            np.array([-2], dtype=np.int64),
            op_version=opv,
        ),
        np.array([1], dtype=np.int64),
        op_version=opv,
        output_names=outputs[0].full_name,
    )
    predict.set_onnx_name_prefix("predict")
    predict.add_to(scope, container)

    # Identity (double) or Cast (float) names the float64 results.
    outputs_to_add = [(decision, outputs[1].full_name, "dec")]
    if options["score_samples"]:
        outputs_to_add.append((score_samples, outputs[2].full_name, "score"))
    for result, name, prefix in outputs_to_add:
        if proto_dtype == onnx_proto.TensorProto.DOUBLE:
            final = OnnxIdentity(result, op_version=opv, output_names=name)
        else:
            final = OnnxCast(result, to=proto_dtype, op_version=opv, output_names=name)
        final.set_onnx_name_prefix(prefix)
        final.add_to(scope, container)


register_converter(
    "SklearnIsolationForest",
    convert_sklearn_isolation_forest,
    options={"score_samples": [True, False]},
)
