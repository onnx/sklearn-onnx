# SPDX-License-Identifier: Apache-2.0

import numpy as np

from ..common._registration import register_converter
from ..common.data_types import FloatTensorType, guess_numpy_type
from ..common.tree_ensemble import (
    add_tree_to_attribute_pairs,
    get_default_tree_regressor_attribute_pairs,
)
from ..proto import onnx_proto
from onnx import numpy_helper
from ..algebra.onnx_ops import (
    OnnxTreeEnsembleRegressor_1,
    OnnxAdd,
    OnnxCast,
    OnnxCumSum,
    OnnxDiv,
    OnnxIdentity,
    OnnxLess,
    OnnxMul,
    OnnxNeg,
    OnnxPow,
    OnnxReduceSumApi11,
    OnnxSlice,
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


def _sums_are_exact(values, n_trees):
    """
    Tells whether every sum of at most *n_trees* of the non-negative
    float64 *values* is exact in float64, whatever the order of the
    additions.

    Every value is a multiple of ``2**low``, the largest power of two
    dividing all of them, and below ``2**exp``. A sum of at most *n_trees*
    values is then a multiple of ``2**low`` below ``2**high`` with
    ``high = exp + ceil(log2(n_trees))``, which float64 represents exactly
    when ``high - low <= 53``. The float32 parts built by
    :func:`_split_leaf_values` are multiples of ``2**low`` as well, so the
    converted model and scikit-learn then compute the same depth sum.
    """
    values = np.asarray(values, dtype=np.float64)
    nonzero = values[values != 0]
    if nonzero.size == 0:
        return True
    mantissas, exponents = np.frexp(nonzero)
    # value == integer * 2 ** (exponent - 53) with integer < 2 ** 53.
    integers = np.ldexp(mantissas, 53).astype(np.int64)
    low = min(
        int(exponent) - 53 + ((int(integer) & -int(integer)).bit_length() - 1)
        for integer, exponent in zip(integers, exponents)
    )
    bits = int(np.ceil(np.log2(n_trees))) if n_trees > 1 else 0
    high = int(exponents.max()) + bits
    return high - low <= 53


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


def _min_inlier_depth(denominator, offset):
    """
    Smallest float64 depth sum that scikit-learn labels as an inlier.

    scikit-learn computes ``decision = -2 ** (-depths / denominator) -
    offset`` and labels a sample an outlier when the decision is strictly
    negative. The decision grows with the depth sum, so the label only
    depends on whether the depth sum reaches a threshold. It is found here
    by bisection over float64 values, evaluating the decision with the same
    float64 operations as scikit-learn, so the label does not depend on how
    the runtime rounds Pow or Sub.
    """
    denominator = np.float64(denominator)
    offset = np.float64(offset)

    def is_inlier(bits):
        depths = np.array([bits], dtype=np.int64).view(np.float64)
        score = -(2 ** (-np.divide(depths, denominator)))
        return bool((score - offset)[0] >= 0)

    # Non-negative float64 values are ordered as their int64 bit patterns.
    low = int(np.array([0.0]).view(np.int64)[0])
    high = int(np.array([np.inf]).view(np.int64)[0])
    if is_inlier(low):
        return 0.0
    if not is_inlier(high):
        return np.inf
    # Invariant: low is an outlier, high an inlier.
    while high - low > 1:
        middle = (low + high) // 2
        if is_inlier(middle):
            high = middle
        else:
            low = middle
    return float(np.array([high], dtype=np.int64).view(np.float64)[0])


def _split_depth_sum(op, input_name, opv):
    """
    Depth sum of every sample with *TreeEnsembleRegressor* (``ai.onnx.ml``
    opset 1). Returns the depth sum, the leaf values and the number of
    float32 parts every leaf value is split into.
    """
    n_estimators = len(op.estimators_)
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
        values = _node_depths(tree) + _average_path_length(tree.n_node_samples) - 1.0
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
            # Every leaf keeps a weight for the first target, even a null
            # one: a leaf without any weight is not a valid leaf for every
            # runtime (onnx.reference raises a KeyError).
            if weight != 0 or target_id == 0:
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
    return depths, leaf_values, parts.shape[0]


def _uses_exact_depth_sum(container):
    """
    The exact path needs *TreeEnsemble* (``ai.onnx.ml`` opset 5, onnxruntime
    1.21 or later) and *CumSum* (opset 11). It is only used when the caller
    explicitly asks for ``ai.onnx.ml`` opset 5 or later, the default stays
    on ``ai.onnx.ml`` opset 1.
    """
    target = container.target_opset_all
    if not isinstance(target, dict):
        return False
    ml = target.get("ai.onnx.ml", None)
    return ml is not None and ml >= 5 and container.target_opset >= 11


def _exact_depth_sum(op, input_name, opv):
    """
    Depth sum of every sample computed exactly as scikit-learn does.

    *TreeEnsemble* (``ai.onnx.ml`` opset 5) works in float64 when its input
    is float64: the thresholds and the leaf values keep their float64 value.
    The ensemble returns one output per tree, the float64 value of the leaf
    the sample falls into, and *CumSum* adds the trees in scikit-learn's
    order, with the same float64 rounding at every step. The comparison
    ``x <= threshold`` is done on the float32 features converted to float64,
    as scikit-learn compares its float32 copy of the features with float64
    thresholds.
    """
    # Imported here: onnx < 1.16 has no ai.onnx.ml opset 5 and no
    # TreeEnsemble class, which must not prevent importing this module.
    from ..algebra.onnx_ops import OnnxTreeEnsemble_5

    n_estimators = len(op.estimators_)
    featureids, splits, missing, roots = [], [], [], []
    true_ids, true_leafs, false_ids, false_leafs = [], [], [], []
    leaf_targets, leaf_weights = [], []
    for tree_id, (estimator, features) in enumerate(
        zip(op.estimators_, op.estimators_features_)
    ):
        tree = estimator.tree_
        features = np.asarray(features, dtype=np.int64)
        values = _node_depths(tree) + _average_path_length(tree.n_node_samples) - 1.0
        go_left = getattr(tree, "missing_go_to_left", None)
        is_leaf = tree.children_left == -1
        internal = np.flatnonzero(~is_leaf)
        leaves = np.flatnonzero(is_leaf)
        node_index = {int(n): len(featureids) + k for k, n in enumerate(internal)}
        leaf_index = {int(n): len(leaf_weights) + k for k, n in enumerate(leaves)}
        if internal.size == 0:
            # A tree made of a single leaf is one node whose two branches
            # reach that leaf.
            roots.append(len(featureids))
            featureids.append(0)
            splits.append(0.0)
            missing.append(0)
            true_ids.append(leaf_index[0])
            true_leafs.append(1)
            false_ids.append(leaf_index[0])
            false_leafs.append(1)
        else:
            roots.append(node_index[0])
            for node in internal:
                # Each tree is trained on a subset of the features: map its
                # feature indices back to the columns of the input.
                featureids.append(int(features[tree.feature[node]]))
                splits.append(float(tree.threshold[node]))
                missing.append(int(go_left[node]) if go_left is not None else 0)
                for child, ids, flags in (
                    (tree.children_left[node], true_ids, true_leafs),
                    (tree.children_right[node], false_ids, false_leafs),
                ):
                    if is_leaf[child]:
                        ids.append(leaf_index[int(child)])
                        flags.append(1)
                    else:
                        ids.append(node_index[int(child)])
                        flags.append(0)
        for node in leaves:
            leaf_targets.append(tree_id)
            leaf_weights.append(values[node])

    per_tree = OnnxTreeEnsemble_5(
        OnnxCast(input_name, to=onnx_proto.TensorProto.DOUBLE, op_version=opv),
        aggregate_function=1,  # SUM, every output receives a single leaf
        post_transform=0,  # NONE
        n_targets=n_estimators,
        tree_roots=roots,
        nodes_featureids=featureids,
        nodes_splits=numpy_helper.from_array(np.array(splits, dtype=np.float64)),
        # BRANCH_LEQ: the true branch is scikit-learn's left child.
        nodes_modes=numpy_helper.from_array(np.zeros(len(splits), dtype=np.uint8)),
        nodes_truenodeids=true_ids,
        nodes_trueleafs=true_leafs,
        nodes_falsenodeids=false_ids,
        nodes_falseleafs=false_leafs,
        nodes_missing_value_tracks_true=missing,
        leaf_targetids=leaf_targets,
        leaf_weights=numpy_helper.from_array(np.array(leaf_weights, dtype=np.float64)),
        op_version=5,
    )
    cumulated = OnnxCumSum(per_tree, np.array(1, dtype=np.int64), op_version=opv)
    return OnnxSlice(
        cumulated,
        np.array([n_estimators - 1], dtype=np.int64),
        np.array([n_estimators], dtype=np.int64),
        np.array([1], dtype=np.int64),
        op_version=opv,
    )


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
    leaf, so it is computed here once per leaf in float64 and stored in a
    single tree ensemble: the graph node count does not grow with the number
    of trees.

    By default, a *TreeEnsembleRegressor* (``ai.onnx.ml`` opset 1) sums the
    leaf values split into float32 parts (see :func:`_split_depth_sum`).
    Labels may then differ from scikit-learn for a decision within a few
    ulps of 0. With ``target_opset={"ai.onnx.ml": 5}`` (onnxruntime 1.21 or
    later), a *TreeEnsemble* computes the depth sum exactly as scikit-learn
    does (see :func:`_exact_depth_sum`) and the labels are equal.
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
        # The decision is computed exactly as in scikit-learn.
        outlier = OnnxLess(decision, np.array([0], dtype=np.float64), op_version=opv)
    else:
        exact = _uses_exact_depth_sum(container)
        if exact:
            depths = _exact_depth_sum(op, input_name, opv)
        else:
            depths, leaf_values, n_parts = _split_depth_sum(op, input_name, opv)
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
        # The label compares the depth sum with the smallest depth sum
        # scikit-learn labels as an inlier, so it does not depend on the
        # rounding of Pow. The exact path computes the depth sum as
        # scikit-learn does, so the labels are equal. On the default path,
        # when every partial sum of leaf values is exact in float64 (always
        # the case with one tree), the depth sum is exactly
        # the one scikit-learn computes, and the labels are equal. Otherwise
        # scikit-learn adds the leaf values tree after tree in float64 while
        # the split parts give the depth sum up to one rounding per part:
        # both are within a relative (n_estimators + n_parts) * eps / 2 of the
        # exact sum (all values are positive). A depth sum below the threshold
        # by less than that error may be an inlier for scikit-learn (a
        # decision of exactly 0 for a training sample at the contamination
        # percentile), so the threshold is lowered by twice that bound. The
        # score and decision outputs are not modified.
        min_depth = _min_inlier_depth(n_estimators * norm, op.offset_)
        if (
            not exact
            and n_estimators > 1
            and np.isfinite(min_depth)
            and not _sums_are_exact(leaf_values, n_estimators)
        ):
            min_depth -= np.finfo(np.float64).eps * (n_estimators + n_parts) * min_depth
        outlier = OnnxLess(
            depths, np.array([min_depth], dtype=np.float64), op_version=opv
        )

    # predict = -1 for outliers, 1 otherwise.
    predict = OnnxAdd(
        OnnxMul(
            OnnxCast(outlier, op_version=opv, to=onnx_proto.TensorProto.INT64),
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
