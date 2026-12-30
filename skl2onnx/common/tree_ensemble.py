# SPDX-License-Identifier: Apache-2.0

"""
Common functions to convert any learner based on trees.
"""

import numpy as np

# values of `tree_.split_kind` in scikit-learn >= 1.10 (-1 is a leaf)
_SPLIT_NUMERIC = 0
_SPLIT_CATEGORICAL_BITSET = 1


def get_default_tree_classifier_attribute_pairs():
    attrs = {}
    attrs["post_transform"] = "NONE"
    attrs["nodes_treeids"] = []
    attrs["nodes_nodeids"] = []
    attrs["nodes_featureids"] = []
    attrs["nodes_modes"] = []
    attrs["nodes_values"] = []
    attrs["nodes_truenodeids"] = []
    attrs["nodes_falsenodeids"] = []
    attrs["nodes_missing_value_tracks_true"] = []
    attrs["nodes_hitrates"] = []
    attrs["class_treeids"] = []
    attrs["class_nodeids"] = []
    attrs["class_ids"] = []
    attrs["class_weights"] = []
    return attrs


def get_default_tree_regressor_attribute_pairs():
    attrs = {}
    attrs["post_transform"] = "NONE"
    attrs["n_targets"] = 0
    attrs["nodes_treeids"] = []
    attrs["nodes_nodeids"] = []
    attrs["nodes_featureids"] = []
    attrs["nodes_modes"] = []
    attrs["nodes_values"] = []
    attrs["nodes_truenodeids"] = []
    attrs["nodes_falsenodeids"] = []
    attrs["nodes_missing_value_tracks_true"] = []
    attrs["nodes_hitrates"] = []
    attrs["target_treeids"] = []
    attrs["target_nodeids"] = []
    attrs["target_ids"] = []
    attrs["target_weights"] = []
    return attrs


def find_switch_point(fy, nfy):
    """
    Finds the double so that
    ``(float)x != (float)(x + espilon)``.
    """
    a = np.float64(fy)
    b = np.float64(nfy)
    fa = np.float32(a)
    a0, b0 = a, a
    while a != a0 or b != b0:
        a0, b0 = a, b
        m = (a + b) / 2
        fm = np.float32(m)
        if fm == fa:
            a = m
            fa = fm
        else:
            b = m
    return a


def sklearn_threshold(dy, dtype, mode):
    """
    *scikit-learn* does not compare x to a threshold
    but (float)x to a double threshold. As we need a float
    threshold, we need a different value than the threshold
    rounded to float. For floats, it finds float *w* which
    verifies::

        (float)x <= y <=> (float)x <= w

    For doubles, it finds double *w* which verifies::

        (float)x <= y <=> x <= w
    """
    if mode == "BRANCH_LEQ":
        if dtype == np.float32:
            fy = np.float32(dy)
            if fy == dy:
                return np.float64(fy)
            if fy < dy:
                return np.float64(fy)
            eps = max(abs(fy), np.finfo(np.float32).eps) * 10
            nfy = np.nextafter([fy], [fy - eps], dtype=np.float32)[0]
            return np.float64(nfy)
        elif dtype == np.float64:
            fy = np.float32(dy)
            eps = max(abs(fy), np.finfo(np.float32).eps) * 10
            afy = np.nextafter([fy], [fy - eps], dtype=np.float32)[0]
            afy2 = find_switch_point(afy, fy)
            if fy > dy > afy2:
                return afy2
            bfy = np.nextafter([fy], [fy + eps], dtype=np.float32)[0]
            bfy2 = find_switch_point(fy, bfy)
            if fy <= dy <= bfy2:
                return bfy2
            return np.float64(fy)
        raise TypeError("Unexpected dtype {}.".format(dtype))
    raise RuntimeError(
        "Threshold is not changed for other mode and "
        "'BRANCH_LEQ' (actually '{}').".format(mode)
    )


def add_node(
    attr_pairs,
    is_classifier,
    tree_id,
    tree_weight,
    node_id,
    feature_id,
    mode,
    value,
    true_child_id,
    false_child_id,
    weights,
    weight_id_bias,
    leaf_weights_are_counts,
    adjust_threshold_for_sklearn,
    dtype,
    nodes_missing_value_tracks_true=0,  # cannot use boolean in onnx
):
    attr_pairs["nodes_treeids"].append(tree_id)
    attr_pairs["nodes_nodeids"].append(node_id)
    attr_pairs["nodes_featureids"].append(feature_id)
    attr_pairs["nodes_modes"].append(mode)
    if adjust_threshold_for_sklearn and mode != "LEAF":
        attr_pairs["nodes_values"].append(sklearn_threshold(value, dtype, mode))
    else:
        attr_pairs["nodes_values"].append(value)
    attr_pairs["nodes_truenodeids"].append(true_child_id)
    attr_pairs["nodes_falsenodeids"].append(false_child_id)
    attr_pairs["nodes_missing_value_tracks_true"].append(
        int(nodes_missing_value_tracks_true)  # cannot use boolean in onnx
    )
    attr_pairs["nodes_hitrates"].append(1.0)

    # Add leaf information for making prediction
    if mode == "LEAF":
        flattened_weights = weights.flatten()
        factor = tree_weight
        # If the values stored at leaves are counts of possible classes, we
        # need convert them to probabilities by doing a normalization.
        if leaf_weights_are_counts:
            s = sum(flattened_weights)
            factor /= float(s) if s != 0.0 else 1.0
        flattened_weights = [w * factor for w in flattened_weights]
        if len(flattened_weights) == 2 and is_classifier:
            flattened_weights = [flattened_weights[1]]

        # Note that attribute names for making prediction are different for
        # classifiers and regressors
        if is_classifier:
            for i, w in enumerate(flattened_weights):
                attr_pairs["class_treeids"].append(tree_id)
                attr_pairs["class_nodeids"].append(node_id)
                attr_pairs["class_ids"].append(i + weight_id_bias)
                attr_pairs["class_weights"].append(w)
        else:
            for i, w in enumerate(flattened_weights):
                attr_pairs["target_treeids"].append(tree_id)
                attr_pairs["target_nodeids"].append(node_id)
                attr_pairs["target_ids"].append(i + weight_id_bias)
                attr_pairs["target_weights"].append(w)


def has_categorical_split(tree):
    """
    Tells if a tree has categorical splits (*scikit-learn* >= 1.10).
    Their threshold is -inf, the categories are stored somewhere else.
    """
    return bool(np.any(getattr(tree, "split_kind", _SPLIT_NUMERIC) > _SPLIT_NUMERIC))


def get_tree_categories(op, dtype):
    """
    Returns the categories of every categorical feature of a tree or a forest
    as a dictionary `{feature index: categories}`. The position of a category
    is the code the trees use.
    """
    if getattr(op, "is_categorical_", None) is None:
        return {}
    res = {}
    features = np.flatnonzero(op.is_categorical_)
    for feature, categories in zip(features, op._categorical_encoder.categories_):
        if categories.dtype.kind not in "biuf":
            raise NotImplementedError(
                f"Feature {feature} of {type(op).__name__} is categorical and its "
                f"categories have type {categories.dtype}. Only numerical categories "
                f"can be converted, encode them with OrdinalEncoder first."
            )
        # Missing values are not a category for the trees.
        categories = categories[~np.isnan(categories)]
        # The operators store them as float32, even if the input is double.
        converted = categories.astype(np.float32)
        if len(np.unique(converted)) != len(categories) or (
            dtype == np.float64
            and np.any(converted.astype(categories.dtype) != categories)
        ):
            raise NotImplementedError(
                f"Feature {feature} of {type(op).__name__} has categories which "
                f"cannot be stored as float32, encode them with OrdinalEncoder first."
            )
        res[feature] = converted
    return res


def _goes_left(tree, node_id, n_categories):
    """
    Tells which categories a categorical split sends to the left child.
    *scikit-learn* stores a bitset (`splitter="best"`) or the seed of a hash
    (`splitter="random"`), see `goes_left` in `sklearn/tree/_utils.pxd`.
    """
    codes = np.arange(n_categories, dtype=np.uint32)
    bitset = tree._left_cat_bitset[node_id]
    if tree.split_kind[node_id] == _SPLIT_CATEGORICAL_BITSET:
        return (bitset[codes // 32] >> (codes % 32)) & 1 == 1
    codes ^= bitset[0]
    codes ^= codes >> 16
    codes *= np.uint32(0x7FEB352D)
    codes ^= codes >> 15
    codes *= np.uint32(0x846CA68B)
    codes ^= codes >> 16
    return codes & 1 == 1


def _categorical_tests(values, child_id, default_id):
    """
    Returns the tests `(mode, value, true child)` which send the sorted
    categories *values* to *child_id*. Any other value, NaN included, goes to
    *default_id*. A test which fails goes to the next one, *child_id* is the
    false child of the last one.
    """
    # onnxruntime merges a BRANCH_EQ and its false child if it is a BRANCH_EQ on
    # the same feature and both values are integers in [1, 64].
    # The other two modes prevent it:
    # - BRANCH_LT inside a split. Up to 1.28, onnxruntime compares the subtrees
    #   below the nodes recursively, which never ends on a deep tree.
    # - BRANCH_NEQ at the end. Otherwise the next split may be merged into this
    #   one and the model does not load.
    tests = []
    for k, value in enumerate(values[:-1]):
        if k > 0 and values[k - 1] >= 1 and value <= 64:
            tests.append(("BRANCH_LT", value, default_id))
        tests.append(("BRANCH_EQ", value, child_id))
    tests.append(("BRANCH_NEQ", values[-1], default_id))
    return tests


def add_tree_to_attribute_pairs(
    attr_pairs,
    is_classifier,
    tree,
    tree_id,
    tree_weight,
    weight_id_bias,
    leaf_weights_are_counts,
    adjust_threshold_for_sklearn=False,
    dtype=None,
    categories=None,
):
    """
    Adds a tree to the attributes of a TreeEnsemble* operator.
    *categories* comes from :func:`get_tree_categories`, it is needed when the
    tree has categorical splits.
    """
    has_categories = has_categorical_split(tree)
    if has_categories and not categories:
        raise NotImplementedError(
            "This converter does not support trees with categorical splits."
        )
    next_node_id = tree.node_count
    # scikit-learn >= 1.3/1.4 trees route NaN per-node via missing_go_to_left,
    # learned at fit time; trees fitted by older sklearn lack the attribute.
    missing_go_to_left = getattr(tree, "missing_go_to_left", None)
    for i in range(tree.node_count):
        node_id = i
        weight = tree.value[i]

        if tree.children_left[i] > i or tree.children_right[i] > i:
            mode = "BRANCH_LEQ"
            feat_id = tree.feature[i]
            threshold = tree.threshold[i]
            left_child_id = int(tree.children_left[i])
            right_child_id = int(tree.children_right[i])
            missing = (
                int(missing_go_to_left[i]) if missing_go_to_left is not None else 0
            )
            if has_categories and tree.split_kind[i] > _SPLIT_NUMERIC:
                # Missing and unknown categories follow the same side, the nodes
                # only look for the categories going to the other side.
                values = categories[feat_id]
                go_left = _goes_left(tree, i, len(values))
                if missing:
                    values = values[~go_left]
                    child_id, default_id = right_child_id, left_child_id
                else:
                    values = values[go_left]
                    child_id, default_id = left_child_id, right_child_id
                tests = _categorical_tests(values, child_id, default_id)
                for k, (mode, value, true_child_id) in enumerate(tests):
                    is_last = k == len(tests) - 1
                    add_node(
                        attr_pairs,
                        is_classifier,
                        tree_id,
                        tree_weight,
                        node_id,
                        feat_id,
                        mode,
                        value,
                        true_child_id,
                        child_id if is_last else next_node_id,
                        weight,
                        weight_id_bias,
                        leaf_weights_are_counts,
                        adjust_threshold_for_sklearn=False,
                        dtype=dtype,
                        # NaN goes to the true child of BRANCH_NEQ.
                        nodes_missing_value_tracks_true=is_last,
                    )
                    if not is_last:
                        node_id = next_node_id
                        next_node_id += 1
                continue
        else:
            mode = "LEAF"
            feat_id = 0
            threshold = 0.0
            left_child_id = 0
            right_child_id = 0
            missing = 0

        add_node(
            attr_pairs,
            is_classifier,
            tree_id,
            tree_weight,
            node_id,
            feat_id,
            mode,
            threshold,
            left_child_id,
            right_child_id,
            weight,
            weight_id_bias,
            leaf_weights_are_counts,
            adjust_threshold_for_sklearn=adjust_threshold_for_sklearn,
            dtype=dtype,
            nodes_missing_value_tracks_true=missing,
        )


def add_tree_to_attribute_pairs_hist_gradient_boosting(
    attr_pairs,
    is_classifier,
    tree,
    tree_id,
    tree_weight,
    weight_id_bias,
    leaf_weights_are_counts,
    adjust_threshold_for_sklearn=False,
    dtype=None,
):
    for i, node in enumerate(tree.nodes):
        node_id = i
        weight = node["value"]

        if node["is_leaf"]:
            mode = "LEAF"
            feat_id = 0
            threshold = 0.0
            left_child_id = 0
            right_child_id = 0
            missing = False
        else:
            mode = "BRANCH_LEQ"
            feat_id = node["feature_idx"]
            try:
                threshold = node["threshold"]
            except ValueError:
                threshold = node["num_threshold"]
            left_child_id = node["left"]
            right_child_id = node["right"]
            missing = node["missing_go_to_left"]

        add_node(
            attr_pairs,
            is_classifier,
            tree_id,
            tree_weight,
            node_id,
            feat_id,
            mode,
            threshold,
            left_child_id,
            right_child_id,
            weight,
            weight_id_bias,
            leaf_weights_are_counts,
            adjust_threshold_for_sklearn=adjust_threshold_for_sklearn,
            dtype=dtype,
            nodes_missing_value_tracks_true=missing,
        )
