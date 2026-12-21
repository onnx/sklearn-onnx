# SPDX-License-Identifier: Apache-2.0

import numbers
import numpy as np
from scipy.sparse import isspmatrix
from sklearn.svm import SVC, NuSVC, SVR, NuSVR, OneClassSVM
from ..common._apply_operation import apply_add, apply_cast, apply_less
from ..common.data_types import BooleanTensorType, Int64TensorType, guess_proto_type
from ..common._registration import register_converter
from ..proto import onnx_proto
from ..common._topology import Scope, Operator
from ..common._container import ModelComponentContainer


def convert_sklearn_svm_regressor(
    scope: Scope,
    operator: Operator,
    container: ModelComponentContainer,
    op_type="SVMRegressor",
    op_domain="ai.onnx.ml",
    op_version=1,
):
    """
    Converter for model
    `SVR <https://scikit-learn.org/stable/modules/
    generated/sklearn.svm.SVR.html>`_,
    `NuSVR <https://scikit-learn.org/stable/modules/
    generated/sklearn.svm.NuSVR.html>`_,
    `OneClassSVM <https://scikit-learn.org/stable/
    modules/generated/sklearn.svm.OneClassSVM.html>`_.
    For OneClassSVM, the ``score_samples=True`` converter option adds
    the unshifted sample scores after the labels and decision function.

    The converted model in ONNX produces the same results as the
    original model except when probability=False:
    *onnxruntime* and *scikit-learn* do not return the same raw
    scores. *scikit-learn* returns aggregated scores
    as a *matrix[N, C]* coming from `_ovr_decision_function
    <https://github.com/scikit-learn/scikit-learn/blob/main/
    sklearn/utils/multiclass.py#L402>`_. *onnxruntime* returns
    the raw score from *svm* algorithm as a *matrix[N, (C(C-1)/2]*.
    """
    svm_attrs = {"name": scope.get_unique_operator_name("SVM")}
    op = operator.raw_operator
    if isinstance(op.dual_coef_, np.ndarray):
        coef = op.dual_coef_.ravel()
    else:
        coef = op.dual_coef_
    intercept = op.intercept_
    if isinstance(op.support_vectors_, np.ndarray):
        support_vectors = op.support_vectors_.ravel()
    else:
        support_vectors = op.support_vectors_

    svm_attrs["kernel_type"] = op.kernel.upper()
    svm_attrs["kernel_params"] = [
        np.float32(_) for _ in [op._gamma, op.coef0, op.degree]
    ]
    if isspmatrix(support_vectors):
        svm_attrs["support_vectors"] = support_vectors.toarray().ravel()
    else:
        svm_attrs["support_vectors"] = support_vectors
    if isspmatrix(coef):
        svm_attrs["coefficients"] = coef.toarray().ravel()
    else:
        svm_attrs["coefficients"] = coef
    svm_attrs["rho"] = intercept.astype(np.float32)
    svm_attrs["coefficients"] = svm_attrs["coefficients"].astype(np.float32)
    svm_attrs["support_vectors"] = svm_attrs["support_vectors"].astype(np.float32)

    proto_dtype = guess_proto_type(operator.inputs[0].type)
    if proto_dtype != onnx_proto.TensorProto.DOUBLE:
        proto_dtype = onnx_proto.TensorProto.FLOAT

    if operator.type in ["SklearnSVR", "SklearnNuSVR"] or isinstance(op, (SVR, NuSVR)):
        svm_attrs["post_transform"] = "NONE"
        svm_attrs["n_supports"] = len(op.support_)

        input_name = operator.input_full_names
        if type(operator.inputs[0].type) in (BooleanTensorType, Int64TensorType):
            cast_input_name = scope.get_unique_variable_name("cast_input")
            apply_cast(
                scope,
                operator.input_full_names,
                cast_input_name,
                container,
                to=proto_dtype,
            )
            input_name = cast_input_name

        svm_out = scope.get_unique_variable_name("SVM03")
        container.add_node(
            op_type,
            input_name,
            svm_out,
            op_domain=op_domain,
            op_version=op_version,
            **svm_attrs,
        )
        apply_cast(
            scope, svm_out, operator.output_full_names, container, to=proto_dtype
        )
    elif operator.type in ["SklearnOneClassSVM"] or isinstance(op, OneClassSVM):
        svm_attrs["post_transform"] = "NONE"
        svm_attrs["n_supports"] = len(op.support_)

        input_name = operator.input_full_names
        if type(operator.inputs[0].type) in (BooleanTensorType, Int64TensorType):
            cast_input_name = scope.get_unique_variable_name("cast_input")
            apply_cast(
                scope,
                operator.input_full_names,
                cast_input_name,
                container,
                to=proto_dtype,
            )
            input_name = cast_input_name

        svm_out0 = scope.get_unique_variable_name("SVMO1")
        container.add_node(
            op_type,
            input_name,
            svm_out0,
            op_domain=op_domain,
            op_version=op_version,
            **svm_attrs,
        )

        svm_out = operator.output_full_names[1]
        apply_cast(scope, svm_out0, svm_out, container, to=proto_dtype)

        if len(operator.outputs) == 3:
            offset = scope.get_unique_variable_name("offset")
            container.add_initializer(offset, proto_dtype, [1], op.offset_)
            apply_add(
                scope, [svm_out, offset], operator.output_full_names[2], container
            )

        # libsvm treats a decision score of exactly zero as an outlier.
        zero = scope.get_unique_variable_name("zero_score")
        inlier = scope.get_unique_variable_name("inlier")
        outlier = scope.get_unique_variable_name("outlier")
        positive = scope.get_unique_variable_name("positive")
        container.add_initializer(zero, proto_dtype, [], [0.0])
        container.add_initializer(inlier, onnx_proto.TensorProto.INT64, [], [1])
        container.add_initializer(outlier, onnx_proto.TensorProto.INT64, [], [-1])
        container.add_node("Greater", [svm_out, zero], positive)
        container.add_node(
            "Where", [positive, inlier, outlier], operator.output_full_names[0]
        )
    else:
        raise ValueError(
            "Unknown support vector machine model type found '{0}'.".format(
                operator.type
            )
        )


def convert_sklearn_svm_classifier(
    scope: Scope,
    operator: Operator,
    container: ModelComponentContainer,
    op_type="SVMClassifier",
    op_domain="ai.onnx.ml",
    op_version=1,
):
    """
    Converter for model
    `SVC <https://scikit-learn.org/stable/modules/
    generated/sklearn.svm.SVC.html>`_,
    `NuSVC <https://scikit-learn.org/stable/modules/
    generated/sklearn.svm.NuSVC.html>`_.
    The converted model in ONNX produces the same results as the
    original model except when probability=False:
    *onnxruntime* and *scikit-learn* do not return the same raw
    scores. *scikit-learn* returns aggregated scores
    as a *matrix[N, C]* coming from `_ovr_decision_function
    <https://github.com/scikit-learn/scikit-learn/blob/main/
    sklearn/utils/multiclass.py#L402>`_. *onnxruntime* returns
    the raw score from *svm* algorithm as a *matrix[N, (C(C-1)/2]*.
    """
    proto_dtype = guess_proto_type(operator.inputs[0].type)
    if proto_dtype != onnx_proto.TensorProto.DOUBLE:
        proto_dtype = onnx_proto.TensorProto.FLOAT

    svm_attrs = {"name": scope.get_unique_operator_name("SVMc")}
    op = operator.raw_operator
    if isinstance(op.dual_coef_, np.ndarray):
        coef = op.dual_coef_.ravel()
    else:
        coef = op.dual_coef_
    intercept = op.intercept_
    if isinstance(op.support_vectors_, np.ndarray):
        support_vectors = op.support_vectors_.ravel()
    elif isspmatrix(op.support_vectors_):
        support_vectors = op.support_vectors_.toarray().ravel()
    else:
        support_vectors = op.support_vectors_

    svm_attrs["kernel_type"] = op.kernel.upper()
    svm_attrs["kernel_params"] = [float(_) for _ in [op._gamma, op.coef0, op.degree]]
    svm_attrs["support_vectors"] = support_vectors

    if (
        operator.type in ["SklearnSVC", "SklearnNuSVC"] or isinstance(op, (SVC, NuSVC))
    ) and len(op.classes_) == 2:
        if isspmatrix(coef):
            coef_dense = coef.toarray().ravel()
            svm_attrs["coefficients"] = -coef_dense
        else:
            svm_attrs["coefficients"] = -coef
        svm_attrs["rho"] = -intercept
    else:
        if isspmatrix(coef):
            svm_attrs["coefficients"] = coef.todense()
        else:
            svm_attrs["coefficients"] = coef
        svm_attrs["rho"] = intercept

    handles_ovr = False
    svm_attrs["coefficients"] = svm_attrs["coefficients"].astype(np.float32)
    svm_attrs["support_vectors"] = svm_attrs["support_vectors"].astype(np.float32)
    svm_attrs["rho"] = svm_attrs["rho"].astype(np.float32)

    options = container.get_options(op, dict(raw_scores=False))
    use_raw_scores = options["raw_scores"]
    break_ties = (
        getattr(op, "break_ties", False)
        and getattr(op, "decision_function_shape", None) == "ovr"
        and len(op.classes_) > 2
    )

    if operator.type in ["SklearnSVC", "SklearnNuSVC"] or isinstance(op, (SVC, NuSVC)):
        if not use_raw_scores and len(op.probA_) > 0:
            svm_attrs["prob_a"] = op.probA_.astype(np.float32)
        else:
            handles_ovr = True
        if not use_raw_scores and len(op.probB_) > 0:
            svm_attrs["prob_b"] = op.probB_.astype(np.float32)

        if (
            hasattr(op, "decision_function_shape")
            and op.decision_function_shape == "ovr"
            and handles_ovr
            and len(op.classes_) > 2
        ):
            output_name = scope.get_unique_variable_name("before_ovr")
        elif len(op.classes_) == 2 and use_raw_scores:
            output_name = scope.get_unique_variable_name("raw_scores")
        else:
            output_name = operator.outputs[1].full_name

        svm_attrs["post_transform"] = "NONE"
        svm_attrs["vectors_per_class"] = op.n_support_.tolist()

        label_name = (
            scope.get_unique_variable_name("svm_vote_label")
            if break_ties
            else operator.outputs[0].full_name
        )
        probability_tensor_name = output_name

        if all(isinstance(i, (numbers.Real, bool, np.bool_)) for i in op.classes_):
            labels = [int(i) for i in op.classes_]
            svm_attrs["classlabels_ints"] = labels
        elif all(isinstance(i, str) for i in op.classes_):
            labels = [str(i) for i in op.classes_]
            svm_attrs["classlabels_strings"] = labels
        else:
            raise RuntimeError("Invalid class label type '%s'." % op.classes_)

        svm_out = scope.get_unique_variable_name("SVM02")
        container.add_node(
            op_type,
            operator.inputs[0].full_name,
            [label_name, svm_out],
            op_domain=op_domain,
            op_version=op_version,
            **svm_attrs,
        )
        apply_cast(scope, svm_out, probability_tensor_name, container, to=proto_dtype)
        if break_ties and not handles_ovr:
            # Calibrated probabilities and confidence-based labels need different
            # SVM scores. Obtain the pairwise margins from an uncalibrated node.
            margin_attrs = {
                key: value
                for key, value in svm_attrs.items()
                if key not in ("prob_a", "prob_b", "name")
            }
            margin_attrs["name"] = scope.get_unique_operator_name("SVMMargins")
            margin_label = scope.get_unique_variable_name("svm_margin_label")
            margins = scope.get_unique_variable_name("svm_margins")
            container.add_node(
                op_type,
                operator.inputs[0].full_name,
                [margin_label, margins],
                op_domain=op_domain,
                op_version=op_version,
                **margin_attrs,
            )
            output_name = scope.get_unique_variable_name("before_ovr")
            apply_cast(scope, margins, output_name, container, to=proto_dtype)
        if len(op.classes_) == 2 and use_raw_scores:
            minus_one = scope.get_unique_variable_name("minus_one")
            container.add_initializer(minus_one, proto_dtype, [], [-1])
            container.add_node(
                "Mul",
                [output_name, minus_one],
                operator.outputs[1].full_name,
                name=scope.get_unique_operator_name("MulRawScores"),
            )
    else:
        raise ValueError(
            "Unknown support vector machine model type found '{0}'.".format(
                operator.type
            )
        )

    if (
        hasattr(op, "decision_function_shape")
        and op.decision_function_shape == "ovr"
        and (handles_ovr or break_ties)
        and len(op.classes_) > 2
    ):
        # Applies _ovr_decision_function.
        # See https://github.com/scikit-learn/scikit-learn/blob/
        # main/sklearn/utils/multiclass.py#L407:
        # ::
        #     _ovr_decision_function(dec < 0, -dec, len(self.classes_))
        cst0 = scope.get_unique_variable_name("cst0")
        negative = scope.get_unique_variable_name("negative")
        container.add_initializer(cst0, proto_dtype, [], [0])
        apply_less(scope, [output_name, cst0], negative, container)
        inegative = scope.get_unique_variable_name("inegative")
        apply_cast(scope, negative, inegative, container, to=proto_dtype)

        score_name = scope.get_unique_variable_name("neg")
        container.add_node("Neg", [output_name], score_name)

        #
        #     ...
        #     def _ovr_decision_function(predictions, confidences, n_classes):
        #
        #     n_samples = predictions.shape[0]
        #     votes = np.zeros((n_samples, n_classes))
        #     sum_of_confidences = np.zeros((n_samples, n_classes))
        #     k = 0
        #     for i in range(n_classes):
        #         for j in range(i + 1, n_classes):
        #             sum_of_confidences[:, i] -= confidences[:, k]
        #             sum_of_confidences[:, j] += confidences[:, k]
        #             votes[predictions[:, k] == 0, i] += 1
        #             votes[predictions[:, k] == 1, j] += 1
        #             k += 1
        #     transformed_confidences = (
        #         sum_of_confidences / (3 * (np.abs(sum_of_confidences) + 1)))
        #     return votes + transformed_confidences

        this_operator = scope.declare_local_operator("SklearnOVRDecisionFunction", op)

        cl_type = operator.inputs[0].type.__class__
        prob_sign = scope.declare_local_variable("prob_sign", cl_type())
        container.add_node("Identity", [inegative], [prob_sign.onnx_name])
        prob_score = scope.declare_local_variable("prob_sign", cl_type())
        container.add_node("Identity", [score_name], [prob_score.onnx_name])

        this_operator.inputs.append(prob_sign)
        this_operator.inputs.append(prob_score)

        ovr_name = scope.declare_local_variable("ovr_output", cl_type())
        this_operator.outputs.append(ovr_name)

        if handles_ovr:
            container.add_node(
                "Identity", [ovr_name.onnx_name], [operator.outputs[1].full_name]
            )

        if break_ties:
            classes = scope.get_unique_variable_name("svm_classes")
            if "classlabels_ints" in svm_attrs:
                class_type = onnx_proto.TensorProto.INT64
                values = svm_attrs["classlabels_ints"]
            else:
                class_type = onnx_proto.TensorProto.STRING
                values = [
                    label.encode("utf-8") for label in svm_attrs["classlabels_strings"]
                ]
            container.add_initializer(classes, class_type, [len(values)], values)
            winner = scope.get_unique_variable_name("svm_ovr_winner")
            container.add_node("ArgMax", ovr_name.onnx_name, winner, axis=1, keepdims=0)
            container.add_node(
                "Gather", [classes, winner], operator.outputs[0].full_name, axis=0
            )


register_converter(
    "SklearnOneClassSVM",
    convert_sklearn_svm_regressor,
    options={"score_samples": [True, False]},
)
register_converter(
    "SklearnSVC",
    convert_sklearn_svm_classifier,
    options={
        "zipmap": [True, False, "columns"],
        "nocl": [True, False],
        "output_class_labels": [False, True],
        "raw_scores": [True, False],
    },
)
register_converter("SklearnSVR", convert_sklearn_svm_regressor)
