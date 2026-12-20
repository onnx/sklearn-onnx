# SPDX-License-Identifier: Apache-2.0

import numpy as np
from scipy.linalg import solve_triangular
from sklearn.gaussian_process.kernels import ConstantKernel as C, RBF

try:
    from sklearn.gaussian_process._gpc import LAMBDAS, COEFS
except ImportError:
    LAMBDAS, COEFS = None, None
from ..proto import onnx_proto
from ..common.data_types import guess_numpy_type
from ..common._registration import register_converter
from ..common._topology import Scope, Operator
from ..common._container import ModelComponentContainer
from ..algebra.onnx_ops import (
    OnnxAdd,
    OnnxSqrt,
    OnnxMatMul,
    OnnxSub,
    OnnxReduceSumApi11,
    OnnxMul,
    OnnxMax,
    OnnxReshapeApi13,
    OnnxDiv,
    OnnxNot,
    OnnxExp,
    OnnxErf,
    OnnxCast,
    OnnxLess,
    OnnxClip,
    OnnxUnsqueezeApi11,
    OnnxNeg,
    OnnxConcat,
    OnnxArrayFeatureExtractor,
    OnnxTranspose,
)

try:
    from ..algebra.onnx_ops import OnnxConstantOfShape
except ImportError:
    OnnxConstantOfShape = None
try:
    from ..algebra.onnx_ops import OnnxEinsum
except ImportError:
    OnnxEinsum = None
from ._gp_kernels import convert_kernel_diag, convert_kernel, _zero_vector_of_size


def _needs_float64_computation(op, input_dtype):
    if input_dtype == np.float64:
        return False
    alpha_is_float64 = (
        hasattr(op, "alpha_")
        and op.alpha_ is not None
        and op.alpha_.dtype == np.float64
    )
    l_matrix_is_float64 = (
        hasattr(op, "L_") and op.L_ is not None and op.L_.dtype == np.float64
    )
    return alpha_is_float64 or l_matrix_is_float64


def convert_gaussian_process_regressor(
    scope: Scope, operator: Operator, container: ModelComponentContainer
):
    """
    The method *predict* from class *GaussianProcessRegressor*
    may cache some results if it is called with parameter
    ``return_std=True`` or ``return_cov=True``. This converter
    needs to be called with theses options to enable
    the second results.
    See example :ref:`l-gpr-example` to see how to
    use this converter which does not behave exactly
    as the others.
    """
    X = operator.inputs[0]
    out = operator.outputs
    op = operator.raw_operator
    opv = container.target_opset
    if opv is None:
        raise RuntimeError("container.target_opset must not be None")
    input_dtype = guess_numpy_type(X.type)
    if input_dtype != np.float64:
        input_dtype = np.float32
    dtype = input_dtype
    if _needs_float64_computation(op, input_dtype):
        # Keep GPR computations in float64 when the fitted estimator uses float64.
        dtype = np.float64

    options = container.get_options(
        op, dict(return_cov=False, return_std=False, optim=None)
    )
    if hasattr(op, "kernel_") and op.kernel_ is not None:
        kernel = op.kernel_
    elif op.kernel is None:
        kernel = C(1.0, constant_value_bounds="fixed") * RBF(
            1.0, length_scale_bounds="fixed"
        )
    else:
        kernel = op.kernel

    if not hasattr(op, "X_train_") or op.X_train_ is None:
        out0 = _zero_vector_of_size(
            X, keepdims=1, output_names=out[:1], dtype=dtype, op_version=opv
        )

        outputs = [out0]
        if options["return_cov"]:
            outputs.append(
                convert_kernel(
                    kernel, X, output_names=out[1:], dtype=dtype, op_version=opv
                )
            )
        if options["return_std"]:
            outputs.append(
                OnnxSqrt(
                    convert_kernel_diag(kernel, X, dtype=dtype, op_version=opv),
                    output_names=out[1:],
                    op_version=opv,
                )
            )
    else:
        # Code scikit-learn
        # K_trans = self.kernel_(X, self.X_train_)
        # y_mean = K_trans.dot(self.alpha_)  # Line 4 (y_mean = f_star)
        # y_mean = self._y_train_mean + y_mean * self._y_train_std

        x_computation = X
        if dtype != input_dtype:
            x_computation = OnnxCast(
                X, to=onnx_proto.TensorProto.DOUBLE, op_version=opv
            )
        k_trans = convert_kernel(
            kernel,
            x_computation,
            x_train=op.X_train_.astype(dtype),
            dtype=dtype,
            optim=options.get("optim", None),
            op_version=opv,
        )
        k_trans.set_onnx_name_prefix("kgpd")
        y_mean_b = OnnxMatMul(k_trans, op.alpha_.astype(dtype), op_version=opv)

        mean_y = op._y_train_mean.astype(dtype)
        if len(mean_y.shape) == 1:
            mean_y = mean_y.reshape((*mean_y.shape, 1))

        if not hasattr(op, "_y_train_std") or np.all(op._y_train_std == 1):
            if isinstance(y_mean_b, (np.float32, np.float64)):
                y_mean_b = np.array([y_mean_b])
            if isinstance(mean_y, (np.float32, np.float64)):
                mean_y = np.array([mean_y])
            y_mean = OnnxAdd(y_mean_b, mean_y.T, op_version=opv)
        else:
            # A bug was fixed in 0.23 and it changed
            # the predictions when return_std is True.
            # See https://github.com/scikit-learn/scikit-learn/pull/15782.
            # y_mean = self._y_train_std * y_mean + self._y_train_mean
            var_y = op._y_train_std.astype(dtype)
            if len(var_y.shape) == 1:
                var_y = var_y.reshape((*var_y.shape, 1))
            if isinstance(var_y, (np.float32, np.float64)):
                var_y = np.array([var_y])
            if isinstance(mean_y, (np.float32, np.float64)):
                mean_y = np.array([mean_y])
            y_mean = OnnxAdd(
                OnnxMul(y_mean_b, var_y.T, op_version=opv), mean_y.T, op_version=opv
            )

        y_mean.set_onnx_name_prefix("gpr")
        y_mean_reshaped = OnnxReshapeApi13(
            y_mean,
            np.array([-1, mean_y.shape[0]], dtype=np.int64),
            op_version=opv,
            output_names=out[:1] if dtype == input_dtype else None,
        )
        if dtype != input_dtype:
            y_mean_reshaped = OnnxCast(
                y_mean_reshaped,
                to=onnx_proto.TensorProto.FLOAT,
                op_version=opv,
                output_names=out[:1],
            )
        outputs = [y_mean_reshaped]

        if options["return_cov"]:
            raise NotImplementedError()
        if options["return_std"]:
            if hasattr(op, "_K_inv") and op._K_inv is not None:
                # scikit-learn < 0.24.2
                _K_inv = op._K_inv
            else:
                # scikit-learn >= 0.24.2
                L_inv = solve_triangular(op.L_.T, np.eye(op.L_.shape[0]))
                _K_inv = L_inv.dot(L_inv.T)

            # y_var = self.kernel_.diag(X)
            y_var = convert_kernel_diag(
                kernel, X, dtype=dtype, optim=options.get("optim", None), op_version=opv
            )

            # y_var -= np.einsum("ij,ij->i",
            #       np.dot(K_trans, self._K_inv), K_trans)
            k_dot = OnnxMatMul(k_trans, _K_inv.astype(dtype), op_version=opv)
            ys_var = OnnxSub(
                y_var,
                OnnxReduceSumApi11(
                    OnnxMul(k_dot, k_trans, op_version=opv),
                    axes=[1],
                    keepdims=0,
                    op_version=opv,
                ),
                op_version=opv,
            )

            # y_var_negative = y_var < 0
            # if np.any(y_var_negative):
            #     y_var[y_var_negative] = 0.0
            ys0_var = OnnxMax(ys_var, np.array([0], dtype=dtype), op_version=opv)

            if hasattr(op, "_y_train_std"):
                # y_var = y_var * self._y_train_std**2
                # _y_train_std is a scalar when y is one-dimensional,
                # OnnxMul requires an array.
                ys0_var = OnnxMul(
                    ys0_var,
                    np.atleast_1d(op._y_train_std**2).astype(dtype),
                    op_version=opv,
                )

            # var = np.sqrt(ys0_var)
            var = OnnxSqrt(ys0_var, op_version=opv)
            var = OnnxTranspose(
                var,
                output_names=out[1:] if dtype == input_dtype else None,
                op_version=opv,
            )
            if dtype != input_dtype:
                var = OnnxCast(
                    var,
                    to=onnx_proto.TensorProto.FLOAT,
                    op_version=opv,
                    output_names=out[1:],
                )
            var.set_onnx_name_prefix("gprv")
            outputs.append(var)

    for o in outputs:
        o.add_to(scope, container)


def _erf_float64(z, opv):
    # ONNX Runtime's CPU Erf kernel only supports float32. The large, signed
    # coefficients in the probability approximation require double precision.
    # Integrate erf(z) = 2*z/sqrt(pi) * integral_0^1 exp(-(z*t)**2) dt.
    nodes, weights = np.polynomial.legendre.leggauss(24)
    t = (nodes + 1) / 2
    # Beyond +/-6, erf rounds to +/-1 in double precision.
    z = OnnxClip(z, np.array(-6.0), np.array(6.0), op_version=opv)
    z_squared = OnnxUnsqueezeApi11(
        OnnxMul(z, z, op_version=opv), axes=[-1], op_version=opv
    )
    exponent = OnnxMul(z_squared, -(t**2), op_version=opv)
    integral = OnnxMatMul(
        OnnxExp(exponent, op_version=opv), weights / np.sqrt(np.pi), op_version=opv
    )
    return OnnxMul(z, integral, op_version=opv)


def convert_gaussian_process_classifier(
    scope: Scope, operator: Operator, container: ModelComponentContainer
):
    """
    Convert a binary GaussianProcessClassifier using the input precision.
    By default, ZipMap returns class probabilities as float32 map values.
    Set ``zipmap=False`` to return a tensor in the input precision.
    Set ``optim="cdist"`` to use ONNX Runtime's CDist operator for distances.

    For ill-conditioned kernels, float32 rounding can produce negative
    predictive variances and NaN probabilities. Set ``use_float64=True``
    to compute in double precision without changing the output dtype.
    For float32 inputs this doubles storage for the n-by-n projection,
    which takes O(n^3) time to precompute.
    """
    X = operator.inputs[0]
    out = operator.outputs
    op = operator.raw_operator
    op_est = operator.raw_operator.base_estimator_
    opv = container.target_opset
    if opv is None:
        raise RuntimeError("container.target_opset must not be None")
    if OnnxEinsum is None:
        raise RuntimeError("target opset must be >= 12 for operator 'einsum'.")
    if LAMBDAS is None:
        raise RuntimeError("Only scikit-learn>=0.22 is supported.")
    outputs = []

    options = container.get_options(op, dict(optim=None, use_float64=False))
    if hasattr(op, "kernel_") and op.kernel_ is not None:
        kernel = op.kernel_
    elif op.kernel is None:
        kernel = C(1.0, constant_value_bounds="fixed") * RBF(
            1.0, length_scale_bounds="fixed"
        )
    else:
        kernel = op.kernel

    if not hasattr(op_est, "X_train_"):
        raise NotImplementedError("Only binary classification is iplemented.")
    input_dtype = guess_numpy_type(X.type)
    if input_dtype != np.float64:
        input_dtype = np.float32
    dtype = np.float64 if options["use_float64"] else input_dtype
    if input_dtype != dtype:
        X = OnnxCast(X, to=onnx_proto.TensorProto.DOUBLE, op_version=opv)
    K_starT = convert_kernel(
        kernel,
        X,
        x_train=op_est.X_train_.astype(dtype, copy=False),
        dtype=dtype,
        optim=options.get("optim", None),
        op_version=opv,
    )
    K_star = OnnxTranspose(K_starT, op_version=opv)
    K_star.set_onnx_name_prefix("kstar")

    # common
    # f_star = K_star.T.dot(self.y_train_ - self.pi_)
    f_star_right = (op_est.y_train_ - op_est.pi_).astype(dtype).reshape((-1, 1))
    f_star = OnnxMatMul(K_starT, f_star_right, op_version=opv)
    f_star.set_onnx_name_prefix("f_star")

    best = OnnxCast(
        OnnxNot(
            OnnxLess(f_star, np.array([0], dtype=dtype), op_version=opv), op_version=opv
        ),
        to=onnx_proto.TensorProto.INT64,
        op_version=opv,
    )
    classes = OnnxArrayFeatureExtractor(op.classes_.astype(np.int64), best)
    labels = OnnxReshapeApi13(
        classes, np.array([-1], dtype=np.int64), op_version=opv, output_names=out[:1]
    )
    labels.set_onnx_name_prefix("labels")
    outputs.append(labels)

    # predict_proba
    # L and W are fixed after fitting. Solve once at conversion time so
    # inference only needs a standard ONNX matrix multiplication.
    projection = solve_triangular(
        op_est.L_.astype(np.float64, copy=False), np.diag(op_est.W_sr_), lower=True
    )
    v = OnnxMatMul(projection.astype(dtype, copy=False), K_star, op_version=opv)
    v.set_onnx_name_prefix("solve")

    # var_f_star = self.kernel_.diag(X) - np.einsum("ij,ij->j", v, v)
    var_f_star_kernel = convert_kernel_diag(
        kernel, X, dtype=dtype, optim=options.get("optim", None), op_version=opv
    )
    var_f_star_kernel.set_onnx_name_prefix("diag")
    var_f_star = OnnxSub(
        var_f_star_kernel,
        OnnxEinsum(v, v, equation="ij,ij->j", op_version=opv),
        op_version=opv,
    )
    var_f_star.set_onnx_name_prefix("var_f_star")

    # Each integral simplifies to erf(lambda * f / sqrt(1 + 2 * lambda**2 * var)) / 2.
    variance = OnnxReshapeApi13(
        var_f_star, np.array([-1, 1], dtype=np.int64), op_version=opv
    )
    scale = OnnxAdd(
        np.array([1.0], dtype=dtype),
        OnnxMul(variance, (2 * LAMBDAS.T**2).astype(dtype), op_version=opv),
        op_version=opv,
    )
    z = OnnxDiv(
        OnnxMul(f_star, LAMBDAS.T.astype(dtype), op_version=opv),
        OnnxSqrt(scale, op_version=opv),
        op_version=opv,
    )

    erf = OnnxErf(z, op_version=opv) if dtype == np.float32 else _erf_float64(z, opv)
    pi_star = OnnxAdd(
        OnnxMatMul(erf, (COEFS / 2).astype(dtype), op_version=opv),
        np.array([COEFS.sum() / 2], dtype=dtype),
        op_version=opv,
    )
    pi_star.set_onnx_name_prefix("pi_star2")
    final = OnnxConcat(
        OnnxAdd(
            OnnxNeg(pi_star, op_version=opv), np.array([1], dtype=dtype), op_version=opv
        ),
        pi_star,
        op_version=opv,
        axis=1,
        output_names=out[1:2] if input_dtype == dtype else None,
    )
    if input_dtype != dtype:
        final = OnnxCast(
            final,
            to=onnx_proto.TensorProto.FLOAT,
            op_version=opv,
            output_names=out[1:2],
        )
    outputs.append(final)

    for o in outputs:
        o.add_to(scope, container)


if OnnxConstantOfShape is not None:
    register_converter(
        "SklearnGaussianProcessRegressor",
        convert_gaussian_process_regressor,
        options={
            "return_cov": [False, True],
            "return_std": [False, True],
            "optim": [None, "cdist"],
        },
    )

if OnnxEinsum is not None:
    register_converter(
        "SklearnGaussianProcessClassifier",
        convert_gaussian_process_classifier,
        options={
            "optim": [None, "cdist"],
            "use_float64": [False, True],
            "nocl": [False, True],
            "output_class_labels": [False, True],
            "zipmap": [False, True],
        },
    )
