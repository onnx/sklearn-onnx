# SPDX-License-Identifier: Apache-2.0


from ..common._apply_operation import apply_identity
from ..common._registration import register_converter
from ..common._topology import Scope, Operator
from ..common._container import ModelComponentContainer
from ..common.data_types import DictionaryType, SequenceType


def _rename_zipmap_output(
    operator: Operator, container: ModelComponentContainer
) -> bool:
    source, target = operator.inputs[0], operator.outputs[0]
    if not (
        target.is_leaf
        and isinstance(source.type, SequenceType)
        and isinstance(source.type.element_type, DictionaryType)
    ):
        return False

    # Neither Identity nor Cast accepts a sequence of maps. If only the
    # name changes, let ZipMap produce the requested output directly.
    if source.type.to_onnx_type() != target.type.to_onnx_type():
        raise TypeError(
            f"Cannot cast ZipMap output {target.full_name!r} to {target.type}. "
            "Use None in final_types to keep the map, or set "
            "options={'zipmap': False} to get a probability tensor."
        )
    container.swap_names(source.full_name, target.full_name)
    return True


def convert_sklearn_identity(
    scope: Scope, operator: Operator, container: ModelComponentContainer
):
    if _rename_zipmap_output(operator, container):
        return
    apply_identity(
        scope,
        operator.inputs[0].full_name,
        operator.outputs[0].full_name,
        container,
        operator_name=scope.get_unique_operator_name("CIdentity"),
    )


register_converter("SklearnIdentity", convert_sklearn_identity)
