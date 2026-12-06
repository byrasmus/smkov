"""The one module that touches JACT internals.

JACT keeps its model description public and its evaluation helpers private. smkov
calls the helpers instead of copying them, so derived fields, batch sizes and
validation follow the installed JACT version.
"""

from jact._derived import FieldGraph, FieldRuntime
from jact._field_values import as_field_value
from jact.cashflows import validate_cashflow_views as normalise_views
from jact.solver import _canonicalize_initial as initial_distribution
from jact.solver import _duration_width as duration_width
from jact.solver import _get_covariate_batch_size as input_batch_size
from jact.solver import _validate_duration_limit as check_duration_limit
from jact.solver import _validate_positive_integer as check_positive_integer

__all__ = [
    "FieldGraph",
    "FieldRuntime",
    "as_field_value",
    "check_duration_limit",
    "check_positive_integer",
    "duration_width",
    "initial_distribution",
    "input_batch_size",
    "normalise_views",
]
