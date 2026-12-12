"""Freeze supported PyTorch networks as scalar expressions."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from . import _core
from ._rate_file import _write_rate

if TYPE_CHECKING:
    from torch import nn  # pyright: ignore[reportMissingImports]  # the optional `torch` extra


def export_torch_rate(
    model: nn.Sequential, file: str | Path, *, inputs: Sequence[str], log_rate: bool = False
) -> Path:
    """Write a fitted FP64 Sequential with Linear, Tanh, ReLU, Sigmoid or Identity layers.

    List the feature names in the order used to train the network. The model
    must be in evaluation mode and end with one value per input row. Use
    `log_rate=True` to exponentiate a fitted log-rate in every consumer.
    ``export_rate(model, file, inputs=...)`` calls this function.

    Parameters
    ----------
    model
        A nonempty ``torch.nn.Sequential`` in float64 and evaluation mode, with standard
        layer forward methods and no hooks.
    file
        The ``.smrate`` path to write.
    inputs
        The feature names, in the order of the network's input columns.
    log_rate
        Exponentiate the network's output.

    Returns
    -------
    pathlib.Path
        The written file, readable with ``read_rate()`` in Python and ``sm_read_rate()``
        in R.

    Raises
    ------
    ValueError
        For an unsupported layer, a network in training mode, hooks, or more than one
        output.
    """
    import torch  # pyright: ignore[reportMissingImports]
    from torch import nn  # pyright: ignore[reportMissingImports]

    if type(model) is not nn.Sequential or not len(model):
        raise ValueError("Export requires a nonempty torch.nn.Sequential.")
    if any(layer.training for layer in model.modules()):
        raise ValueError("Switch the fitted model to evaluation mode with model.eval().")
    if (
        isinstance(inputs, str)
        or not len(inputs)
        or any(not isinstance(name, str) for name in inputs)
    ):
        raise ValueError("Pass the network's input names as a nonempty sequence of strings.")
    for layer in model.modules():
        if "forward" in vars(layer) or layer._forward_pre_hooks or layer._forward_hooks:
            raise ValueError(
                "Export requires standard PyTorch layer forward methods without hooks."
            )

    _, max_nodes = _core.rate_limits()
    if len(inputs) > max_nodes:
        raise ValueError("Export a smaller network with fewer input features.")
    units = list(range(1, len(inputs) + 1))
    offsets = [0]
    connections: list[int] = []
    weights: list[float] = []
    activations: list[str] = []

    def add_unit(sources: Sequence[int], parameters: Sequence[float], activation: str) -> int:
        connections.extend(sources)
        weights.extend(parameters)
        activations.append(activation)
        offsets.append(len(weights))
        return len(inputs) + len(activations)

    elementwise = {nn.Tanh: "tanh", nn.ReLU: "relu", nn.Sigmoid: "sigmoid"}
    for layer in model:
        layer_type = type(layer)
        if type(layer) is nn.Linear:
            parameters = (layer.weight,) if layer.bias is None else (layer.weight, layer.bias)
            if any(parameter.dtype != torch.float64 for parameter in parameters):
                raise ValueError("Train and export the network in torch.float64.")
            if layer.in_features != len(units) or layer.out_features < 1:
                raise ValueError(
                    "The Linear layer shape does not match the previous feature count."
                )
            if len(weights) + sum(parameter.numel() for parameter in parameters) > max_nodes:
                raise ValueError("Export a smaller network with fewer fitted weights.")
            rows = layer.weight.detach().cpu().tolist()
            if layer.bias is not None:
                # PyTorch's affine layer adds the bias after the weighted inputs.
                for row, bias in zip(rows, layer.bias.detach().cpu().tolist(), strict=True):
                    row.append(bias)
            sources = units if layer.bias is None else [*units, 0]
            units = [add_unit(sources, row, "identity") for row in rows]
        elif layer_type in elementwise:
            units = [add_unit([unit], [1.0], elementwise[layer_type]) for unit in units]
        elif layer_type is not nn.Identity:
            raise ValueError(
                f"Cannot export layer {layer_type.__name__}; use Linear, Tanh, ReLU or Sigmoid."
            )
        if len(weights) > max_nodes or len(inputs) + len(activations) > max_nodes:
            raise ValueError("Export a smaller network with fewer units or weights.")
    if len(units) != 1:
        raise ValueError("The exported network must return one value per feature row.")
    encoded = _core.encode_rate_network(
        tuple(inputs),
        np.asarray(offsets, dtype=np.int32),
        np.asarray(connections, dtype=np.int32),
        np.asarray(weights, dtype=np.float64),
        tuple(activations),
        units[0],
        log_rate,
    )
    return _write_rate(encoded, file)
