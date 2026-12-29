"""Entry points for symbolic tracing into :class:`tensorplay.graph.GraphModule`."""

from __future__ import annotations

from typing import Any, Optional

from .tracer import Tracer


def symbolic_trace(root: Any, concrete_args: Optional[dict[str, Any]] = None):
    """Symbolically trace a module or callable into an executable :class:`GraphModule`.

    Args:
        root (nn.Module | Callable[..., Any]): Module or function to trace.
        concrete_args (dict[str, Any] | None, optional): Optional mapping of
            argument names to concrete Python values to specialize during
            tracing rather than representing them as symbolic placeholders.

    Returns:
        GraphModule: Traced module wrapping the captured :class:`Graph`.

    Example::

        >>> gm = tensorplay.graph.symbolic_trace(model)
        >>> gm.graph.lint()
    """
    return Tracer(concrete_args=concrete_args).trace(root)


def wrap(fn_or_name=None):
    """Mark a function as a leaf call target during symbolic tracing.

    Can be used as ``@wrap`` directly on a function, ``@wrap()`` as a
    decorator factory, or ``wrap("name")`` to register a callable without
    tracing into its body.

    Args:
        fn_or_name (Callable | str | None, optional): Function to preserve as a
            leaf call target, or an optional name/empty invocation returning a
            decorator.

    Returns:
        Callable: The wrapped function or decorator.
    """
    if fn_or_name is None:
        return lambda fn: fn
    if callable(fn_or_name):
        return fn_or_name
    return lambda fn: fn


__all__ = ["symbolic_trace", "wrap"]
