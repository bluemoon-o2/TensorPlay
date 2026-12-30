# mypy: allow-untyped-defs
import warnings

import tensorplay
from tensorplay import Tensor
from tensorplay.distributions import constraints
from tensorplay.distributions.utils import lazy_property, _is_all_true
from tensorplay.distributions._types import _size


__all__ = ["Distribution"]

_MPS_VALIDATE_ALL = getattr(tensorplay._C, "_mps_validate_all", None)
_COMPILER = getattr(tensorplay, "compiler", None)
_PROXY_CLS = None
_INT64_MIN = -(1 << 63)
_INT64_MAX = (1 << 63) - 1
_INDEP_CLS = constraints._IndependentConstraint
_REAL_CLS = constraints._Real
_BOOL_CLS = constraints._Boolean
_INT_INTERVAL_CLS = constraints._IntegerInterval
_GT_CLS = constraints._GreaterThan
_GE_CLS = constraints._GreaterThanEq
_LT_CLS = constraints._LessThan
_INTERVAL_CLS = constraints._Interval
_HALF_OPEN_CLS = constraints._HalfOpenInterval
_INT_LT_CLS = constraints._IntegerLessThan
_INT_GT_CLS = constraints._IntegerGreaterThan


def _is_proxy(value) -> bool:
    if type(value) is Tensor:
        return False
    global _PROXY_CLS
    if _PROXY_CLS is None:
        from tensorplay.graph.proxy import Proxy

        _PROXY_CLS = Proxy
    return isinstance(value, _PROXY_CLS)


def _is_tracing_or_compiling(value=None) -> bool:
    """Return True when executing under compiler/export graph capture or on a Proxy."""
    compiler = _COMPILER
    if compiler is not None:
        if compiler.is_compiling() or compiler.is_exporting():
            return True
    if value is not None:
        return _is_proxy(value)
    return False


def _to_exact_int64(bound) -> int | None:
    if isinstance(bound, bool):
        return int(bound)
    if isinstance(bound, int):
        return bound if _INT64_MIN <= bound <= _INT64_MAX else None
    if isinstance(bound, float) and bound.is_integer():
        iv = int(bound)
        if float(iv) == bound and _INT64_MIN <= iv <= _INT64_MAX:
            return iv
    return None


def _validate_constraint_all(constraint, value) -> bool | None:
    """Single-dispatch MPS validation for common constraints.

    Returns True/False when handled directly on MPS, or None to fall back
    to `constraint.check(value)` + `_is_all_true`.
    """
    if (
        _MPS_VALIDATE_ALL is None
        or not isinstance(value, Tensor)
        or value.device.type != "mps"
    ):
        return None

    c = constraint
    min_dim = 0
    while type(c) is _INDEP_CLS or isinstance(c, _INDEP_CLS):
        min_dim += c.reinterpreted_batch_ndims
        c = c.base_constraint
    if min_dim > 0 and value.dim() < c.event_dim + min_dim:
        expected = c.event_dim + min_dim
        raise ValueError(
            f"Expected value.dim() >= {expected} but got {value.dim()}"
        )

    is_fp = value.is_floating_point()
    mode = -1
    lo_f = 0.0
    hi_f = 0.0
    lo_i = 0
    hi_i = 0
    cls = type(c)

    if cls is _REAL_CLS or isinstance(c, _REAL_CLS):
        mode = 0
    elif cls is _INT_INTERVAL_CLS or isinstance(c, _INT_INTERVAL_CLS):
        lo, hi = c.lower_bound, c.upper_bound
        if not (isinstance(lo, (int, float)) and isinstance(hi, (int, float))):
            return None
        if is_fp:
            lo_f, hi_f = float(lo), float(hi)
        else:
            li, hi_v = _to_exact_int64(lo), _to_exact_int64(hi)
            if li is None or hi_v is None:
                return None
            lo_i, hi_i = li, hi_v
        mode = 5
    elif cls is _GT_CLS or isinstance(c, _GT_CLS):
        lo = c.lower_bound
        if not isinstance(lo, (int, float)):
            return None
        if is_fp:
            lo_f = float(lo)
        else:
            li = _to_exact_int64(lo)
            if li is None:
                return None
            lo_i = li
        mode = 1
    elif cls is _BOOL_CLS or isinstance(c, _BOOL_CLS):
        mode = 6
    elif cls is _GE_CLS or isinstance(c, _GE_CLS):
        lo = c.lower_bound
        if not isinstance(lo, (int, float)):
            return None
        if is_fp:
            lo_f = float(lo)
        else:
            li = _to_exact_int64(lo)
            if li is None:
                return None
            lo_i = li
        mode = 2
    elif cls is _LT_CLS or isinstance(c, _LT_CLS):
        hi = c.upper_bound
        if not isinstance(hi, (int, float)):
            return None
        if is_fp:
            hi_f = float(hi)
        else:
            hi_v = _to_exact_int64(hi)
            if hi_v is None:
                return None
            hi_i = hi_v
        mode = 3
    elif cls is _INTERVAL_CLS or isinstance(c, _INTERVAL_CLS):
        lo, hi = c.lower_bound, c.upper_bound
        if not (isinstance(lo, (int, float)) and isinstance(hi, (int, float))):
            return None
        if is_fp:
            lo_f, hi_f = float(lo), float(hi)
        else:
            li, hi_v = _to_exact_int64(lo), _to_exact_int64(hi)
            if li is None or hi_v is None:
                return None
            lo_i, hi_i = li, hi_v
        mode = 4
    elif cls is _HALF_OPEN_CLS or isinstance(c, _HALF_OPEN_CLS):
        lo, hi = c.lower_bound, c.upper_bound
        if not (isinstance(lo, (int, float)) and isinstance(hi, (int, float))):
            return None
        if is_fp:
            lo_f, hi_f = float(lo), float(hi)
        else:
            li, hi_v = _to_exact_int64(lo), _to_exact_int64(hi)
            if li is None or hi_v is None:
                return None
            lo_i, hi_i = li, hi_v
        mode = 8
    elif cls is _INT_LT_CLS or isinstance(c, _INT_LT_CLS):
        hi = c.upper_bound
        if not isinstance(hi, (int, float)):
            return None
        if is_fp:
            hi_f = float(hi)
        else:
            hi_v = _to_exact_int64(hi)
            if hi_v is None:
                return None
            hi_i = hi_v
        mode = 9
    elif cls is _INT_GT_CLS or isinstance(c, _INT_GT_CLS):
        lo = c.lower_bound
        if not isinstance(lo, (int, float)):
            return None
        if is_fp:
            lo_f = float(lo)
        else:
            li = _to_exact_int64(lo)
            if li is None:
                return None
            lo_i = li
        mode = 10
    else:
        return None

    res = _MPS_VALIDATE_ALL(value, mode, lo_f, hi_f, lo_i, hi_i)
    if res < 0:
        return None
    return res != 0


class Distribution:
    r"""
    Distribution is the abstract base class for probability distributions.

    Args:
        batch_shape (tensorplay.Size): The shape over which parameters are batched.
        event_shape (tensorplay.Size): The shape of a single sample (without batching).
        validate_args (bool, optional): Whether to validate arguments. Default: None.
    """

    has_rsample = False
    has_enumerate_support = False
    _validate_args = __debug__

    @staticmethod
    def set_default_validate_args(value: bool) -> None:
        """
        Sets whether validation is enabled or disabled.

        The default behavior mimics Python's ``assert`` statement: validation
        is on by default, but is disabled if Python is run in optimized mode
        (via ``python -O``). Validation may be expensive, so you may want to
        disable it once a model is working.

        Args:
            value (bool): Whether to enable validation.
        """
        if value not in [True, False]:
            raise ValueError
        Distribution._validate_args = value

    def __init__(
        self,
        batch_shape: tensorplay.Size = tensorplay.Size(),
        event_shape: tensorplay.Size = tensorplay.Size(),
        validate_args: bool | None = None,
    ) -> None:
        self._batch_shape = batch_shape
        self._event_shape = event_shape
        if validate_args is not None:
            self._validate_args = validate_args
        if self._validate_args and not _is_tracing_or_compiling():
            try:
                arg_constraints = self.arg_constraints
            except NotImplementedError:
                arg_constraints = {}
                warnings.warn(
                    f"{self.__class__} does not define `arg_constraints`. "
                    + "Please set `arg_constraints = {}` or initialize the distribution "
                    + "with `validate_args=False` to turn off validation.",
                    stacklevel=2,
                )
            for param, constraint in arg_constraints.items():
                if constraints.is_dependent(constraint):
                    continue  # skip constraints that cannot be checked
                if param not in self.__dict__ and isinstance(
                    getattr(type(self), param), lazy_property
                ):
                    continue  # skip checking lazily-constructed args
                value = getattr(self, param)
                if _is_proxy(value):
                    continue
                ok = _validate_constraint_all(constraint, value)
                if ok is None:
                    valid = constraint.check(value)
                    ok = _is_all_true(valid)
                if not ok:
                    raise ValueError(
                        f"Expected parameter {param} "
                        f"({type(value).__name__} of shape {tuple(value.shape)}) "
                        f"of distribution {repr(self)} "
                        f"to satisfy the constraint {repr(constraint)}, "
                        f"but found invalid values:\n{value}"
                    )
        super().__init__()

    def expand(self, batch_shape: _size, _instance=None):
        """
        Returns a new distribution instance (or populates an existing instance
        provided by a derived class) with batch dimensions expanded to
        `batch_shape`. This method calls :class:`~tensorplay.Tensor.expand` on
        the distribution's parameters. As such, this does not allocate new
        memory for the expanded distribution instance. Additionally,
        this does not repeat any args checking or parameter broadcasting in
        `__init__.py`, when an instance is first created.

        Args:
            batch_shape (tensorplay.Size): the desired expanded size.
            _instance: new instance provided by subclasses that
                need to override `.expand`.

        Returns:
            New distribution instance with batch dimensions expanded to
            `batch_shape`.
        """
        raise NotImplementedError

    @property
    def batch_shape(self) -> tensorplay.Size:
        """
        Returns the shape over which parameters are batched.
        """
        return self._batch_shape

    @property
    def event_shape(self) -> tensorplay.Size:
        """
        Returns the shape of a single sample (without batching).
        """
        return self._event_shape

    @property
    def arg_constraints(self) -> dict[str, constraints.Constraint]:
        """
        Returns a dictionary from argument names to
        :class:`~tensorplay.distributions.constraints.Constraint` objects that
        should be satisfied by each argument of this distribution. Args that
        are not tensors need not appear in this dict.
        """
        raise NotImplementedError

    @property
    def support(self) -> constraints.Constraint | None:
        """
        Returns a :class:`~tensorplay.distributions.constraints.Constraint` object
        representing this distribution's support.
        """
        raise NotImplementedError

    @property
    def mean(self) -> Tensor:
        """
        Returns the mean of the distribution.
        """
        raise NotImplementedError

    @property
    def mode(self) -> Tensor:
        """
        Returns the mode of the distribution.
        """
        raise NotImplementedError(f"{self.__class__} does not implement mode")

    @property
    def variance(self) -> Tensor:
        """
        Returns the variance of the distribution.
        """
        raise NotImplementedError

    @property
    def stddev(self) -> Tensor:
        """
        Returns the standard deviation of the distribution.
        """
        return self.variance.sqrt()

    def sample(self, sample_shape: _size = tensorplay.Size()) -> Tensor:
        """
        Generates a sample_shape shaped sample or sample_shape shaped batch of
        samples if the distribution parameters are batched.
        """
        with tensorplay.no_grad():
            return self.rsample(sample_shape)

    def rsample(self, sample_shape: _size = tensorplay.Size()) -> Tensor:
        """
        Generates a sample_shape shaped reparameterized sample or sample_shape
        shaped batch of reparameterized samples if the distribution parameters
        are batched.
        """
        raise NotImplementedError

    def log_prob(self, value: Tensor) -> Tensor:
        """
        Returns the log of the probability density/mass function evaluated at
        `value`.

        Args:
            value (Tensor):
        """
        raise NotImplementedError

    def cdf(self, value: Tensor) -> Tensor:
        """
        Returns the cumulative density/mass function evaluated at
        `value`.

        Args:
            value (Tensor):
        """
        raise NotImplementedError

    def icdf(self, value: Tensor) -> Tensor:
        """
        Returns the inverse cumulative density/mass function evaluated at
        `value`.

        Args:
            value (Tensor):
        """
        raise NotImplementedError

    def enumerate_support(self, expand: bool = True) -> Tensor:
        """
        Returns tensor containing all values supported by a discrete
        distribution. The result will enumerate over dimension 0, so the shape
        of the result will be `(cardinality,) + batch_shape + event_shape`
        (where `event_shape = ()` for univariate distributions).

        Note that this enumerates over all batched tensors in lock-step
        `[[0, 0], [1, 1], ...]`. With `expand=False`, enumeration happens
        along dim 0, but with the remaining batch dimensions being
        singleton dimensions, `[[0], [1], ..`.

        To iterate over the full Cartesian product use
        `itertools.product(m.enumerate_support())`.

        Args:
            expand (bool): whether to expand the support over the
                batch dims to match the distribution's `batch_shape`.

        Returns:
            Tensor iterating over dimension 0.
        """
        raise NotImplementedError

    def entropy(self) -> Tensor:
        """
        Returns entropy of distribution, batched over batch_shape.

        Returns:
            Tensor of shape batch_shape.
        """
        raise NotImplementedError

    def perplexity(self) -> Tensor:
        """
        Returns perplexity of distribution, batched over batch_shape.

        Returns:
            Tensor of shape batch_shape.
        """
        return tensorplay.exp(self.entropy())

    def _extended_shape(self, sample_shape: _size = tensorplay.Size()) -> tensorplay.Size:
        """
        Returns the size of the sample returned by the distribution, given
        a `sample_shape`. Note, that the batch and event shapes of a distribution
        instance are fixed at the time of construction. If this is empty, the
        returned shape is upcast to (1,).

        Args:
            sample_shape (tensorplay.Size): the size of the sample to be drawn.
        """
        if not isinstance(sample_shape, tensorplay.Size):
            sample_shape = tensorplay.Size(sample_shape)
        return tensorplay.Size(sample_shape + self._batch_shape + self._event_shape)

    def _validate_sample(self, value: Tensor) -> None:
        """
        Argument validation for distribution methods such as `log_prob`,
        `cdf` and `icdf`. The rightmost dimensions of a value to be
        scored via these methods must agree with the distribution's batch
        and event shapes.

        Args:
            value (Tensor): the tensor whose log probability is to be
                computed by the `log_prob` method.
        Raises
            ValueError: when the rightmost dimensions of `value` do not match the
                distribution's batch and event shapes.
        """
        if _is_tracing_or_compiling(value):
            return
        if not isinstance(value, tensorplay.Tensor):
            raise ValueError("The value argument to log_prob must be a Tensor")

        actual_shape = value.size()
        if self._event_shape or actual_shape != self._batch_shape:
            event_dim_start = len(actual_shape) - len(self._event_shape)
            if actual_shape[event_dim_start:] != self._event_shape:
                raise ValueError(
                    f"The right-most size of value must match event_shape: {actual_shape} vs {self._event_shape}."
                )

            expected_shape = self._batch_shape + self._event_shape
            for i, j in zip(reversed(actual_shape), reversed(expected_shape)):
                if i != 1 and j != 1 and i != j:
                    raise ValueError(
                        f"Value is not broadcastable with batch_shape+event_shape: {actual_shape} vs {expected_shape}."
                    )
        try:
            support = self.support
        except NotImplementedError:
            warnings.warn(
                f"{self.__class__} does not define `support` to enable "
                + "sample validation. Please initialize the distribution with "
                + "`validate_args=False` to turn off validation.",
                stacklevel=2,
            )
            return
        if support is None:
            raise AssertionError("support is unexpectedly None")
        ok = _validate_constraint_all(support, value)
        if ok is None:
            valid = support.check(value)
            ok = _is_all_true(valid)
        if not ok:
            raise ValueError(
                "Expected value argument "
                f"({type(value).__name__} of shape {tuple(value.shape)}) "
                f"to be within the support ({repr(support)}) "
                f"of the distribution {repr(self)}, "
                f"but found invalid values:\n{value}"
            )

    def _get_checked_instance(self, cls, _instance=None):
        if _instance is None and type(self).__init__ != cls.__init__:
            raise NotImplementedError(
                f"Subclass {self.__class__.__name__} of {cls.__name__} that defines a custom __init__ method "
                "must also define a custom .expand() method."
            )
        return self.__new__(type(self)) if _instance is None else _instance

    def __repr__(self) -> str:
        param_names = [k for k in self.arg_constraints if k in self.__dict__]
        args_string = ", ".join(
            [
                f"{p}: {self.__dict__[p] if self.__dict__[p].numel() == 1 else self.__dict__[p].size()}"
                for p in param_names
            ]
        )
        return self.__class__.__name__ + "(" + args_string + ")"
