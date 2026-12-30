# mypy: allow-untyped-defs

import tensorplay
import tensorplay.nn.functional as F
from tensorplay import nan, Tensor
from tensorplay.distributions import constraints
from tensorplay.distributions.distribution import (
    Distribution,
    _is_tracing_or_compiling,
)
from tensorplay.distributions.utils import lazy_property, logits_to_probs, probs_to_logits


__all__ = ["Categorical"]

_MPS_CATEGORICAL_SAMPLE = getattr(
    tensorplay._C, "_mps_categorical_sample", None
)
_MIN_REAL_BY_DTYPE: dict = {}
_INT_INTERVAL_CACHE: dict[int, constraints.Constraint] = {}
_EMPTY_SIZE = tensorplay.Size()


class Categorical(Distribution):
    r"""
    Creates a categorical distribution parameterized by either :attr:`probs` or
    :attr:`logits` (but not both).

    .. note::
        It is equivalent to the distribution that :func:`tensorplay.multinomial`
        samples from.

    Samples are integers from :math:`\{0, \ldots, K-1\}` where `K` is ``probs.size(-1)``.

    If `probs` is 1-dimensional with length-`K`, each element is the relative probability
    of sampling the class at that index.

    If `probs` is N-dimensional, the first N-1 dimensions are treated as a batch of
    relative probability vectors.

    .. note:: The `probs` argument must be non-negative, finite and have a non-zero sum,
              and it will be normalized to sum to 1 along the last dimension. :attr:`probs`
              will return this normalized value.
              The `logits` argument will be interpreted as unnormalized log probabilities
              and can therefore be any real number. It will likewise be normalized so that
              the resulting probabilities sum to 1 along the last dimension. :attr:`logits`
              will return this normalized value.

    See also: :func:`tensorplay.multinomial`

    Example::

        >>> # xdoctest: +IGNORE_WANT("non-deterministic")
        >>> m = Categorical(tensorplay.tensor([ 0.25, 0.25, 0.25, 0.25 ]))
        >>> m.sample()  # equal probability of 0, 1, 2, 3
        tensor(3)

    Args:
        probs (Tensor): event probabilities
        logits (Tensor): event log probabilities (unnormalized)
    """

    # pyrefly: ignore [bad-override]
    arg_constraints = {"probs": constraints.simplex, "logits": constraints.real_vector}
    has_enumerate_support = True

    def __init__(
        self,
        probs: Tensor | None = None,
        logits: Tensor | None = None,
        validate_args: bool | None = None,
    ) -> None:
        if (probs is None) == (logits is None):
            raise ValueError(
                "Either `probs` or `logits` must be specified, but not both."
            )
        if probs is not None:
            if probs.dim() < 1:
                raise ValueError("`probs` parameter must be at least one-dimensional.")
            # pyrefly: ignore [read-only]
            self.probs = probs / probs.sum(-1, keepdim=True)
        else:
            if logits is None:
                raise AssertionError("logits is unexpectedly None")
            if logits.dim() < 1:
                raise ValueError("`logits` parameter must be at least one-dimensional.")
            # Normalize
            # pyrefly: ignore [read-only]
            if logits.is_floating_point():
                self.logits = F.log_softmax(logits, dim=-1)
            else:
                self.logits = logits - logits.logsumexp(dim=-1, keepdim=True)
        self._param = self.probs if probs is not None else self.logits
        param_shape = self._param.shape
        self._num_events = param_shape[-1]
        batch_shape = param_shape[:-1] if len(param_shape) > 1 else _EMPTY_SIZE
        # pyrefly: ignore [bad-argument-type]
        super().__init__(batch_shape, validate_args=validate_args)

    def expand(self, batch_shape, _instance=None):
        new = self._get_checked_instance(Categorical, _instance)
        batch_shape = tensorplay.Size(batch_shape)
        param_shape = batch_shape + tensorplay.Size((self._num_events,))
        if "probs" in self.__dict__:
            new.probs = self.probs.expand(param_shape)
            new._param = new.probs
        if "logits" in self.__dict__:
            new.logits = self.logits.expand(param_shape)
            new._param = new.logits
        new._num_events = self._num_events
        super(Categorical, new).__init__(batch_shape, validate_args=False)
        new._validate_args = self._validate_args
        return new

    def _new(self, *args, **kwargs):
        return self._param.new(*args, **kwargs)

    @constraints.dependent_property(is_discrete=True, event_dim=0)
    # pyrefly: ignore [bad-override]
    def support(self):
        k = self._num_events
        if k <= 4096:
            cached = _INT_INTERVAL_CACHE.get(k)
            if cached is None:
                cached = constraints.integer_interval(0, k - 1)
                _INT_INTERVAL_CACHE[k] = cached
            return cached
        return constraints.integer_interval(0, k - 1)

    @lazy_property
    def logits(self) -> Tensor:
        return probs_to_logits(self.probs)

    @lazy_property
    def probs(self) -> Tensor:
        return logits_to_probs(self.logits)

    @property
    def param_shape(self) -> tensorplay.Size:
        return self._param.size()

    @property
    def mean(self) -> Tensor:
        return tensorplay.full(
            self._extended_shape(),
            nan,
            dtype=self.probs.dtype,
            device=self.probs.device,
        )

    @property
    def mode(self) -> Tensor:
        return self.probs.argmax(dim=-1)

    @property
    def variance(self) -> Tensor:
        return tensorplay.full(
            self._extended_shape(),
            nan,
            dtype=self.probs.dtype,
            device=self.probs.device,
        )

    def sample(self, sample_shape=_EMPTY_SIZE):
        if sample_shape == _EMPTY_SIZE:
            num_samples = 1
            out_shape = self._batch_shape
        else:
            if not isinstance(sample_shape, tensorplay.Size):
                sample_shape = tensorplay.Size(sample_shape)
            num_samples = sample_shape.numel()
            out_shape = self._extended_shape(sample_shape)
        if (
            _MPS_CATEGORICAL_SAMPLE is not None
            and self._param.device.type == "mps"
            and self._param.is_floating_point()
            and 1 <= self._num_events <= 4096
            and not _is_tracing_or_compiling(self._param)
        ):
            if "probs" in self.__dict__:
                param_2d = self.probs.reshape(-1, self._num_events)
                samples_2d = _MPS_CATEGORICAL_SAMPLE(param_2d, num_samples, False)
            else:
                param_2d = self.logits.reshape(-1, self._num_events)
                samples_2d = _MPS_CATEGORICAL_SAMPLE(param_2d, num_samples, True)
            return samples_2d.reshape(out_shape)
        probs_2d = self.probs.reshape(-1, self._num_events)
        samples_2d = tensorplay.multinomial(probs_2d, num_samples, True).T
        return samples_2d.reshape(out_shape)

    def log_prob(self, value):
        if self._validate_args:
            self._validate_sample(value)
        if value.dtype != tensorplay.int64:
            value = value.long()
        if value.shape == self._batch_shape:
            return self.logits.gather(-1, value.unsqueeze(-1)).squeeze(-1)
        value = value.unsqueeze(-1)
        value, log_pmf = tensorplay.broadcast_tensors(value, self.logits)
        value = value[..., :1]
        return log_pmf.gather(-1, value).squeeze(-1)

    def entropy(self):
        dt = self.logits.dtype
        min_real = _MIN_REAL_BY_DTYPE.get(dt)
        if min_real is None:
            min_real = tensorplay.finfo(dt).min
            _MIN_REAL_BY_DTYPE[dt] = min_real
        logits = tensorplay.clamp(self.logits, min=min_real)
        p_log_p = logits * self.probs
        return -p_log_p.sum(-1)

    def enumerate_support(self, expand=True):
        num_events = self._num_events
        values = tensorplay.arange(num_events, dtype=tensorplay.long, device=self._param.device)
        values = values.view((-1,) + (1,) * len(self._batch_shape))
        if expand:
            values = values.expand((-1,) + self._batch_shape)
        return values
