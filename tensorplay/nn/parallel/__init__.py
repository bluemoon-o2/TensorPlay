from tensorplay.nn.parallel.data_parallel import (
    DataParallel,
    data_parallel,
    gather,
    parallel_apply,
    scatter,
)
import tensorplay.distributed as _distributed

if _distributed.is_available():
    from tensorplay.nn.parallel.distributed import DistributedDataParallel
else:
    DistributedDataParallel = None

from tensorplay.nn.parallel.vocab_parallel import (
    VocabParallelHead,
    vocab_parallel_cross_entropy,
)
from tensorplay.nn.parallel.context_parallel import (
    context_parallel_attention,
    local_sequence_bounds,
)
from tensorplay.nn.parallel.domain_parallel import (
    domain_parallel_reduce_slices,
    gather_domain,
    halo_exchange,
    local_domain_bounds,
    shard_domain,
)
from tensorplay.nn.parallel.tensor_parallel import (
    ColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
    SequenceParallelOutput,
    VocabParallelEmbedding,
    apply_tensor_parallel,
    gather_sequence,
    tp_sharded_parameter_names,
)

__all__ = [
    "ColumnParallelLinear",
    "DataParallel",
    "DistributedDataParallel",
    "QKVParallelLinear",
    "RowParallelLinear",
    "SequenceParallelOutput",
    "VocabParallelEmbedding",
    "VocabParallelHead",
    "apply_tensor_parallel",
    "context_parallel_attention",
    "domain_parallel_reduce_slices",
    "gather_domain",
    "gather_sequence",
    "halo_exchange",
    "local_domain_bounds",
    "local_sequence_bounds",
    "shard_domain",
    "tp_sharded_parameter_names",
    "vocab_parallel_cross_entropy",
]
