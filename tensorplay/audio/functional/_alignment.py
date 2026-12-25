from dataclasses import dataclass
from typing import List, Optional, Tuple

import tensorplay as tensorplay
from tensorplay import Tensor
from ._extension import fail_if_no_align

__all__ = []


def _ctc_forced_align_single(
    log_probs_2d: Tensor,
    targets_1d: Tensor,
    T: int,
    L: int,
    blank: int,
) -> Tuple[Tensor, Tensor]:
    """Exact Viterbi CTC forced alignment for one sequence."""
    device = log_probs_2d.device
    lp = log_probs_2d[:T].detach().to(device="cpu", dtype=tensorplay.float64)
    tgt = [int(v) for v in targets_1d[:L].detach().to(device="cpu").tolist()]
    if L == 0:
        path = tensorplay.full((T,), blank, dtype=tensorplay.int64, device=device)
        scores = log_probs_2d[:T, blank].clone()
        return path, scores

    repeats = sum(1 for i in range(1, L) if tgt[i] == tgt[i - 1])
    if T < L + repeats:
        raise ValueError(
            f"Input length ({T}) must be >= target length ({L}) + consecutive repeats ({repeats})."
        )

    # Extended CTC state sequence: [blank, y0, blank, y1, ..., y_{L-1}, blank]
    S = 2 * L + 1
    ext = [blank if (s % 2 == 0) else tgt[s // 2] for s in range(S)]
    neg_inf = float("-inf")
    lp_list = lp.tolist()

    dp_prev = [neg_inf] * S
    dp_prev[0] = lp_list[0][ext[0]]
    dp_prev[1] = lp_list[0][ext[1]]
    backptr = [[0] * S for _ in range(T)]

    for t in range(1, T):
        dp_curr = [neg_inf] * S
        row = lp_list[t]
        bt_row = backptr[t]
        for s in range(S):
            best_val = dp_prev[s]
            best_prev = s
            if s > 0 and dp_prev[s - 1] > best_val:
                best_val = dp_prev[s - 1]
                best_prev = s - 1
            if (
                s > 1
                and ext[s] != blank
                and ext[s] != ext[s - 2]
                and dp_prev[s - 2] > best_val
            ):
                best_val = dp_prev[s - 2]
                best_prev = s - 2
            dp_curr[s] = best_val + row[ext[s]]
            bt_row[s] = best_prev
        dp_prev = dp_curr

    # Backtrack from the better of final blank (S - 1) and final label (S - 2)
    cur_s = S - 1 if dp_prev[S - 1] >= dp_prev[S - 2] else S - 2
    path_list = [0] * T
    for t in range(T - 1, -1, -1):
        path_list[t] = ext[cur_s]
        cur_s = backptr[t][cur_s]

    path = tensorplay.tensor(path_list, dtype=tensorplay.int64, device=device)
    scores = log_probs_2d[:T][tensorplay.arange(T, device=device), path]
    return path, scores


def forced_align(
    log_probs: Tensor,
    targets: Tensor,
    input_lengths: Optional[Tensor] = None,
    target_lengths: Optional[Tensor] = None,
    blank: int = 0,
) -> Tuple[Tensor, Tensor]:
    r"""Align a CTC label sequence to an emission.

    .. devices:: CPU CUDA


    Args:
        log_probs (Tensor): log probability of CTC emission output.
            Tensor of shape `(B, T, C)`. where `B` is the batch size, `T` is the input length,
            `C` is the number of characters in alphabet including blank.
        targets (Tensor): Target sequence. Tensor of shape `(B, L)`,
            where `L` is the target length.
        input_lengths (Tensor or None, optional):
            Lengths of the inputs (max value must each be <= `T`). 1-D Tensor of shape `(B,)`.
        target_lengths (Tensor or None, optional):
            Lengths of the targets. 1-D Tensor of shape `(B,)`.
        blank (int, optional): The index of blank symbol in CTC emission. (Default: 0)

    Returns:
        Tuple(Tensor, Tensor):
            Tensor: Label for each time step in the alignment path computed using forced alignment.

            Tensor: Log probability scores of the labels for each time step.
    """
    if log_probs.ndim != 3:
        raise ValueError(f"log_probs must be 3D (B, T, C), got shape {tuple(log_probs.shape)}")
    if targets.ndim != 2:
        raise ValueError(f"targets must be 2D (B, L), got shape {tuple(targets.shape)}")
    if targets.numel() > 0:
        if bool((targets == blank).any().item()):
            raise ValueError(f"targets Tensor shouldn't contain blank index. Found {targets}.")
        if int(tensorplay.max(targets).item()) >= log_probs.shape[-1]:
            raise ValueError("targets values must be less than the CTC dimension")

    batch_size, max_t = int(log_probs.size(0)), int(log_probs.size(1))
    if input_lengths is None:
        input_lengths = tensorplay.full((batch_size,), max_t, dtype=tensorplay.int64, device=log_probs.device)
    if target_lengths is None:
        target_lengths = tensorplay.full((batch_size,), int(targets.size(1)), dtype=tensorplay.int64, device=targets.device)

    in_lens = [int(v) for v in input_lengths.detach().to("cpu").tolist()]
    tgt_lens = [int(v) for v in target_lengths.detach().to("cpu").tolist()]

    out_paths = tensorplay.full((batch_size, max_t), blank, dtype=tensorplay.int64, device=log_probs.device)
    out_scores = tensorplay.zeros((batch_size, max_t), dtype=log_probs.dtype, device=log_probs.device)
    for b in range(batch_size):
        T_b = in_lens[b]
        L_b = tgt_lens[b]
        p_b, s_b = _ctc_forced_align_single(log_probs[b], targets[b], T_b, L_b, blank)
        out_paths[b, :T_b] = p_b
        out_scores[b, :T_b] = s_b
    return out_paths, out_scores


@dataclass
class TokenSpan:
    """TokenSpan()
    Token with time stamps and score. Returned by :py:func:`merge_tokens`.
    """

    token: int
    """The token"""
    start: int
    """The start time (inclusive) in emission time axis."""
    end: int
    """The end time (exclusive) in emission time axis."""
    score: float
    """The score of the this token."""

    def __len__(self) -> int:
        """Returns the time span"""
        return self.end - self.start


def merge_tokens(tokens: Tensor, scores: Tensor, blank: int = 0) -> List[TokenSpan]:
    """Removes repeated tokens and blank tokens from the given CTC token sequence.

    Args:
        tokens (Tensor): Alignment tokens (unbatched) returned from :py:func:`forced_align`.
            Shape: `(time, )`.
        scores (Tensor): Alignment scores (unbatched) returned from :py:func:`forced_align`.
            Shape: `(time, )`. When computing the token-size score, the given score is averaged
            across the corresponding time span.

    Returns:
        list of TokenSpan

    Example:
        >>> aligned_tokens, scores = forced_align(emission, targets, input_lengths, target_lengths)
        >>> token_spans = merge_tokens(aligned_tokens[0], scores[0])
    """
    if tokens.ndim != 1 or scores.ndim != 1:
        raise ValueError("`tokens` and `scores` must be 1D Tensor.")
    if len(tokens) != len(scores):
        raise ValueError("`tokens` and `scores` must be the same length.")

    diff = tensorplay.diff(
        tokens, prepend=tensorplay.tensor([-1], device=tokens.device), append=tensorplay.tensor([-1], device=tokens.device)
    )
    changes_wo_blank = tensorplay.nonzero((diff != 0)).squeeze().tolist()
    tokens = tokens.tolist()
    spans = [
        TokenSpan(token=token, start=start, end=end, score=scores[start:end].mean().item())
        for start, end in zip(changes_wo_blank[:-1], changes_wo_blank[1:])
        if (token := tokens[start]) != blank
    ]
    return spans
