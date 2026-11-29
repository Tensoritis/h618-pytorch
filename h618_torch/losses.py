"""labelled_cross_entropy(): the language-model loss without scoring unlabelled positions.

    from h618_torch import labelled_cross_entropy

    hidden = model.body(tokens)                       # (batch, length, width)
    loss = labelled_cross_entropy(model.lm_head, hidden, labels)

In place of

    loss = F.cross_entropy(model.lm_head(hidden).flatten(0, 1), labels.flatten())

When many labels are -100 (padding, or the prompt in instruction tuning), the usual line still
computes a score for every word at those positions and then throws it away. With a 32,000-word
vocabulary on the H618, skipping them made loss plus backward 2.8x faster with a quarter of the
positions labelled and 1.3x with three quarters. With every position labelled it changes
nothing. Loss and gradients are the same up to float32 rounding (results/patterns.txt).

`head` must treat each position on its own, as an nn.Linear output layer does.
"""
import torch.nn.functional as F

__all__ = ["labelled_cross_entropy"]


def labelled_cross_entropy(head, hidden, labels, *, ignore_index=-100, weight=None,
                           reduction="mean", label_smoothing=0.0):
    """Cross entropy of head(hidden) against integer labels, over the labelled positions.

    hidden is (..., width) and labels has the same leading shape. reduction is "mean" or
    "sum", as in F.cross_entropy; "none" is not offered.
    """
    if reduction not in ("mean", "sum"):
        raise ValueError('reduction must be "mean" or "sum"')
    if hidden.shape[:-1] != labels.shape:
        raise ValueError(f"hidden {tuple(hidden.shape)} does not match labels {tuple(labels.shape)}")
    keep = labels != ignore_index
    return F.cross_entropy(head(hidden[keep]), labels[keep], ignore_index=ignore_index,
                           weight=weight, reduction=reduction, label_smoothing=label_smoothing)
