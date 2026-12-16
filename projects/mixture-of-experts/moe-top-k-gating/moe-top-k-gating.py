
import torch
import torch.nn.functional as F


def top_k_gating(
    logits: torch.Tensor, k: int
) -> tuple[torch.Tensor, torch.Tensor]:

    probs = F.softmax(logits, dim=-1)

    topk_probs, topk_indices = torch.topk(
        probs, k=k, dim=-1
    )

    # Renormalize selected probabilities
    topk_probs = topk_probs / topk_probs.sum(
        dim=-1, keepdim=True
    )

    return topk_probs, topk_indices

