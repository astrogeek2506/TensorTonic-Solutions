
import torch
import torch.nn.functional as F


def moe_combine(
    x: torch.Tensor,
    gates: torch.Tensor,
    indices: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor,
    w2: torch.Tensor,
    b2: torch.Tensor
) -> torch.Tensor:

    T, d = x.shape
    num_experts = w1.shape[0]

    # Output tensor
    output = torch.zeros(
        (T, d), dtype=torch.float32, device=x.device
    )

    # Process each expert
    for e in range(num_experts):

        # Find tokens assigned to expert e
        token_ids, slot_ids = torch.where(indices == e)

        if token_ids.numel() == 0:
            continue

        # 1. Dispatch: gather tokens
        tokens = x[token_ids]

        # 2. Run expert's two-layer network
        hidden = F.relu(tokens @ w1[e] + b1[e])

        expert_output = hidden @ w2[e] + b2[e]

        # 3. Get corresponding gates
        expert_gates = gates[token_ids, slot_ids]

        # 4. Weight expert outputs
        weighted_output = (
            expert_output * expert_gates.unsqueeze(-1)
        )

        # 5. Combine: scatter-add into original token positions
        output.index_add_(
            0, token_ids, weighted_output
        )

    return output
