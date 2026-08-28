"""Anchor Supervised Revocable Decoding (ASRD) for LLaDA-family diffusion LLMs.

Reference: "Follow the Latent Roadmap: Navigating Revocable Decoding for Diffusion
LLMs with Anchor Tokens" (arXiv:2606.16847).

The decoder is training-free and confined to the embedding space, so it stays
compatible with FlashAttention.  Every step performs a *single* forward pass that
simultaneously (a) drafts new tokens at ``[MASK]`` positions and (b) verifies the
tokens that are already committed but not yet trusted.

Three components, following Section 4 of the paper:

* Anchor Tokens Cache (Sec. 4.1) -- a fixed-size FIFO of positions whose top-1
  prediction stayed identical for ``consistency_k`` consecutive steps.
* Anchor-Guided Generation (Sec. 4.2) -- replaces each mask embedding with an
  entropy-weighted convex blend toward the anchor centroid.
* Anchor-Perturbed Verification (Sec. 4.3) -- adds an orthogonal anchor-derived
  probe to committed-but-pending embeddings and remasks the ones whose top-1
  prediction flips.
"""

import torch
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# Anchor Tokens Cache (Sec. 4.1)
# --------------------------------------------------------------------------- #
class AnchorTokensCache:
    """Fixed-capacity FIFO over anchor *positions*, one queue per batch row.

    Implements ``I_t = FIFO_m(I_{t-1} u {i : i in A_t})``.  Positions already in
    the cache keep their original arrival order, so a token is only ever evicted
    by newer anchors pushing it out of the window.
    """

    def __init__(self, capacity, batch_size, device):
        self.capacity = int(capacity)
        self.device = device
        self._queues = [[] for _ in range(batch_size)]

    def add(self, row, positions):
        """Append ``positions`` (iterable of ints) to row ``row``'s queue."""
        queue = self._queues[row]
        known = set(queue)
        for position in positions:
            position = int(position)
            if position not in known:
                queue.append(position)
                known.add(position)
        if len(queue) > self.capacity:
            del queue[: len(queue) - self.capacity]

    def indices(self, row):
        return self._queues[row]

    def mask(self, seq_length):
        """Bool tensor ``(batch, seq_length)`` marking the cached anchor positions."""
        out = torch.zeros(len(self._queues), seq_length, dtype=torch.bool, device=self.device)
        for row, queue in enumerate(self._queues):
            if queue:
                out[row, torch.tensor(queue, dtype=torch.long, device=self.device)] = True
        return out


# --------------------------------------------------------------------------- #
# Embedding-space helpers
# --------------------------------------------------------------------------- #
def get_word_embeddings(model):
    """Return the input-layer word-embedding module, unwrapping DDP/accelerate."""
    target = model
    for attr in ("module", "_orig_mod"):
        while hasattr(target, attr):
            target = getattr(target, attr)
    if hasattr(target, "get_input_embeddings"):
        embeddings = target.get_input_embeddings()
        if embeddings is not None:
            return embeddings
    # LLaDA exposes the table at ``model.model.transformer.wte``.
    return target.model.transformer.wte


def prediction_entropy(logits):
    """Shannon entropy of the per-position predictive distribution."""
    log_probs = F.log_softmax(logits.float(), dim=-1)
    return -(log_probs.exp() * log_probs).sum(dim=-1)


def normalized_entropy(entropy, positions):
    """Min-max normalize ``entropy`` over ``positions``, per batch row (Sec. 4.2).

    Returns zeros wherever the row is degenerate (``E_max == E_min``) or empty,
    which reduces the guided injection to a no-op there.
    """
    normalized = torch.zeros_like(entropy)
    for row in range(entropy.shape[0]):
        selected = positions[row]
        if not selected.any():
            continue
        values = entropy[row][selected]
        e_min, e_max = values.min(), values.max()
        if e_max > e_min:
            normalized[row][selected] = (values - e_min) / (e_max - e_min)
    return normalized


def anchor_centroid(embeddings, atc):
    """``c_t = mean_{j in I_t} e_t^j`` per batch row.

    Returns a ``(batch, 1, dim)`` tensor plus a ``(batch,)`` bool mask telling
    which rows actually hold anchors.
    """
    batch_size, _, dim = embeddings.shape
    centroid = torch.zeros(batch_size, 1, dim, dtype=embeddings.dtype, device=embeddings.device)
    valid = torch.zeros(batch_size, dtype=torch.bool, device=embeddings.device)
    for row in range(batch_size):
        queue = atc.indices(row)
        if not queue:
            continue
        index = torch.tensor(queue, dtype=torch.long, device=embeddings.device)
        centroid[row, 0] = embeddings[row, index].mean(dim=0)
        valid[row] = True
    return centroid, valid


def anchor_guided_generation(embeddings, mask_embedding, centroid, gamma, mask_positions):
    """Sec. 4.2: ``e_t^i = (1 - gamma_t^i) e_mask + gamma_t^i c_t`` on mask positions."""
    gamma = gamma.unsqueeze(-1).to(embeddings.dtype)
    blended = (1.0 - gamma) * mask_embedding + gamma * centroid
    return torch.where(mask_positions.unsqueeze(-1), blended, embeddings)


def anchor_perturbed_verification(embeddings, centroid, beta, pending_positions):
    """Sec. 4.3: ``e_t^i <- e_t^i + beta * d_t^i`` on committed-but-pending positions.

    The probe is the component of the anchor centroid orthogonal to the committed
    embedding, ``d_t^i = c_t - (<c_t, e_t^i> / ||e_t^i||^2) e_t^i``.  Because it is
    an orthogonal residual its norm is bounded by ``||c_t||``, so the probe keeps
    the same scale no matter how many pending tokens change.
    """
    if beta == 0.0:
        return embeddings
    squared_norm = embeddings.pow(2).sum(dim=-1, keepdim=True).clamp_min(1e-6)
    projection = (centroid * embeddings).sum(dim=-1, keepdim=True) / squared_norm * embeddings
    direction = centroid - projection
    perturbed = embeddings + beta * direction.to(embeddings.dtype)
    return torch.where(pending_positions.unsqueeze(-1), perturbed, embeddings)


# --------------------------------------------------------------------------- #
# Decoding loop
# --------------------------------------------------------------------------- #
@torch.no_grad()
def generate(
    model,
    prompt,
    steps=512,
    gen_length=512,
    block_length=32,
    threshold=0.7,
    atc_size=16,
    alpha=0.1,
    beta=0.2,
    consistency_k=2,
    mask_id=126336,
    return_steps=False,
):
    """Decode ``gen_length`` tokens from ``prompt`` with ASRD.

    Args:
        model: masked diffusion LM accepting either ``input_ids`` or ``inputs_embeds``.
        prompt: ``(batch, prompt_length)`` token ids.
        steps: total forward-pass budget, split evenly across the semi-AR blocks.
        gen_length: number of tokens to generate.
        block_length: semi-AR block size (32 in the paper).
        threshold: unmasking threshold ``tau``; a mask position is committed once
            its confidence exceeds it.
        atc_size: Anchor Tokens Cache capacity ``m``.
        alpha: guidance strength on the mask side (Anchor-Guided Generation).
        beta: perturbation strength on the pending side (Anchor-Perturbed
            Verification); at ``0`` nothing is ever revoked.
        consistency_k: temporal-consistency window ``k`` for anchor promotion.
        mask_id: id of the ``[MASK]`` token.
        return_steps: also return the number of forward passes actually used.

    Returns:
        The completed sequence, or ``(sequence, forward_passes)`` when
        ``return_steps`` is set.
    """
    device = prompt.device
    batch_size, prompt_length = prompt.shape
    seq_length = prompt_length + gen_length

    x = torch.full((batch_size, seq_length), mask_id, dtype=torch.long, device=device)
    x[:, :prompt_length] = prompt.clone()

    assert gen_length % block_length == 0, "gen_length must be divisible by block_length"
    num_blocks = gen_length // block_length
    block_budget = max(1, steps // num_blocks)

    word_embeddings = get_word_embeddings(model)
    mask_embedding = word_embeddings(torch.tensor([mask_id], device=device)).view(1, 1, -1)

    atc = AnchorTokensCache(atc_size, batch_size, device)
    # Per-position count of consecutive steps whose top-1 agreed with the token
    # committed there; drives anchor promotion (Sec. 4.1).
    consistency = torch.zeros_like(x)
    previous_entropy = None
    forward_passes = 0

    for block in range(num_blocks):
        block_start = prompt_length + block * block_length
        block_end = prompt_length + (block + 1) * block_length

        for _ in range(block_budget):
            block_mask = torch.zeros_like(x, dtype=torch.bool)
            block_mask[:, block_start:block_end] = x[:, block_start:block_end] == mask_id
            if not block_mask.any():
                break

            # Threshold-passed tokens of the active block.  Those held in the ATC
            # are trusted anchors; the remainder are pending and get verified.
            committed = torch.zeros_like(x, dtype=torch.bool)
            committed[:, block_start:block_end] = x[:, block_start:block_end] != mask_id
            pending = committed & ~atc.mask(seq_length)

            embeddings = word_embeddings(x)
            centroid, has_anchor = anchor_centroid(embeddings, atc)
            if has_anchor.any():
                active = has_anchor.view(-1, 1)
                if alpha != 0.0:
                    if previous_entropy is None:
                        # No previous-step logits yet, so the injection is a no-op.
                        gamma = torch.zeros_like(x, dtype=torch.float32)
                    else:
                        gamma = alpha * normalized_entropy(previous_entropy, block_mask)
                    embeddings = anchor_guided_generation(
                        embeddings, mask_embedding, centroid, gamma, block_mask & active
                    )
                if beta != 0.0:
                    embeddings = anchor_perturbed_verification(
                        embeddings, centroid, beta, pending & active
                    )

            logits = model(inputs_embeds=embeddings).logits
            forward_passes += 1
            # Never "decode" a position back into [MASK]: that would stall the block.
            logits[..., mask_id] = torch.finfo(logits.dtype).min

            confidence, top1 = F.softmax(logits.float(), dim=-1).max(dim=-1)

            # -- Drafting: commit every mask position that clears the threshold.
            newly_decoded = block_mask & (confidence > threshold)
            for row in range(batch_size):
                if block_mask[row].any() and not newly_decoded[row].any():
                    # Guarantee progress so that the block always terminates.
                    ranked = torch.where(block_mask[row], confidence[row], torch.full_like(confidence[row], -float("inf")))
                    newly_decoded[row, ranked.argmax()] = True
            x = torch.where(newly_decoded, top1, x)

            # -- Verification: revoke pending tokens whose top-1 flipped (Sec. 4.3).
            #    ``pending`` was taken before drafting and never overlaps the newly
            #    decoded positions, so the two updates cannot interfere.
            if beta != 0.0:
                x = torch.where(pending & (top1 != x), torch.full_like(x, mask_id), x)

            # -- Anchor Tokens Cache update (Sec. 4.1).
            #    The consistency window is counted from the moment a position is
            #    committed: a token whose top-1 keeps agreeing with its committed
            #    value for `consistency_k` consecutive steps is promoted to an
            #    anchor.  A revoked (or flipped) token resets its counter, so only
            #    temporally stable tokens ever reach the cache.
            in_block = torch.zeros_like(x, dtype=torch.bool)
            in_block[:, block_start:block_end] = True
            agrees = in_block & (x != mask_id) & (top1 == x)
            consistency = torch.where(agrees, consistency + 1, torch.zeros_like(consistency))

            entropy = prediction_entropy(logits)
            promoted = agrees & (consistency >= consistency_k)
            for row in range(batch_size):
                positions = promoted[row].nonzero(as_tuple=True)[0].tolist()
                if positions:
                    atc.add(row, positions)
                elif not atc.indices(row) and agrees[row].any():
                    # Cold start: while the consistency window is still incomplete
                    # nothing can be promoted, so seed with the single lowest-entropy
                    # threshold-passed token to avoid an empty cache (Appendix A.1).
                    ranked = torch.where(agrees[row], entropy[row], torch.full_like(entropy[row], float("inf")))
                    atc.add(row, [ranked.argmin().item()])

            previous_entropy = entropy

        # Budget exhausted with masks left: fill them greedily so decoding terminates.
        remaining = torch.zeros_like(x, dtype=torch.bool)
        remaining[:, block_start:block_end] = x[:, block_start:block_end] == mask_id
        if remaining.any():
            logits = model(x).logits
            forward_passes += 1
            logits[..., mask_id] = torch.finfo(logits.dtype).min
            x = torch.where(remaining, logits.argmax(dim=-1), x)

    return (x, forward_passes) if return_steps else x
