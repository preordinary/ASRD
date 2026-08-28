"""Dream generation utilities with Anchor Supervised Revocable Decoding (ASRD).

Reference: "Follow the Latent Roadmap: Navigating Revocable Decoding for Diffusion
LLMs with Anchor Tokens" (arXiv:2606.16847).

Copy this file, ``asrd_decoding.py`` and ``modeling_dream.py`` into your local
Dream checkpoint directory.  ``DreamGenerationConfig`` gains a ``decoding`` switch:

* ``decoding="asrd"`` (default) runs the ASRD sampler in ``_sample_asrd``;
* ``decoding="baseline"`` runs Dream's original fixed-schedule sampler, which is
  the ``1.0x`` reference row of the paper's tables.

The maths of the three ASRD components lives in ``asrd_decoding.py`` and is shared
verbatim with the LLaDA implementation; only the loop below is Dream-specific
(logits are shifted by one position, and the forward pass takes ``position_ids``).
"""

import warnings
import copy
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple, Union

import torch
import torch.distributions as dists
from torch.nn import functional as F
from transformers import __version__
from transformers.generation.configuration_utils import (
    GenerationConfig
)
from transformers.utils import (
    ModelOutput,
    is_torchdynamo_compiling,
    logging,
)

from .asrd_decoding import (
    AnchorTokensCache,
    anchor_centroid,
    anchor_guided_generation,
    anchor_perturbed_verification,
    normalized_entropy,
    prediction_entropy,
)

logger = logging.get_logger(__name__)


def top_p_logits(logits, top_p=None):
    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
    cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
    sorted_indices_to_remove = cumulative_probs > top_p
    sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
    sorted_indices_to_remove[..., 0] = 0

    mask = torch.zeros_like(logits, dtype=torch.bool, device=logits.device)
    mask = mask.scatter_(-1, sorted_indices, sorted_indices_to_remove)
    logits = logits.masked_fill(mask, torch.finfo(logits.dtype).min)
    return logits


def top_k_logits(logits, top_k=None):
    top_k = min(top_k, logits.size(-1))

    indices_to_remove = logits < torch.topk(logits, top_k)[0][..., -1, None]
    logits = logits.masked_fill(indices_to_remove, torch.finfo(logits.dtype).min)
    return logits


def sample_tokens(logits, temperature=0.0, top_p=None, top_k=None, margin_confidence=False, neg_entropy=False):
    if temperature > 0:
        logits = logits / temperature
    if top_p is not None and top_p < 1:
        logits = top_p_logits(logits, top_p)
    if top_k is not None:
        logits = top_k_logits(logits, top_k)
    probs = torch.softmax(logits, dim=-1)

    if temperature > 0:
        try:
            x0 = dists.Categorical(probs=probs).sample()
            confidence = torch.gather(probs, -1, x0.unsqueeze(-1)).squeeze(-1)
        except Exception:
            confidence, x0 = probs.max(dim=-1)
    else:
        confidence, x0 = probs.max(dim=-1)

    if margin_confidence:
        sorted_probs, _ = torch.sort(probs, dim=-1, descending=True)
        top1_probs = sorted_probs[:, 0]
        top2_probs = sorted_probs[:, 1]
        confidence = top1_probs - top2_probs

    if neg_entropy:
        epsilon = 1e-10
        log_probs = torch.log(probs + epsilon)
        confidence = torch.sum(probs * log_probs, dim=-1)

    return confidence, x0


@dataclass
class DreamModelOutput(ModelOutput):
    sequences: torch.LongTensor = None
    history: Optional[Tuple[torch.FloatTensor]] = None


class DreamGenerationConfig(GenerationConfig):
    def __init__(self, **kwargs):
        self.temperature: float = kwargs.pop("temperature", 0.0)
        self.top_p: Optional[float] = kwargs.pop("top_p", None)
        self.top_k: Optional[int] = kwargs.pop("top_k", None)
        self.max_length = kwargs.pop("max_length", 20)
        self.max_new_tokens = kwargs.pop("max_new_tokens", None)
        # diffusion specific params
        self.eps: float = kwargs.pop("eps", 1e-3)
        self.steps: int = kwargs.pop("steps", 512)
        self.alg: str = kwargs.pop("alg", 'origin')
        self.alg_temp: Optional[float] = kwargs.pop("alg_temp", None)

        # ASRD specific params (see asrd_decoding.generate for their meaning).
        self.decoding: str = kwargs.pop("decoding", "asrd")
        self.block_length: Optional[int] = kwargs.pop("block_length", None)
        self.threshold: float = kwargs.pop("threshold", 0.7)
        self.atc_size: int = kwargs.pop("atc_size", 16)
        self.alpha: float = kwargs.pop("alpha", 0.1)
        self.beta: float = kwargs.pop("beta", 0.2)
        self.consistency_k: int = kwargs.pop("consistency_k", 2)

        # Parameters that define the output variables of `generate`
        self.num_return_sequences: int = kwargs.pop("num_return_sequences", 1)
        self.return_dict_in_generate: bool = kwargs.pop("return_dict_in_generate", False)
        self.output_history: bool = kwargs.pop("output_history", False)

        # Special tokens that can be used at generation time
        self.mask_token_id = kwargs.pop("mask_token_id", None)
        self.pad_token_id = kwargs.pop("pad_token_id", None)
        self.bos_token_id = kwargs.pop("bos_token_id", None)
        self.eos_token_id = kwargs.pop("eos_token_id", None)

        # Wild card
        self.generation_kwargs = kwargs.pop("generation_kwargs", {})

        # The remaining attributes do not parametrize `.generate()`, but are informative and/or used by the hub
        # interface.
        self._from_model_config = kwargs.pop("_from_model_config", False)
        self._commit_hash = kwargs.pop("_commit_hash", None)
        self.transformers_version = kwargs.pop("transformers_version", __version__)

        # Additional attributes without default values
        if not self._from_model_config:
            # we don't want to copy values from the model config if we're initializing a `GenerationConfig` from a
            # model's default configuration file
            for key, value in kwargs.items():
                try:
                    setattr(self, key, value)
                except AttributeError as err:
                    logger.error(f"Can't set {key} with value {value} for {self}")
                    raise err

        # Validate the values of the attributes
        self.validate(is_init=True)

    def validate(self, is_init=False):
        pass


class DreamGenerationMixin:
    @staticmethod
    def _expand_inputs_for_generation(
        expand_size: int = 1,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.LongTensor] = None
    ) -> Tuple[torch.LongTensor, Dict[str, Any]]:
        """Expands tensors from [batch_size, ...] to [batch_size * expand_size, ...]"""
        # Do not call torch.repeat_interleave if expand_size is 1 because it clones
        # the input tensor and thus requires more memory although no change is applied
        if expand_size == 1:
            return input_ids, attention_mask
        if input_ids is not None:
            input_ids = input_ids.repeat_interleave(expand_size, dim=0)
        if attention_mask is not None:
            attention_mask = attention_mask.repeat_interleave(expand_size, dim=0)
        return input_ids, attention_mask

    def _validate_generated_length(self, generation_config, input_ids_length, has_default_max_length):
        """Performs validation related to the resulting generated length"""

        # Can't throw warnings/exceptions during compilation
        if is_torchdynamo_compiling():
            return

        # 1. Max length warnings related to poor parameterization
        if has_default_max_length and generation_config.max_new_tokens is None and generation_config.max_length == 20:
            # 20 is the default max_length of the generation config
            warnings.warn(
                f"Using the model-agnostic default `max_length` (={generation_config.max_length}) to control the "
                "generation length. We recommend setting `max_new_tokens` to control the maximum length of the "
                "generation.",
                UserWarning,
            )
        if input_ids_length >= generation_config.max_length:
            input_ids_string = "input_ids"
            raise ValueError(
                f"Input length of {input_ids_string} is {input_ids_length}, but `max_length` is set to"
                f" {generation_config.max_length}. This can lead to unexpected behavior. You should consider"
                " increasing `max_length` or, better yet, setting `max_new_tokens`."
            )

    def _prepare_generated_length(
        self,
        generation_config,
        has_default_max_length,
        input_ids_length,
    ):
        """Prepared max and min length in generation configs to avoid clashes between similar attributes"""

        if generation_config.max_new_tokens is not None:
            if not has_default_max_length and generation_config.max_length is not None:
                logger.warning(
                    f"Both `max_new_tokens` (={generation_config.max_new_tokens}) and `max_length`(="
                    f"{generation_config.max_length}) seem to have been set. `max_new_tokens` will take precedence. "
                    "Please refer to the documentation for more information. "
                    "(https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)"
                )
            generation_config.max_length = generation_config.max_new_tokens + input_ids_length

        elif has_default_max_length:
            if generation_config.max_length == DreamGenerationConfig().max_length:
                generation_config.max_length = generation_config.max_length + input_ids_length
                max_position_embeddings = getattr(self.config, "max_position_embeddings", None)
                if max_position_embeddings is not None:
                    generation_config.max_length = min(generation_config.max_length, max_position_embeddings)

        return generation_config

    def _prepare_generation_config(
        self, generation_config: Optional[DreamGenerationConfig], **kwargs: Dict
    ) -> DreamGenerationConfig:
        """
        Prepares the base generation config, then applies any generation configuration options from kwargs. This
        function handles retrocompatibility with respect to configuration files.
        """
        # priority: `generation_config` argument > `model.generation_config` (the default generation config)
        using_model_generation_config = False
        if generation_config is None:
            generation_config = DreamGenerationConfig.from_model_config(self.config)
            using_model_generation_config = True

        # `torch.compile` can't compile `copy.deepcopy`, arguments in `kwargs` that are part of `generation_config`
        # will mutate the object with `.update`. As such, passing these arguments through `kwargs` is disabled -- an
        # exception will be raised in `_validate_model_kwargs`
        if not is_torchdynamo_compiling():
            generation_config = copy.deepcopy(generation_config)
            _kwargs = generation_config.update(**kwargs)
            # If `generation_config` is provided, let's fallback ALL special tokens to the default values for the model
            if not using_model_generation_config:
                if generation_config.bos_token_id is None:
                    generation_config.bos_token_id = self.generation_config.bos_token_id
                if generation_config.eos_token_id is None:
                    generation_config.eos_token_id = self.generation_config.eos_token_id
                if generation_config.pad_token_id is None:
                    generation_config.pad_token_id = self.generation_config.pad_token_id
                if generation_config.mask_token_id is None:
                    generation_config.mask_token_id = self.generation_config.mask_token_id

        return generation_config

    def _prepare_special_tokens(
        self,
        generation_config: DreamGenerationConfig,
        device: Optional[Union[torch.device, str]] = None,
    ):
        """
        Prepares the special tokens for generation, overwriting the generation config with their processed versions
        converted to tensor.

        Note that `generation_config` is changed in place and stops being serializable after this method is called.
        That is no problem if called within `generate` (`generation_config` is a local copy that doesn't leave the
        function). However, if called outside `generate`, consider creating a copy of `generation_config` first.
        """

        # Convert special tokens to tensors
        def _tensor_or_none(token, device=None):
            if token is None:
                return token

            device = device if device is not None else self.device
            if isinstance(token, torch.Tensor):
                return token.to(device)
            return torch.tensor(token, device=device, dtype=torch.long)

        bos_token_tensor = _tensor_or_none(generation_config.bos_token_id, device=device)
        eos_token_tensor = _tensor_or_none(generation_config.eos_token_id, device=device)
        pad_token_tensor = _tensor_or_none(generation_config.pad_token_id, device=device)
        mask_token_tensor = _tensor_or_none(generation_config.mask_token_id, device=device)

        # We can have more than one eos token. Always treat it as a 1D tensor (when it exists).
        if eos_token_tensor is not None and eos_token_tensor.ndim == 0:
            eos_token_tensor = eos_token_tensor.unsqueeze(0)

        # Set pad token if unset (and there are conditions to do so)
        if pad_token_tensor is None and eos_token_tensor is not None:
            pad_token_tensor = eos_token_tensor[0]
            logger.warning(f"Setting `pad_token_id` to `eos_token_id`:{pad_token_tensor} for open-end generation.")

        # Update generation config with the updated special tokens tensors
        # NOTE: this must be written into a different attribute name than the one holding the original special tokens
        # (in their non-tensor form), in order to enable end-to-end compilation. See
        # https://pytorch.org/docs/stable/torch.compiler_cudagraph_trees.html#limitations
        generation_config._bos_token_tensor = bos_token_tensor
        generation_config._eos_token_tensor = eos_token_tensor
        generation_config._pad_token_tensor = pad_token_tensor
        generation_config._mask_token_tensor = mask_token_tensor

    @torch.no_grad()
    def diffusion_generate(
        self,
        inputs: Optional[torch.Tensor] = None,
        generation_config: Optional[DreamGenerationConfig] = None,
        **kwargs,
    ) -> Union[DreamModelOutput, torch.LongTensor]:
        # 1. Handle `generation_config` and kwargs that might update it, and validate the `.generate()` call
        generation_config = self._prepare_generation_config(generation_config, **kwargs)
        generation_tokens_hook_func = kwargs.pop("generation_tokens_hook_func", lambda step, x, logits: x)
        generation_logits_hook_func = kwargs.pop("generation_logits_hook_func", lambda step, x, logits: logits)
        # 2. Define model inputs
        assert inputs is not None
        input_ids = inputs
        device = input_ids.device
        attention_mask = kwargs.pop("attention_mask", None)
        self._prepare_special_tokens(generation_config, device=device)

        # 3. Prepare `max_length`.
        input_ids_length = input_ids.shape[-1]
        has_default_max_length = kwargs.get("max_length") is None and generation_config.max_length is not None
        generation_config = self._prepare_generated_length(
            generation_config=generation_config,
            has_default_max_length=has_default_max_length,
            input_ids_length=input_ids_length,
        )

        self._validate_generated_length(generation_config, input_ids_length, has_default_max_length)

        # 4. Check input_ids
        if not is_torchdynamo_compiling() and self.device.type != input_ids.device.type:
            warnings.warn(
                "You are calling .generate() with the `input_ids` being on a device type different"
                f" than your model's device. `input_ids` is on {input_ids.device.type}, whereas the model"
                f" is on {self.device.type}. You may experience unexpected behaviors or slower generation."
                " Please make sure that you have put `input_ids` to the"
                f" correct device by calling for example input_ids = input_ids.to('{self.device.type}') before"
                " running `.generate()`.",
                UserWarning,
            )
        if (
            hasattr(generation_config, "pad_token_id") and
            torch.any(input_ids == generation_config.pad_token_id) and
            attention_mask is None
        ):
            warnings.warn(
                "Padding was detected but no attention mask is passed here. For correct "
                "generation results, please set `attention_mask` when batch-padding inputs.",
                UserWarning,
            )

        input_ids, attention_mask = self._expand_inputs_for_generation(
            expand_size=generation_config.num_return_sequences,
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        result = self._sample(
            input_ids,
            attention_mask=attention_mask,
            generation_config=generation_config,
            generation_tokens_hook_func=generation_tokens_hook_func,
            generation_logits_hook_func=generation_logits_hook_func
        )
        return result

    # ----------------------------------------------------------------------- #
    # Shared plumbing
    # ----------------------------------------------------------------------- #
    def _prepare_attention(self, x, attention_mask, max_length):
        """Return the ``(attention_mask, position_ids)`` pair used by every forward."""
        if attention_mask is not None and torch.any(attention_mask == 0.0):
            attention_mask = F.pad(attention_mask, (0, max_length - attention_mask.shape[1]), value=1.0)
            tok_idx = attention_mask.long().cumsum(-1) - 1
            tok_idx.masked_fill_(attention_mask == 0, 1)
            attention_mask = torch.logical_and(
                attention_mask.unsqueeze(1).unsqueeze(-2),
                attention_mask.unsqueeze(1).unsqueeze(-1),
            )
        else:
            tok_idx = None
            attention_mask = "full"
        return attention_mask, tok_idx

    def _shifted_logits(self, attention_mask, tok_idx, x=None, inputs_embeds=None):
        """One forward pass, with Dream's one-position logits shift applied."""
        if inputs_embeds is None:
            outputs = self(x, attention_mask, tok_idx)
        else:
            outputs = self(attention_mask=attention_mask, position_ids=tok_idx, inputs_embeds=inputs_embeds)
        logits = outputs.logits
        return torch.cat([logits[:, :1], logits[:, :-1]], dim=1)

    def _sample(
        self,
        input_ids: torch.LongTensor,
        attention_mask: Optional[torch.LongTensor],
        generation_config: DreamGenerationConfig,
        generation_tokens_hook_func,
        generation_logits_hook_func
    ) -> Union[DreamModelOutput, torch.LongTensor]:
        if generation_config.decoding == "asrd":
            sampler = self._sample_asrd
        elif generation_config.decoding == "baseline":
            sampler = self._sample_baseline
        else:
            raise ValueError(f"unknown decoding: {generation_config.decoding}")
        return sampler(
            input_ids,
            attention_mask=attention_mask,
            generation_config=generation_config,
            generation_tokens_hook_func=generation_tokens_hook_func,
            generation_logits_hook_func=generation_logits_hook_func,
        )

    # ----------------------------------------------------------------------- #
    # ASRD sampler
    # ----------------------------------------------------------------------- #
    def _sample_asrd(
        self,
        input_ids: torch.LongTensor,
        attention_mask: Optional[torch.LongTensor],
        generation_config: DreamGenerationConfig,
        generation_tokens_hook_func,
        generation_logits_hook_func
    ) -> Union[DreamModelOutput, torch.LongTensor]:
        """Anchor Supervised Revocable Decoding, Section 4 of the paper.

        Threshold-based parallel unmasking, where each step performs a single
        forward pass that both drafts new tokens at ``[MASK]`` positions
        (Anchor-Guided Generation) and verifies the committed-but-not-yet-trusted
        ones (Anchor-Perturbed Verification).
        """
        output_history = generation_config.output_history
        return_dict_in_generate = generation_config.return_dict_in_generate
        max_length = generation_config.max_length
        mask_token_id = generation_config.mask_token_id
        steps = generation_config.steps

        threshold = generation_config.threshold
        atc_size = generation_config.atc_size
        alpha = generation_config.alpha
        beta = generation_config.beta
        consistency_k = generation_config.consistency_k

        histories = [] if (return_dict_in_generate and output_history) else None

        prompt_length = input_ids.shape[1]
        x = F.pad(input_ids, (0, max_length - prompt_length), value=mask_token_id)
        batch_size, seq_length = x.shape
        device = x.device
        gen_length = seq_length - prompt_length

        # Dream-Base uses full-sequence sampling; Dream-Instruct uses semi-AR
        # blocks of 32 (paper Sec. 5.1 and Appendix A.1).
        block_length = generation_config.block_length or gen_length
        assert gen_length % block_length == 0, "generated length must be divisible by block_length"
        num_blocks = gen_length // block_length
        block_budget = max(1, steps // num_blocks)

        attention_mask, tok_idx = self._prepare_attention(x, attention_mask, max_length)
        x = generation_tokens_hook_func(None, x, None)

        word_embeddings = self.get_input_embeddings()
        mask_embedding = word_embeddings(torch.tensor([mask_token_id], device=device)).view(1, 1, -1)

        atc = AnchorTokensCache(atc_size, batch_size, device)
        consistency = torch.zeros_like(x)
        previous_entropy = None
        self.asrd_forward_passes = 0
        step = 0

        for block in range(num_blocks):
            block_start = prompt_length + block * block_length
            block_end = prompt_length + (block + 1) * block_length

            for _ in range(block_budget):
                block_mask = torch.zeros_like(x, dtype=torch.bool)
                block_mask[:, block_start:block_end] = x[:, block_start:block_end] == mask_token_id
                if not block_mask.any():
                    break

                committed = torch.zeros_like(x, dtype=torch.bool)
                committed[:, block_start:block_end] = x[:, block_start:block_end] != mask_token_id
                pending = committed & ~atc.mask(seq_length)

                embeddings = word_embeddings(x)
                centroid, has_anchor = anchor_centroid(embeddings, atc)
                if has_anchor.any():
                    active = has_anchor.view(-1, 1)
                    if alpha != 0.0:
                        if previous_entropy is None:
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

                logits = self._shifted_logits(attention_mask, tok_idx, inputs_embeds=embeddings)
                self.asrd_forward_passes += 1
                logits = generation_logits_hook_func(step, x, logits)
                # Never "decode" a position back into [MASK]: that would stall the block.
                logits[..., mask_token_id] = torch.finfo(logits.dtype).min

                confidence, top1 = F.softmax(logits.float(), dim=-1).max(dim=-1)

                # -- Drafting: commit every mask position that clears the threshold.
                newly_decoded = block_mask & (confidence > threshold)
                for row in range(batch_size):
                    if block_mask[row].any() and not newly_decoded[row].any():
                        ranked = torch.where(
                            block_mask[row], confidence[row], torch.full_like(confidence[row], -float("inf"))
                        )
                        newly_decoded[row, ranked.argmax()] = True
                x = torch.where(newly_decoded, top1, x)

                # -- Verification: revoke pending tokens whose top-1 flipped.
                if beta != 0.0:
                    x = torch.where(pending & (top1 != x), torch.full_like(x, mask_token_id), x)

                # -- Anchor Tokens Cache update (Sec. 4.1).
                in_block = torch.zeros_like(x, dtype=torch.bool)
                in_block[:, block_start:block_end] = True
                agrees = in_block & (x != mask_token_id) & (top1 == x)
                consistency = torch.where(agrees, consistency + 1, torch.zeros_like(consistency))

                entropy = prediction_entropy(logits)
                promoted = agrees & (consistency >= consistency_k)
                for row in range(batch_size):
                    positions = promoted[row].nonzero(as_tuple=True)[0].tolist()
                    if positions:
                        atc.add(row, positions)
                    elif not atc.indices(row) and agrees[row].any():
                        # Cold start: keep the cache non-empty (Appendix A.1).
                        ranked = torch.where(
                            agrees[row], entropy[row], torch.full_like(entropy[row], float("inf"))
                        )
                        atc.add(row, [ranked.argmin().item()])
                previous_entropy = entropy

                x = generation_tokens_hook_func(step, x, logits)
                if histories is not None:
                    histories.append(x.clone())
                step += 1

            # Budget exhausted with masks left: fill them greedily so decoding ends.
            remaining = torch.zeros_like(x, dtype=torch.bool)
            remaining[:, block_start:block_end] = x[:, block_start:block_end] == mask_token_id
            if remaining.any():
                logits = self._shifted_logits(attention_mask, tok_idx, x=x)
                self.asrd_forward_passes += 1
                logits[..., mask_token_id] = torch.finfo(logits.dtype).min
                x = torch.where(remaining, logits.argmax(dim=-1), x)

        if return_dict_in_generate:
            return DreamModelOutput(sequences=x, history=histories)
        return x

    # ----------------------------------------------------------------------- #
    # Baseline sampler (Dream's original fixed-schedule decoding)
    # ----------------------------------------------------------------------- #
    def _sample_baseline(
        self,
        input_ids: torch.LongTensor,
        attention_mask: Optional[torch.LongTensor],
        generation_config: DreamGenerationConfig,
        generation_tokens_hook_func,
        generation_logits_hook_func
    ) -> Union[DreamModelOutput, torch.LongTensor]:
        output_history = generation_config.output_history
        return_dict_in_generate = generation_config.return_dict_in_generate
        max_length = generation_config.max_length
        mask_token_id = generation_config.mask_token_id
        steps = generation_config.steps
        eps = generation_config.eps
        alg = generation_config.alg
        alg_temp = generation_config.alg_temp
        temperature = generation_config.temperature
        top_p = generation_config.top_p
        top_k = generation_config.top_k

        histories = [] if (return_dict_in_generate and output_history) else None
        x = F.pad(input_ids, (0, max_length - input_ids.shape[1]), value=mask_token_id)

        attention_mask, tok_idx = self._prepare_attention(x, attention_mask, max_length)
        timesteps = torch.linspace(1, eps, steps + 1, device=x.device)

        x = generation_tokens_hook_func(None, x, None)
        self.asrd_forward_passes = 0
        for i in range(steps):
            mask_index = (x == mask_token_id)
            logits = self._shifted_logits(attention_mask, tok_idx, x=x)
            self.asrd_forward_passes += 1
            logits = generation_logits_hook_func(i, x, logits)

            mask_logits = logits[mask_index]
            t = timesteps[i]
            s = timesteps[i + 1]

            if alg == 'origin':
                p_transfer = 1 - s / t if i < steps - 1 else 1
                x0 = torch.zeros_like(x[mask_index], device=self.device, dtype=torch.long) + mask_token_id
                transfer_index_t_s = torch.rand(*x0.shape, device=self.device) < p_transfer
                _, x0[transfer_index_t_s] = sample_tokens(
                    mask_logits[transfer_index_t_s], temperature=temperature, top_p=top_p, top_k=top_k
                )
                x[mask_index] = x0.clone()
            else:
                if alg == 'maskgit_plus':
                    confidence, x0 = sample_tokens(mask_logits, temperature=temperature, top_p=top_p, top_k=top_k)
                elif alg == 'topk_margin':
                    confidence, x0 = sample_tokens(
                        mask_logits, temperature=temperature, top_p=top_p, top_k=top_k, margin_confidence=True
                    )
                elif alg == 'entropy':
                    confidence, x0 = sample_tokens(
                        mask_logits, temperature, top_p=top_p, top_k=top_k, neg_entropy=True
                    )
                else:
                    raise RuntimeError(f"Unknown alg: {alg}")

                num_mask_token = mask_index.sum() / mask_index.shape[0]
                number_transfer_tokens = int(num_mask_token * (1 - s / t)) if i < steps - 1 else int(num_mask_token)
                full_confidence = torch.full_like(x, -torch.inf, device=self.device, dtype=logits.dtype)
                full_confidence[mask_index] = confidence
                if number_transfer_tokens > 0:
                    if alg_temp is None or alg_temp == 0:
                        _, transfer_index = torch.topk(full_confidence, number_transfer_tokens)
                    else:
                        full_confidence = full_confidence / alg_temp
                        full_confidence = F.softmax(full_confidence, dim=-1)
                        transfer_index = torch.multinomial(full_confidence, num_samples=number_transfer_tokens)
                    x_ = torch.zeros_like(x, device=self.device, dtype=torch.long) + mask_token_id
                    x_[mask_index] = x0.clone()
                    row_indices = torch.arange(x.size(0), device=self.device).unsqueeze(1).expand_as(transfer_index)
                    x[row_indices, transfer_index] = x_[row_indices, transfer_index]

            x = generation_tokens_hook_func(i, x, logits)
            if histories is not None:
                histories.append(x.clone())

        if return_dict_in_generate:
            return DreamModelOutput(sequences=x, history=histories)
        return x
