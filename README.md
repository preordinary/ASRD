# ASRD

Official code for **"Follow the Latent Roadmap: Navigating Revocable Decoding for
Diffusion LLMs with Anchor Tokens"** ([arXiv:2606.16847](https://arxiv.org/abs/2606.16847)).

ASRD (**A**nchor **S**upervised **R**evocable **D**ecoding) is a *training-free*
decoding procedure for masked diffusion LLMs.  Existing revocable decoders verify
and generate inside a single *mixed-quality context*, which causes **error
propagation** (fresh tokens absorb noise from unreliable neighbours) and **local
error reinforcement** (errors prop each other up and evade detection).  ASRD
splits that context into trusted **anchors** and uncertain **candidates**, and
uses the anchors to supervise both halves of the step — entirely in the embedding
space, so FlashAttention still applies.

## Method

| Component | Where | What it does |
|---|---|---|
| **Anchor Tokens Cache (ATC)** | §4.1 | A fixed-size FIFO of positions whose top-1 prediction stayed identical for `k` consecutive steps after being committed. |
| **Anchor-Guided Generation** | §4.2 | Replaces each `[MASK]` embedding with an entropy-weighted blend toward the anchor centroid: `e = (1-γ)·e_mask + γ·c̄`, `γ = α·Ē`. Mitigates error propagation. |
| **Anchor-Perturbed Verification** | §4.3 | Adds an orthogonal anchor-derived probe to committed-but-pending embeddings, `e ← e + β·d`, and remasks those whose top-1 flips. Breaks local error reinforcement. |

Generation and verification share **one** forward pass per step, so the step count
drops well below the sequence length — hence the wall-clock speedups of 2.5×–7.2×.

## Code structure

Four self-contained sub-projects, mirroring the paper's experiments:

| Folder | Models | Paper |
|---|---|---|
| `lladainstruct_1p5/` | LLaDA-8B-Instruct, LLaDA-1.5-8B | Table 1, Table 6 |
| `lladabase/` | LLaDA-8B-Base | Table 6 |
| `dreaminstruct/` | Dream-7B-Instruct | Table 1 |
| `dreambase/` | Dream-Base-7B | Table 6 |

The decoding algorithm itself lives in a single module that is kept **identical**
across all four sub-projects:

```
lladainstruct_1p5/eval/models/asrd_decoding.py   <- reference copy
lladabase/eval/generate_asrd.py
dream{base,instruct}/need2copy/asrd_decoding.py
```

Dream additionally needs `need2copy/generation_utils_asrd.py`, which reuses those
helpers and adds the Dream-specific loop (logits are shifted by one position and
the forward pass takes `position_ids`).

## Running

### LLaDA (`lladainstruct_1p5`, `lladabase`)

```bash
cd lladainstruct_1p5/eval    # or lladabase/eval
# edit MODEL_PATH / BASE_OUTPUT_PATH at the top of eval.sh
bash eval.sh
```

### Dream (`dreaminstruct`, `dreambase`)

```bash
# 1. install the decoder into the checkpoint
cp dreaminstruct/need2copy/{modeling_dream.py,generation_utils_asrd.py,asrd_decoding.py} \
   /path/to/Dream-v0-Instruct-7B/
# 2. run
cd dreaminstruct/eval        # or dreambase/eval
# edit `model` at the top of eval.sh
bash eval.sh
```

## Hyper-parameters

All of them are passed through `--gen_kwargs` (LLaDA-Instruct) or `--model_args`
(everything else) — there are no environment variables to set.

| Name | Meaning | Paper range (App. A.1) | Default here |
|---|---|---|---|
| `threshold` | τ, unmasking threshold | `{0.6, 0.7, 0.8}` | `0.7` |
| `atc_size` | m, ATC capacity | `{12, 16, 20}` | `16` |
| `alpha` | α, mask-side guidance strength | `[0.05, 0.2]` | `0.1` |
| `beta` | β, pending-side probe strength | `[0.1, 0.4]` | `0.2` |
| `consistency_k` | k, temporal-consistency window | `2` | `2` |
| `block_length` | semi-AR block size | `32` (instruct); full sequence (base) | `32` / unset |
| `decoding` | `asrd` or `baseline` | — | `asrd` |

Temperature is `0` throughout for reproducibility.  The defaults above are the
mid-points of the published ranges; the per-benchmark values used in the paper may
differ.

## Baselines

The paper also compares against WINO ([arXiv:2507.18578](https://arxiv.org/abs/2507.18578))
and Saber ([arXiv:2510.18165](https://arxiv.org/abs/2510.18165)).  Those are not
redistributed here; use their official repositories and the same decoding
configuration (block size 32, τ, `temperature=0`) for a like-for-like comparison.

## Citation

```bibtex
@article{yao2026asrd,
  title   = {Follow the Latent Roadmap: Navigating Revocable Decoding for Diffusion LLMs with Anchor Tokens},
  author  = {Yao, Yizhen and Zhu, Qinglin and Zhao, Runcong and Dai, Xiangxiang and Xiang, Yanzheng and He, Yulan and Gui, Lin},
  journal = {arXiv preprint arXiv:2606.16847},
  year    = {2026}
}
```
