# Submission

## Track

- Track: `ft-hf`
- Model: `Qwen/Qwen4-35B-A3B`
- Category (optimization tracks): n/a (post-training track)
- Reference row (optimization tracks): n/a (post-training track)
- Best-use tracks: `modal`
- Team lead: `@arpagon`
- Branch of the public fork that holds the final code: `work`

## What changed and why

Autoregressive VLMs struggle on real-time video event localization: base `Qwen/Qwen4-35B-A3B` either over-abstains in no-think mode (`0.0656` F1@0.5) or spends `37,144 ms` per clip in thinking mode while still scoring `0.0` F1@0.5. We post-trained `Qwen/Qwen4-35B-A3B` (`849378c8db0d4537b7c6731738147378729d8920`) natively inside Halo into a calibrated **System One video temporal event decision model** that predicts event presence `p(present)` and ordered intervals `[[start, end), ...]` in **one forward pass (`0` decoding tokens)**. We added `HaloTemporalDecisionTrainer` (`halo/trainers/temporal_decision.py`), `TemporalDecisionTrainingConfig` (`halo/configs/temporal_decision.py`), CLI entrypoint (`scripts/training/temporal_decision.py`), and recipe (`examples/sft/qwen4/qwen4-35b-a3b-1gpu-temporal-s1.yaml`), running cleanly on Halo 1.3.1's native `Qwen4VLProcessor` (`halo/models/upstream/qwen4_processor.py`) inside the unmodified `public.ecr.aws/whitecircle/halo:blackwell-1.3.1` judge image with zero extra installs. The trainer jointly optimizes language-only PEFT LoRA (`r=16` on QSA + GatedDeltaNet; vision tower, router, MoE experts, and PLE frozen) and a 14.7M-parameter multi-layer `TemporalDecisionHead` (layers 23/31/39, collapsing `hc_count=4` hyper-connection streams), regularized every 4 micro-steps by a representation self-anchor to the adapter-disabled base and calibrated post-hoc on validation.

## Result

Headline result (token-free 3-seed Hub reload inside unmodified `public.ecr.aws/whitecircle/halo:blackwell-1.3.1` on 1x NVIDIA `B200`, `Qwen/Qwen4-35B-A3B`, bf16 + SDPA, 1.0 fps / max 32 frames / max side 280 px, batch size 1, seeds `42, 43, 44`, repeats `3`): **Event micro F1@0.5 on sealed OOD TVGBench matched-60 improves from `0.0656` (Base No-Think) to `0.5849` (`8.9x`)**, full sealed-288 reaches **`0.5012` F1@0.5** (`std = 0.0000`), and Halo's 40-item General Check improves from `0.925` (`37/40`) to `0.95` (`38/40`, `+0.025`).

- TVGBench sealed matched-60 Event F1@0.5 (Halo 1.3.1 token-free Hub reload): `0.0656` → `0.5849` (`8.9x`)
- TVGBench sealed matched-60 Event F1@0.3 (Halo 1.3.1 token-free Hub reload): `0.0656` → `0.6604`
- TVGBench sealed matched-60 Event F1@0.7 (Halo 1.3.1 token-free Hub reload): `0.0` → `0.4528`
- TVGBench sealed matched-60 Presence Brier (lower=better, Halo 1.3.1 Hub reload): `0.6333` → `0.1219`
- TVGBench sealed matched-60 Latency p50 ms (lower=better, Halo 1.3.1 Hub reload): `320.75` → `218.6`
- TVGBench sealed matched-60 Absent Accuracy (base degenerately over-abstains): `1.0` → `0.85`
- TVGBench sealed full-288 Event F1@0.5 (Arm 3 frozen head vs Arm 4 Halo 1.3.1 3-seed Hub reload): `0.3013` → `0.5012` (`std = 0.0000`)
- TVGBench sealed full-288 Event F1@0.5 (Arm 3 frozen head vs Arm 4 in-training): `0.3013` → `0.489`
- TVGBench sealed matched-60 Event F1@0.5 / Brier / Warm GPU p50 ms (in-training Arm 4): `0.0645` → `0.5333`, `0.6167` → `0.1231`, `364.41` → `177.28`
- TVGBench sealed matched-18 vs Base Thinking (`max_new_tokens=768`): Event F1@0.5 `0.0` → `0.5`, Latency p50 `37144.17` ms → `175.55` ms
- QVHighlights-val unedited zero-shot matched-40 vs Base No-Think: Event F1@0.5 `0.1443` → `0.2476`, Presence Brier `0.375` → `0.0297`
- Halo 40-item General Check accuracy (Halo 1.3.1 Base vs Tuned): `0.925` (`37/40`) → `0.95` (`38/40`)

Artifacts: Writeup Space (`https://huggingface.co/spaces/arpagon/qwen4-temporal-s1`), Live Gradio 7 WebRTC Demo on Modal 1xB200 (`https://huggingface.co/spaces/arpagon/qwen4-temporal-s1-live`), Model (`https://huggingface.co/arpagon/qwen4-35b-a3b-temporal-s1`), Dataset (`https://huggingface.co/datasets/arpagon/halo-temporal-s1-dataset`), X post (`https://x.com/arpagon/status/2131114874054770949`), Trajectories (`competition/trajectories.tar.gz`).

## How to reproduce

```bash
python3 competition/temporal_s1/eval_temporal_s1.py --mode compare --checkpoint arpagon/qwen4-35b-a3b-temporal-s1 --dataset-repo arpagon/halo-temporal-s1-dataset --split test --frames-root /tmp/temporal_s1_frames --seeds 42,43,44 --base-max-examples 60 --run-general-check --output-json /tmp/eval_temporal_s1_report.json
```

Requires `1` NVIDIA `B200` GPU inside the unmodified official `public.ecr.aws/whitecircle/halo:blackwell-1.3.1` image (zero `pip`/`apt` installs, no `HF_TOKEN`; automatically downloads the 48.2 MB Apache-2.0 pre-extracted test frames tar from `arpagon/halo-temporal-s1-dataset`, zero `ffmpeg` required) and takes `12` minutes (`706.0 s` measured in `competition/temporal_s1/judge_eval_3seed_report.json`). Full Arm 4 post-training via `scripts/training/temporal_decision.py` (or `modal run competition/temporal_s1/modal_train_arm4.py`) takes ~43 minutes on 1x `B200`.

## What it builds on

- White Circle Halo (`https://github.com/whitecircle/halo`, Halo 1.3.1, `base_commit` `b9da225f323f6deb8153d9db6b7fc401abca8b73`)
- `Qwen/Qwen4-35B-A3B` (`https://huggingface.co/Qwen/Qwen4-35B-A3B`, rev `849378c8db0d4537b7c6731738147378729d8920`, Apache-2.0)
- `Boshenxx/TimeR1-Dataset` & `xiaomi-research/Time-R1` annotations (`https://huggingface.co/datasets/Boshenxx/TimeR1-Dataset`, Apache-2.0)
- `HuggingFaceH4/ultrachat_200k` (`https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k`, MIT, general-capability anchor)
- `jwnt4/qvhighlights-val` (`https://huggingface.co/datasets/jwnt4/qvhighlights-val`, CC-BY-NC-SA 4.0, eval-only zero-shot validation, not redistributed)
- Gradio 7 native WebRTC PR `#13965` (`https://github.com/gradio-app/gradio/pull/13965`, Apache-2.0)

## Limits

Uniform 1.0 fps sampling (max 32 frames, max side 280 px) limits precision on videos longer than ~60 s and sub-second micro-actions. Single-forward-pass decoding removes multi-step chain-of-thought reasoning in exchange for ~176–218 ms calibrated outputs. Training uses 2,660 TimeRFT rows, leaving clear headroom on unedited multi-span datasets (`0.2476` F1@0.5 zero-shot on QVHighlights-val). Loading `qwen4_moe` requires `transformers >= 5.26.0`, and scale-to-zero Modal B200 serving has a ~45–70 s cold start.

## Acknowledgment

- Rules read and accepted by: @arpagon, 2026-12-13
