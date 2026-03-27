# AI Mathematical Olympiad - Progress Prize 3

This repository contains inference notebooks and GRPO training code for the Kaggle competition [AI Mathematical Olympiad - Progress Prize 3](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3).

## Inference

Kaggle inference notebooks are stored in [kaggle_notebooks](/Users/taido/Desktop/Tai/AIMO3/kaggle_notebooks):

- [aimo-3-gpt-oss-120b-with-tools-and-revision.ipynb](/Users/taido/Desktop/Tai/AIMO3/kaggle_notebooks/aimo-3-gpt-oss-120b-with-tools-and-revision.ipynb): tool-using GPT-OSS 120B solver with revised weighted-vote answer selection.
- [aimo-3-gpt-oss-120b-with-tools-genselect.ipynb](/Users/taido/Desktop/Tai/AIMO3/kaggle_notebooks/aimo-3-gpt-oss-120b-with-tools-genselect.ipynb): tool-using GPT-OSS 120B solver with GenSelect-style judging over shortlisted answers.

## Training

GRPO training code is stored in [GRPO/lora_grpo](/Users/taido/Desktop/Tai/AIMO3/GRPO/lora_grpo).

The fine-tuned model is trained to call Python tools during mathematical problem solving.

- [train_custom_grpo.py](/Users/taido/Desktop/Tai/AIMO3/GRPO/lora_grpo/train_custom_grpo.py): main training entrypoint.
- [custom_grpo.yaml](/Users/taido/Desktop/Tai/AIMO3/GRPO/lora_grpo/custom_grpo.yaml): default training configuration.
- The remaining files in this folder implement the standalone LoRA GRPO runtime, rollout environment, sandbox execution, and checkpointing utilities.
