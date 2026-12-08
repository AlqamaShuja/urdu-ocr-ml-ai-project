"""Model B: the vision-language model, on the printed manifests.

Modules:

- ``data``      manifests -> records, and the line-image loading convention
- ``generate``  model/processor loading, greedy generation, output cleaning
- ``finetune``  QLoRA training (Colab GPU only; never runs locally)
- ``evaluate``  generation over a split + the SHARED metrics from src/evaluation

`data` and the output-cleaning rule import nothing heavy, so they work in the
local CPU-only environment. Everything that needs transformers/peft/bitsandbytes
imports them lazily and is meant for Colab - see notebooks/03_colab_vlm_printed.ipynb.
"""
