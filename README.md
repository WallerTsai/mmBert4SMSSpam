This project fine-tunes mmBERT for Chinese SMS spam detection.

**Task:** Binary classification

## Fine-Tuning Methods

| Method | Trainable Parameters |
| --- | --- |
| Head-only | Classification head |
| LoRA | LoRA adapters and classification head |
| Full fine-tuning | All model parameters |

## Pretrained Models

- [jhu-clsp/mmBERT-small](https://huggingface.co/jhu-clsp/mmBERT-small)
- [jhu-clsp/mmBERT-base](https://huggingface.co/jhu-clsp/mmBERT-base)

## Datasets

- [1912-LJP/CCS-dataset](https://github.com/1912-LJP/CCS-dataset) — Third-party copy.
- [unreadlogs/Spam-Ham-OpenShield](https://huggingface.co/datasets/unreadlogs/Spam-Ham-OpenShield) — Chinese subset, [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
