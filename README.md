# AuraESG Reference Implementation

## Environment

Install the required dependencies before running the pipeline:

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

The code defaults to `microsoft/DialoGPT-small` and will run on CPU or GPU. If `sentence-transformers` is unavailable, the knowledge-graph module falls back to a deterministic hashing encoder, but the full paper-aligned setup should use the package listed in `requirements.txt`.

## Training

```bash
python main.py --mode train --quick-test
python main.py --mode train --sample-size 500
```

## Inference

```bash
python main.py --mode inference --text "The company reduced emissions by 25% through renewable energy adoption."
```

## Notes

- The released code implements a four-stage pipeline: data preparation and knowledge graph construction, supervised ESG-dimension training, causal contrastive learning, DPO preference alignment, and hybrid inference deployment.
- All outputs, checkpoints, and logs are written under `AuraEEG/outputs` and `AuraEEG/models` by default.
