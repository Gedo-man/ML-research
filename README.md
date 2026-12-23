# ML-research

**Live website:** https://gedo-man.github.io/ML-research/

Three machine-learning experiments:

1. IMDB sentiment classification with an EmbeddingBag MLP.
2. CNN/DailyMail summarization with a reward model, PPO, and DPO.
3. Bayesian regression that predicts a diabetes score with a range, tested on held-out patients.

The first two started as class work. Their original notebooks are unchanged in [`legacy/`](legacy/README.md). The runnable implementation is the Python package under `src/`.

For the first two, the website shows the results saved in the notebooks, and says which parts were not finished. Its files are in [`docs/`](docs/). The package has not been used to measure those results again. The diabetes results come from the package, in this repository.

## Layout

```
legacy/                      original notebooks, unchanged
docs/                        project website and the notebook results it shows
src/imdb_sentiment/          IMDB MLP data, model, train, eval
src/news_summarization/      summarization data, reward model, PPO, DPO
src/diabetes_regression/     diabetes data, PyMC model, checks on held-out patients
scripts/                     command-line entry points
configs/                     experiment defaults
tests/                       unit tests that do not download large models
```

To see the website locally, run `python3 -m http.server -d docs` and open http://localhost:8000. A push to `main` that changes `docs/` publishes it.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -U pip setuptools wheel
pip install -e ".[dev]"
```

The diabetes experiment runs on a CPU. A GPU is optional for the IMDB experiment and strongly recommended for summarization. The summarization scripts download Hugging Face models and datasets on first run. They do not use the Kaggle CNN/DailyMail dump from the legacy notebook; they load `cnn_dailymail` 3.0.0 from Hugging Face.

The original preference dataset `openai/summarize_from_feedback` is a dataset script and does not load on current `datasets` releases. Training uses the parquet conversion `HuggingFaceH4/summarize-from-feedback`, which contains the same comparison rows under renamed fields.

NLTK METEOR needs tokenizer data the first time metrics run:

```bash
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab'); nltk.download('wordnet'); nltk.download('omw-1.4')"
```

## Run

Unit tests:

```bash
pytest -q
```

IMDB MLP, three hidden-size configs:

```bash
python scripts/run_imdb_sentiment.py --config configs/imdb_sentiment.yaml
```

Diabetes regression, about a minute on a CPU, writes its results to `docs/data/`:

```bash
python scripts/run_diabetes_regression.py --config configs/diabetes_regression.yaml
```

Summarization baselines:

```bash
python scripts/eval_summarization_baselines.py --config configs/news_summarization.yaml
```

Reward model, DPO, and PPO:

```bash
python scripts/train_reward_model.py --config configs/news_summarization.yaml
python scripts/train_dpo.py --config configs/news_summarization.yaml
python scripts/train_ppo.py --config configs/news_summarization.yaml --reward-source huggingface
python scripts/eval_summarizer.py --checkpoint checkpoints/news_summarization/dpo_t5
```

`--limit` on the summarization scripts overrides the example counts in the YAML. Checkpoints and script outputs go to `checkpoints/` and `outputs/`, which are gitignored.

## Limits

- The legacy notebooks are not executed by this package.
- The IMDB rebuild keeps the original bag-of-words setup. It trains with SGD and evaluates mistakes on the trained weights. The original notebook scored mistakes with freshly initialized models.
- Summarization PPO and DPO are implemented for T5 here. Current TRL `DPOTrainer` is causal-LM only, so this repo uses an encoder-decoder DPO loss instead of that trainer.
- PPO is a compact sequence-level loop, not the removed TRL `PPOTrainer` API from the notebook stub.
- Default summarization runs use small example caps so a laptop GPU can start a job. Those caps are not a full CNN/DailyMail or preference-data experiment.
- No license file is included.
