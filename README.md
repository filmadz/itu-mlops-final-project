# Vial Classifier: MLOps Final Project (ITU BDS Autumn 2026)

A binary image classifier that detects **defective pharmaceutical vials** (`0` = clean, `1` = defective), turned from two Jupyter notebooks into a tested Python package with an automated pipeline.

The pipeline trains the model, validates it, packages it as a Docker image and deploys it as a web service on Azure Container Apps. Every step runs in containers through **Dagger** (Go) and is orchestrated by **GitHub Actions**.

```
notebooks/  ──refactor──▶  src/vial_classifier/  ──Dagger (Go)──▶  model.pkl + Docker image  ──▶  Azure Container Apps
                                                        ▲
                                              GitHub Actions (ci.yml)
```

---

## Project structure

```
itu-mlops-final-project/
├── README.md
├── pyproject.toml              # package metadata and all dependencies
├── .python-version             # Python 3.13
├── Dockerfile                  # serving image (FastAPI + MLflow scoring server, port 5001)
├── dagger.json                 # Dagger module config (engine v0.19.11)
├── az_setup.md                 # step-by-step Azure Container Apps setup
│
├── .github/workflows/
│   └── ci.yml                  # test → train → validate → publish → deploy
│
├── dagger/                     # Dagger module, written in Go
│   └── main.go                 # Test, Train, Release, Image, Publish
│
├── src/vial_classifier/        # the refactored notebook code
│   ├── config.py               # all settings and paths in one place
│   ├── data.py                 # DVC pull, image download, loading, splitting, dataloaders
│   ├── features.py             # transforms, class names, image statistics
│   ├── model.py                # SimpleCNN + SimpleLoggingWrapper (MLflow pyfunc)
│   ├── train.py                # training loop and the full training job
│   ├── evaluate.py             # metrics and threshold tuning
│   ├── drift.py                # drift baseline and KS-test drift detection
│   ├── registry.py             # MLflow registry: promote, export, export-pkl
│   └── serve.py                # FastAPI service: /health, /invocations, /drift, /version
│
├── tests/                      # pytest unit tests (features, model, training,
│                               # evaluation, drift, /health, /invocations, /version)
│
├── data/                       # DVC pointer files only, no raw data in Git
├── .dvc/                       # DVC config and cache of the metadata files
├── infra/
│   ├── azure/app.yaml          # Azure Container Apps spec (current deployment target)
│   └── digitalocean/app.yaml   # original DigitalOcean spec (replaced by Azure)
├── notebooks/                  # the original notebooks, kept for reference
└── docs/                       # architecture diagram, dataset description, assignment
```

Generated files (`artifacts/`, `models/`, `mlflow-state/`, downloaded images) are **never committed**. Data is versioned with DVC, and the model is produced by the pipeline.

---

## How it works

**Data.** `data/images/metadata.csv.dvc` and `data/test/metadata.csv.dvc` are DVC pointers. `dvc pull` restores the metadata files, and the training job then downloads the ~730 training images and 10 test images from a public object store.

**Training** (`python -m vial_classifier.train`):
1. pull the data and split it 70/15/15 (stratified),
2. train a small CNN on 64×64 images with augmentation and class weighting,
3. tune the decision threshold on the validation set,
4. evaluate on the held-out test set,
5. compute drift baseline statistics,
6. log everything to a local MLflow database and register the model (`cnn_model`, Staging).

**Registry** (`python -m vial_classifier.registry <command>`):
- `promote`: picks the best run and promotes it to Production if it beats the current one,
- `export`: copies the Production model to `models/model/` (MLflow format, used for serving),
- `export-pkl`: writes `models/model.pkl`, a self-contained cloudpickle file (code included) for the course validator.

**Serving** (`python -m vial_classifier.serve`): a FastAPI app on port **5001** in front of the MLflow scoring server (internal port 5002).

| Endpoint | Description |
|---|---|
| `GET /health` | `{"status": "ok"}` once the model is loaded |
| `POST /invocations` | prediction. Accepts a raw image (`Content-Type: image/jpeg` or `application/octet-stream`) or JSON `{"instances": ["<base64 image>"]}`. Returns `predictions` and `confidences` |
| `GET /drift?days=7` | drift report over logged requests (KS tests on confidences and class distribution) |
| `GET /version` | model version and training timestamp |

Every prediction is logged, and `/drift` compares recent traffic against the baseline computed at training time.

---

## How to run with Dagger (recommended)

Requirements: Docker and the Dagger CLI **v0.19.11**. Every function runs in a clean `python:3.13-slim` container with CPU-only PyTorch, so results don't depend on your machine.

```bash
dagger functions                                   # list the pipeline functions

dagger call test                                   # run pytest in a container
dagger call train export --path ./models           # train → models/model/ + models/model.pkl
dagger call release export --path ./release        # models/ + drift baseline, for the image
dagger call image --release ./release              # build the serving image
dagger call publish --release ./release \
    --address ghcr.io/<owner>/model-serve:<tag> \
    --username <github-user> --password env:GHCR_TOKEN   # build and push to GHCR
```

`train` and `release` accept `--epochs N` (default 20).

---

## How to run without Dagger (plain Python, for development)
Useful for quick experiments and debugging: no Docker needed, but your
own Python environment has to match (Python 3.13, `pip install -e ".[dev]"`).

```bash
# 1. Install the package and dev tools
pip install -e ".[dev]"

# 2. Get the data pointers (training downloads the images itself)
dvc pull

# 3. Run the tests
pytest

# 4. Train, promote and export the model
python -m vial_classifier.train
python -m vial_classifier.registry promote
python -m vial_classifier.registry export
python -m vial_classifier.registry export-pkl

# 5. Serve the model
python -m vial_classifier.serve
```

Then, in another terminal:

```bash
curl http://localhost:5001/health
curl -X POST http://localhost:5001/invocations \
     -H "Content-Type: image/jpeg" \
     --data-binary @data/test/Clean_151_TLC00-20240326150919-041901.jpg
curl http://localhost:5001/drift
```

Set `VIAL_NUM_EPOCHS` (for example to `1`) for a quick smoke run of the training.

---

## How the model artifact is generated (GitHub Actions)

`.github/workflows/ci.yml` runs the Dagger functions on GitHub's runners:

| Job | When | What it does |
|---|---|---|
| `test` | every PR and push to `main` | `dagger call test` |
| `train` | push to `main` or manual run, after `test` passes | `dagger call release` → uploads **`model.pkl`** as the artifact `model` → runs the course **model validator** |
| `publish` | `main` only, if the repo variable `PUBLISH_IMAGE=true` | `dagger call publish` → pushes `ghcr.io/<owner>/model-serve:<sha>` and `:latest` → rolls out on Azure if the `AZURE_CREDENTIALS` secret is set |

The trained model is available for download under **Actions → latest run on `main` → Artifacts → `model`**.

The validator ([`itu-sdse-project-model-validator`](https://github.com/lasselundstenjensen/itu-sdse-project-model-validator)) loads `model.pkl` without our repository code, predicts two fixture images (one clean, one defective) and fails the job if either is wrong.

---

## Deployment (Azure Container Apps)

The serving image is pulled from GHCR and run by Azure Container Apps (spec: `infra/azure/app.yaml`). One-time setup (Azure CLI login, resource group, Container Apps environment, first `az containerapp create`) is described in [`az_setup.md`](az_setup.md). After that, every push to `main` that passes the pipeline rolls out the new image automatically through the `publish` job.

The GHCR package `model-serve` must be **public**, so Azure can pull it without credentials.

---

## Model notes

The CNN inherited from the notebook collapsed to the majority class ("defective", 79% of the data). Early stopping gave up after 3 epochs, before the model started learning. Tuning three training settings fixed this:

| | Original | Tuned |
|---|---|---|
| Settings | 5 epochs, lr 0.0003, early-stop patience 2 | 20 epochs, lr 0.001, patience 10 |
| Test confusion matrix `[[TN, FP], [FN, TP]]` | `[[0, 24], [0, 88]]` | `[[23, 1], [0, 88]]` |
| Macro F1 | 0.44 | 0.99 |

Caveats: the test set is small (112 images, 24 clean), and the dataset may contain several photos of the same vial, so the scores are likely somewhat optimistic.

---

## Development workflow

- Work on a short-lived branch per task, and merge into `main` only through pull requests with review.
- Semantic commit messages (`feat:`, `fix:`, `test:`, `docs:`, `ci:`, `chore:`, `build:`).
- CI must pass before merging.
