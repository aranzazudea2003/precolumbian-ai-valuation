# Can an AI Price a Looted Inca Treasure?

**Machine-learning valuation of pre-Columbian antiquities at auction**
AI for Finance capstone (MiF AG-2), Type B replication of Aubry, Kräussl, Manso & Spaenjers (2023),
*Biased Auctioneers*, Journal of Finance 78(2).

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aranzazudea2003/precolumbian-ai-valuation/blob/main/capstone.ipynb)

## Question

Can a model that sees only a lot's photograph and catalogue text value pre-Columbian antiquities as well as
the auction house, and are the auction house's estimates predictably biased, as Aubry et al. find for paintings?

## Data

`data/woolley_precolumbian_2017_2023.csv`: 335 pre-Columbian lots from five Woolley & Wallis sales
(March 2017 – September 2023): estimates, hammer prices (GBP, without buyer's premium), catalogue
description, provenance and photo URL. Collected from the public lot pages with a script run in an ordinary
browser session, one page every 1.5 seconds. Photos are not redistributed; the notebook
downloads them from the public URLs, or uses the cached CLIP embeddings in `data/clip_embeddings.npy`.
The data are used for non-commercial academic research only.

## How to reproduce

1. Open `capstone.ipynb` in Google Colab (badge above) and choose *Runtime → Run all*.
2. No Google Drive, GPU or API key is needed. Runtime is about 5–10 minutes on a free CPU.
3. Tables and figures are written to `outputs/`.

Locally: `pip install -r requirements.txt`, then run the notebook from the repository folder.

Settings at the top of the notebook:

| Setting | Meaning |
| --- | --- |
| `CLEAN_SAMPLE = True` (default) | Sample used in the manuscript: drops 13 non-pre-Columbian lots, ignores collectors' lifespans and "cf." references when dating provenance |
| `CLEAN_SAMPLE = False` | Raw 335-lot sample before these fixes, for comparison |

## Method in one paragraph

Text features (culture, material, size, number of pieces, provenance flags) are extracted with transparent
regular expressions. Each photo becomes a 512-number CLIP embedding (transfer learning), compressed to 20
components by a PCA fitted on training lots only. Models (ridge hedonic regression, LightGBM, MLP, and
LightGBM with the estimate as input) are trained on the 2017–2022 sales, tuned with expanding-window
cross-validation inside the training period, and tested on the 2023 sales. Evaluation: out-of-sample MAE
with bootstrap intervals (H1), price-to-estimate by quintile of the model–estimate gap (H2), an art-backed
lending simulation and a bidding signal, and a provenance regression with sale fixed effects (H3).

## Repository

```
capstone.ipynb                     the whole analysis, from raw data to every table and figure
data/woolley_precolumbian_2017_2023.csv
data/clip_embeddings.npy           cached CLIP embeddings (optional; recomputed if missing)
outputs/                           tables and figures of the manuscript
requirements.txt
```

## Use of generative AI

Claude (Anthropic) helped write and debug the collection script and the notebook and draft parts of the
manuscript; all code was run, checked and interpreted by the author.
