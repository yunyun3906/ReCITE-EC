# ReCITE-EC

ReCITE-EC ranks three-level Enzyme Commission (EC3) classes for a chemical reaction. Each prediction includes the reference reaction that supports it and the contribution of a linear classifier. Inference runs locally on a CPU, using a reaction SMILES string as input.

## Quick start

Use 64-bit CPython 3.12. From the repository root, create a virtual environment with `python -m venv .venv`. Activate it with `source .venv/bin/activate` on Linux or `.\.venv\Scripts\Activate.ps1` in Windows PowerShell.

```sh
python -m pip install .
```

**Pretrained model.** Zenodo has reserved DOI `10.5281/zenodo.25183218` for the pretrained model and reaction template database. The archive is not yet publicly available.

If you have an authorized copy of `recite-ec-model-v1.0.2.zip`, place it in an `assets` directory next to the repository. The setup command verifies the [archive checksum](src/recite_ec/assets.json) and extracts the files to `data/models/integrated`. See [model files and provenance](docs/DATA.md) for details.

Without the archive, you can [train a model](#train-a-model) from your own labelled reactions.

```sh
recite-ec setup ../assets/recite-ec-model-v1.0.2.zip
recite-ec predict --reaction "CCO>>CC=O" --top-k 3
```

The first result for this short example is `1.1.2` with a support value of `0.550212` and a ranking score of `0.534875`. The example illustrates the output format. A reaction with omitted co-reactants may yield a different ranking.

## Input

Write the reaction as `reactants>>products` and separate molecules on each side with a dot. Include known reacting species on their respective sides. ReCITE-EC does not infer missing cofactors. For three-field input such as `reactants>agents>products`, it ignores the middle field.

### Batch predictions

Supply a UTF-8 CSV with a `smiles` column and an optional `id`. See [examples/reactions.csv](examples/reactions.csv).

```sh
recite-ec predict --input examples/reactions.csv --output results/hits.csv
```

The command loads the model once and writes one row per candidate. Failed inputs remain in the output with a status. A partially failed batch returns exit code 2. Choose a new output path for each run.

### Python API

```python
from recite_ec import Predictor

model = Predictor("data/models/integrated")
for hit in model.predict("CCO>>CC=O", top_k=3):
    print(hit["rank"], hit["ec3"], hit["score"], hit["reference_smiles"])
```

## Reading the output

ReCITE-EC retrieves reference reactions, compares eight chemical descriptors and selects the best supporting annotation for each EC3 class. A linear support vector machine adjusts the order of the candidates.

| Field | Interpretation |
| --- | --- |
| `rank`, `ec3` | Position starting at 1 and the three-level EC class. Choose up to ten classes. |
| `support_label` | Original label on the reference reaction, sometimes a full four-level EC number. |
| `support` | Mean similarity across the eight descriptors, including any applicable rule bonus. |
| `adjustment` | Classifier correction calculated as `0.15 × clip(margin, −2, 2)`. |
| `score` | Sum of `support` and `adjustment`, used to rank candidates. |
| `reference_row` | Zero-based row in the model's `train.csv`. |
| `reference_smiles`, `sources` | Supporting reaction and available source labels. |

JSON and Python results also report the individual similarities, classifier margin and rule bonus. Ranking scores can exceed one. They are uncalibrated and do not establish the activity of a specific protein.

## Train a model

Prepare a clean training CSV with columns `smiles,ec` and optionally `sources`. Include at least two distinct EC3 classes. The template library retains each reference record. The classifier removes repeated pairs of direction-independent canonical reaction and EC3 label.

```sh
python -m pip install ".[train]"
recite-ec fit labelled.csv --model results/my-model
recite-ec predict --model results/my-model --reaction "CCO>>CC=O"
```

Use a new directory for the model. Training on your own data requires no pretrained archive.

## Citation

If you use ReCITE-EC in your research, please cite the following preprint.

> Yunjiang Duan, Yiming Shi, Yilei Han, Guoqiang Jiang, Zheng Liu & Diannan Lu (2026).
> [ReCITE-EC: Multi-view reaction retrieval and substructure learning for traceable enzyme class prediction from chemical reactions](https://www.biorxiv.org/content/10.64898/2026.12.27.776963v1).
> *bioRxiv*, version 1. DOI `10.64898/2026.12.27.776963`.

<details>
<summary>BibTeX</summary>

```bibtex
@article{duan2026reciteec,
  author  = {Duan, Yunjiang and Shi, Yiming and Han, Yilei and
             Jiang, Guoqiang and Liu, Zheng and Lu, Diannan},
  title   = {{ReCITE-EC}: Multi-view reaction retrieval and substructure learning
             for traceable enzyme class prediction from chemical reactions},
  journal = {bioRxiv},
  year    = {2026},
  doi     = {10.64898/2026.12.27.776963},
  url     = {https://www.biorxiv.org/content/10.64898/2026.12.27.776963v1},
  note    = {Preprint, version 1}
}
```

</details>

## License

| Component | Terms |
| --- | --- |
| ReCITE-EC source code | [Apache License 2.0](LICENSE) |
| README and project documentation | [Creative Commons Attribution 4.0 International](docs/CC-BY-4.0.txt) |
| Reaction template database (separate archive) | [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/) applies to the contributors' rights in the collection. Individual records may carry additional terms. |
| Pretrained classifier weights (separate archive) | Consult the [model distribution terms](docs/DATA.md#rights-and-attribution) before use or redistribution. |

See [NOTICE](NOTICE) for credits and earlier copyright notices. The [data provenance guide](docs/DATA.md) lists the sources of the reference reactions.
