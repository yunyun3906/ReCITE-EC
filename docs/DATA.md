# Model files and provenance

## Pretrained model

The optional `recite-ec-model-v1.0.2.zip` archive contains the default Integrated model. It is separate from the source repository and Python wheel. Install it using `recite-ec setup PATH_TO_ZIP`. The installer checks the [SHA-256 digest](../src/recite_ec/assets.json). An installed model needs no network access.

| File | Purpose |
| --- | --- |
| `train.csv` | 92,319 ordered reaction records with `smiles`, `ec` and `sources`. |
| `templates.npz` | Template descriptors and their indices into the reaction table. |
| `svm.npz` | Classifier coefficients, intercepts, class names and training indices. |
| `model.json` | Model format, retrieval settings, template count and file checksums. |

Row order is part of the model. Editing the reference table separately can break the connection between a template and its source reaction. To use a different reference set, train a new model with `recite-ec fit`.

## Reaction data

The reference table combines records from [ECREACT](https://github.com/rxn4chemistry/biocatalysis-model), [CARE](https://github.com/jsunn-y/CARE), [EnzymeMap](https://zenodo.org/records/8254726), [MetaNetX](https://www.metanetx.org/mnxdoc/mnxref.html), [Rhea](https://www.rhea-db.org/help/license-disclaimer), [BRENDA](https://brenda-enzymes.org/download.php) and [Reactome](https://reactome.org/license). A row may have more than one source label.

ECREACT incorporates PathBank records. In the reference table, 24,388 distinct reaction–EC pairs exactly match ECREACT 1.0 rows labelled `pathbank_reaction_smiles` after removal of the embedded annotation from the reaction field. This match identifies a source overlap. It does not determine exclusive ownership or the applicable license for a particular distribution.

[PathBank](https://pathbank.org/about) lists the [Open Database License](https://opendatacommons.org/licenses/odbl/1-0/) and also states that commercial use and redistribution for commercial purposes require explicit permission. [MetaNetX](https://www.metanetx.org/mnxdoc/mnxref.html) notes that restrictions from its original sources may apply. Check the terms of the specific data releases and obtain any necessary permissions before redistributing records.

## Rights and attribution

| Component | Terms |
| --- | --- |
| Reference collection (`train.csv`, `templates.npz`) | [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/) applies to the contributors' rights in the collection. Retain the database notices, credit the contributors and follow the share-alike provisions for derivative databases. |
| Individual records | Any applicable source-specific rights remain with the original providers. Preserve relevant notices and citations. |
| Classifier parameters (`svm.npz`) | The licenses for the code, documentation and database do not grant permission to use or redistribute the weights. Consult the terms supplied by the rights holders. |

The archive includes `DATABASE-LICENSE.txt`, `ODbL-1.0.txt` and `ATTRIBUTION.md` next to the model files. Use the exact [archive version listed in the README](../README.md#quick-start). A model trained on a different database has its own provenance and permissions.

## Software and documentation

The [Apache License 2.0](../LICENSE) covers the ReCITE-EC source code. [CC BY 4.0](CC-BY-4.0.txt) covers the README and project documentation. See [NOTICE](../NOTICE) for attribution. External dependencies retain their respective licenses.
