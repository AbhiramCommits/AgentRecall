# Real corpus

`facts.jsonl` holds 430 facts that DeepSeek (`deepseek-flash`) noted down from six open-access lithography papers. Each has a short quote that was checked against the paper. The papers are licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); the claims are reworded from them.

| Paper | Authors | DOI |
| --- | --- | --- |
| Impact of Phase Defects on the Aerial Image in High NA Extreme Ultraviolet Lithography | He et al. | [10.3390/mi16111210](https://doi.org/10.3390/mi16111210) |
| Line-Edge Roughness from Extreme Ultraviolet Lithography to Fin-Field-Effect-Transistor: Computational Study | Kim et al. | [10.3390/mi12121493](https://doi.org/10.3390/mi12121493) |
| Comprehensive Investigation of the Commercial ELP-20 Electron-Beam Lithography Resist | Qairat et al. | [10.3390/mi17010004](https://doi.org/10.3390/mi17010004) |
| Comprehensive Simulations for Ultraviolet Lithography Process of Thick SU-8 Photoresist | Zhou et al. | [10.3390/mi9070341](https://doi.org/10.3390/mi9070341) |
| Resolving In Situ Exposure Dynamics in a Chemically Amplified EUV Photoresist Using Table-Top EUV Photoemission Spectroscopy | Singh et al. | [10.1021/acsami.5c09589](https://doi.org/10.1021/acsami.5c09589) |
| Inverse Lithography Technology (ILT) Under Chip Manufacture Context | Meng et al. | [10.3390/mi17010117](https://doi.org/10.3390/mi17010117) |

- Every paper was read twice (`session` 1 and 2), so most facts appear twice in different words.
- `questions.jsonl`: 30 questions written by an AI model, 27 with an answer in the facts and 3 without. `facts` lists the facts that answer each one.
- `pair_labels.json`: 1,255 pairs of facts, labelled same, contradict or different by `deepseek-v4-pro`. No person checked them, and at least one of the four "contradict" labels is wrong (F031 and F247).
- `scripts/build_real_corpus.py` and `scripts/label_pairs.py` made these files.
