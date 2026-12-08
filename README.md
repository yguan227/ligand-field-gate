# ligand-field-gate

Code and data for the screening and machine-learning analysis in

> Y. Guan *et al.*, "Machine Learning Uncovers a Ligand-Field Gate for Coordination Design", *J. Am. Chem. Soc.* (2026). DOI to be added.

The scripts build the single-atom candidate library, compute the descriptors and the metal gate σ(M), decompose the descriptor space with SHAP interaction values, benchmark the regressors and run the screen with calibrated intervals. DFT input and output files are not included. The computed step energies (*NO → *NHO, eV) are provided in `data/full_database.csv`.

## Scripts

| Script | Content | Paper |
|---|---|---|
| `build_screening_database.py` | Candidate library, descriptors (D_arr, σ(M), η*) and the criterion funnel | Figure 1f |
| `shap_interaction.py` | Main-effect and interaction decomposition (Tree SHAP) | Figure 1e, Table S1 |
| `benchmark_on_clean.py` | Nine estimators under leave-one-metal-out and random ten-fold splits | Figure 2b, Table S4 |
| `screen_all.py` | Prediction, 90% interval and applicability tier for every candidate | Supplementary Data 1 |

## Data

| File | Content |
|---|---|
| `data/full_database.csv` | All candidates with descriptors and computed step energies. `dGstep_pub` and `dGstep_asym` are the two cell sizes, `data_flag` gives the reason for each excluded site. |
| `data/element_features.csv` | Element properties. Radii in pm. |
| `data/dgstep_published_cn.csv` | Step energies used to train the classifier in `build_screening_database.py` |
| `data/benchmark_sites.csv` | The 70 benchmark sites in the order in which they were fitted |

## Usage

```
pip install -r requirements.txt
python build_screening_database.py --csv
python shap_interaction.py --csv
python benchmark_on_clean.py --csv
python screen_all.py
```

Results are printed and, with `--csv`, written to `outputs/`.

## Notes

- The benchmark uses 70 sites (14 metals, C/N donors). Tree ensembles and the random split depend on row order, so `benchmark_on_clean.py` reads the order from `data/benchmark_sites.csv`.

## License

Code: MIT. Data: CC BY 4.0.
