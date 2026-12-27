# Third-party sources and licence scope

The MIT licence covers project-authored code, documentation and simulation
materials. It does not replace the licences of experimental source data or
grant rights in upstream software downloaded separately.

## HCC38: Yamamoto et al. (2017), numerical workbook distributed by Jain et al. (2024)

Source repository: https://github.com/Paras-Jain20/EMT-Cell-non-autonomus-interactions

Pinned commit: `24ea69d156283069922f8f54cb83e4c84db7d3af`.

The upstream repository supplies a CC0-1.0 dedication. Its complete, unchanged
text is retained at `data/raw/emt/LICENSE`. The included workbook is
`Experimetal Data/Yamamoto et al. 2017/EMT2017-data.xlsx` (the source spelling is
preserved). Derived `data/phase2/hcc38_fig5e_*.csv` files and the observed HCC38
values in `results/comparison/real_data_comparison.json` are attributed to this
workbook. Source URLs, file size and SHA256 are in `data/source_manifest.json`.
Only Fig5e is analysed; source row identities do not establish culture pairing.

## SW620: Yang et al. (2012), tabulated by Wang et al. (2014)

Article and supplement: https://doi.org/10.1371/journal.pone.0084654

Wang et al. (2014), *Dynamics between Cancer Cell Subpopulations Reveals a Model
Coordinating with Both Hierarchical and Stochastic Concepts*.
The PLOS article is distributed under the Creative Commons Attribution licence;
the source article links the applicable licence terms. Numerical inputs here
are extracted from File S1, Tables S2/S3, based on the Yang et al. experiment.

© 2014 Wang et al. Distributed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), as linked by the source
article. The numerical extracts retain this attribution and licence.

`data/processed/sw620_reported_means.csv` contains the 24 positive-time,
CD133-positive mean fractions: reported percentages divided by 100, with source
table and time retained. These values also occur in the saved real-data result.
They agree with the two fixed Gunnarsson input arrays to numerical precision.
The original binary supplement is identified by URL and SHA256 in the source
manifest but is not bundled. No biological replicate counts are reconstructed.
This attribution and the source licence accompany these numerical extracts.

## Gunnarsson, Foo and Leder (2023): equation and input reference

Article: https://pmc.ncbi.nlm.nih.gov/articles/PMC10372878/

Source repository: https://github.com/egunnars/phenotypic_switching_inference

Pinned commit: `8fdc3d6cd88e079dfbcb1ae07a48420791cfad4e`.

No explicit repository licence was found in the saved tree for this commit.
The upstream MATLAB files are therefore **not included** in this release.
`data/reference/gfl2023/source_manifest.json` records eight file URLs, sizes,
Git blob identifiers and SHA256 hashes. `scripts/fetch_reference_data.py`
retrieves them for local use, verifies the exact bytes and never executes them.
The `.gitignore` excludes these downloads from a subsequent Git commit.

The Python Gaussian model implements the published measurement-error Model
Ia/IIa equations. It does not distribute translated MATLAB source, execute the
authors' MATLAB or reproduce their full branching-process covariance model.
