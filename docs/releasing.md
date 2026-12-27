# Publish and archive this release

The development repository is [https://github.com/feilong-meng/cell-state-sensitivity](https://github.com/feilong-meng/cell-state-sensitivity).
The formal GitHub Release and Zenodo DOI are not yet created. Follow the sequence
below when archiving the submission version.

1. Check the title and authors in `CITATION.cff`, the proposed version in `VERSION`,
   and the scope of `LICENSE` and `THIRD_PARTY_NOTICES.md`.
2. Run `python scripts/verify_release.py` on the unmodified delivery, then follow
   the quick verification commands in the README. Inspect the Git file list
   before pushing. Locally downloaded MATLAB files are excluded by `.gitignore`.
3. Commit and push the verified files to the development repository. Keep the
   original research working directory and manuscript drafts separate.
4. Connect GitHub to Zenodo and enable this repository **before** creating the
   release intended for automatic archiving.
5. Verify the repository URL and add the actual release date to the citation metadata,
   verify the final file set and update `SHA256SUMS` if files changed. Tag that
   exact commit `v1.0.0` and publish the GitHub Release.
6. Wait for Zenodo processing and check the archived contents and metadata.
   Record the DOI for **this version**, as well as the development repository URL.
   No placeholder DOI should be submitted with the manuscript.
7. Cite the version DOI in the manuscript's Availability and Implementation and
   data/software references. Add it to the README/CITATION in the subsequent
   development commit; do not silently move the released tag. Later manuscript
   revisions that change the software should receive a new release and DOI.

The study's availability text should identify: the public repository, the exact
archived software version and DOI, the code licence, and the separately licensed
experimental inputs with their original source citations. The source manifests
provide the pinned third-party file versions.

Official guidance checked during release preparation:

- [Bioinformatics author guidelines, Software](https://academic.oup.com/BIOINFORMATICS/pages/author-guidelines)
- [GitHub: referencing and citing content](https://docs.github.com/en/repositories/archiving-a-github-repository/referencing-and-citing-content)
- [Zenodo: archive a release](https://help.zenodo.org/docs/vcs/archive-software/vcs-upload/)

Bioinformatics requires a stable software URL and an archived submitted version
with test data. GitHub plus Zenodo is one suitable combination; it is not the only
permitted pair of services. The lock file pins Python packages, while the Python
interpreter version is recorded separately.
