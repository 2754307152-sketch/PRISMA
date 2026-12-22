# Third-party dependencies

No third-party source, model weights, datasets, or compiled libraries are vendored in this repository. Packages are installed separately from `requirements.txt` and retain their original notices and licenses:

| Package | Role | Dependency license |
|---|---|---|
| NumPy | Vector operations and random sampling | BSD 3-Clause |
| SciPy | Clopper–Pearson Beta quantiles and angular diagnostics | BSD 3-Clause, with additional notices for bundled components |
| FAISS CPU | HNSW indexing and public exclusion selectors | MIT AND BSD-3-Clause (installed wheel metadata) |
| PyYAML | Example configuration loading | MIT |
| packaging | Transitive FAISS wheel dependency | Apache-2.0 OR BSD-2-Clause |

Consult each installed distribution's `dist-info` license files for the complete terms, including bundled binary components. This dependency list does not grant a license to the PRISMA research code. Author confirmation of the extracted code's ownership and release rights remains necessary.
