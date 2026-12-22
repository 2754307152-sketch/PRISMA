# PRISMA

PRISMA is a retrieval protocol for normalized embeddings. It combines a single Gaussian query release, a retrieval-aware coverage atlas, held-out routing calibration, and fixed-budget candidate retrieval. The client reranks the current response using its original query embedding. This repository provides the protocol implementation and a self-contained synthetic example.

## Installation

The example was tested with Python 3.12.6 on Windows. It requires NumPy, SciPy, FAISS CPU, and PyYAML. The PowerShell commands below keep installation files inside the checkout.

~~~powershell
New-Item -ItemType Directory -Force .work/temp, .work/pip-cache | Out-Null
$env:TEMP = (Resolve-Path .work/temp).Path
$env:TMP = $env:TEMP
$env:PIP_CACHE_DIR = (Resolve-Path .work/pip-cache).Path
$env:PYTHONDONTWRITEBYTECODE = '1'
python -B -m venv .venv
.\.venv\Scripts\python.exe -B -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -B -m pip check
~~~

## Quick start

~~~powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
.\.venv\Scripts\python.exe -B examples/demo.py --config configs/default.yaml
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
~~~

The example reports its offline calibration, per-query Top-10 IDs and candidate counts, and strict Top-10 containment. A query counts as contained only when the response includes all ten exact plaintext neighbors. The example evaluates every generated test query. Its output describes the synthetic deployment.

## Protocol

1. **Build and refine the atlas.** Partition the structure pool by spherical k-means. Rank each region's corpus records by their frequency in its structure queries' exact top-k neighborhoods. Fill unused bucket positions by exact cosine similarity to the representative. Recursively split a region by spherical two-means when its structural coverage falls below the fit target and both children meet the structure support requirement.
2. **Certify frozen regions.** Use the independent certification pool to compute a one-sided Clopper–Pearson coverage lower bound for each leaf, allocating the atlas confidence budget across all leaves. Certify a leaf when its bound meets the coverage target.
3. **Calibrate routing.** Profile each certified region with the empirical angular quantile of fresh releases of its structure queries. Freeze a feasible configuration family and its cost order before accessing routing queries. For each candidate (H, P), execute the serving route on releases from certified-source routing queries. Route failure means that the source leaf is absent from the P selected regions. Select the first configuration whose one-sided, family-adjusted Clopper–Pearson risk upper bound meets the routing target. If none qualify, disable Atlas routing for the deployment.
4. **Release and retrieve.** The client normalizes its embedding, adds one isotropic Gaussian draw with variance `alpha * (1 - cos(theta0)) / epsilon`, normalizes the result, and sends that direction. With routing enabled, the server shortlists exactly H certified representatives by ANN and activates exactly P by angular distance minus the corresponding profile radius. It merges the complete buckets with a ranked ANN list to return exactly K distinct IDs and their vectors. The optional filtered ANN path applies to deployments with P = 1 and B + K0 = K. With routing disabled, the server returns the K direct ANN candidates.
5. **Rerank locally.** The client computes cosine similarity using the original embedding and only the vectors in the current response. Equal scores are resolved by ascending record ID, the same convention used by the plaintext reference.

The analytical angular uncertainty radius and local retrieval margin are exposed as separate calculations. The online protocol takes no branch on either quantity.

## Repository structure and configuration

| Path | Purpose |
| --- | --- |
| `prisma/atlas.py` | Spherical regions, representatives, bucket construction and refinement |
| `prisma/certification.py` | Regional, routing and deployment confidence bounds |
| `prisma/privacy.py` | Single Gaussian release and angular uncertainty |
| `prisma/routing.py` | Regional profiles, fixed-cardinality routing and held-out calibration |
| `prisma/retrieval.py` | Fixed-budget candidate fusion and the server endpoint |
| `prisma/reranking.py` | Client request and current-response cosine ranking |
| `prisma/index.py`, `prisma/metrics.py` | ANN adapters and exact evaluation helpers |
| `examples/demo.py`, `configs/default.yaml` | Standalone synthetic deployment |
| `tests/test_protocol.py` | Protocol and integration tests |

The configuration specifies the public operating point, region and bucket sizes, confidence allocations, routing family in cost order, and fixed response budget. The example uses zero-based corpus row IDs, FP32 release encoding and candidate vectors, and FAISS HNSW. It uses a seeded random generator for repeatable examples. The example runs the client, server endpoint, and offline evaluator in one process. The endpoint receives only the encoded release and returns only the current candidates. Embedding generation, document fetching, and transport are outside this embedding-level interface.

## Citation

Citation metadata is pending author confirmation.

## License

The repository's license is pending author approval. See `LICENSE` for its current status and `THIRD_PARTY_NOTICES.md` for dependency licenses.

