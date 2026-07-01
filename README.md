### Replication of Dube et al.

#### What this produces

**Two final datasets**, written to `$OUT/output/`:

- `Monopsony_cleaned.csv` (+ `.dta`)
- `Monopsony_cleaned_all.csv` 

Intermediate files (created in Step 4)

- `cleaned_data/ipeirotis_cleaned.csv` 
- `ml_input/feature_ipeirotis_fullab.csv`  

#### About the code in this folder

Note: the code here is taken from the original replication package (see source in Step 1). It has only been modified to avoid unnecessary computational steps and to facilitate replication (added Docker support).

#### Requirements

- **Docker** is the only requirement — the image built in step 3 runs the **whole**
  pipeline. It bundles **Python 3.9** with the pinned scientific stack (step 4) and
  **R** with `readstata13`, `readr`, `dplyr` (step 5). No local Python or R install is
  needed. The Python step needs **~8 GB RAM** for the 901 MB panel, so
  give Docker at least that much memory (with Colima: `colima start --memory 8`).
- Download of replication package (see Step 1)

---

#### Replication — run these five steps in order

##### Step 1 — Download the replication package

Download the original replication package (V1):

> Dube, Arindrajit, Jacobs, Jeff, Naidu, Suresh, and Suri, Siddharth. *Replication data
> for: Monopsony in Online Labor Markets.* Nashville, TN: American Economic Association
> [publisher], 2020. Ann Arbor, MI: Inter-university Consortium for Political and Social
> Research [distributor], 2025-05-30. <https://doi.org/10.3886/E231430V1>

##### Step 2 — Point at the replication package and an output folder

Set where the downloaded package lives, pick an output
folder, and set two shell variables that every command below uses:

```bash
REPL=/path/to/openICPSR-231430   # the downloaded package (read-only inputs)
OUT=/path/to/monopsony_output    # anywhere writable
mkdir -p "$OUT"
```

- **`$REPL`** must contain `raw_data/` (`ipeirotis_panel.csv` ~901 MB, `ipeirotis_meta.csv`
  ~167 MB) and `estimates/` (`residuals_full_ipeirotis.dta`,
  `residuals_full_textlab_10.dta`, `residuals_full_textlab_30.dta` — **all three
  required**; step 5 appends all three before filtering to `ipeirotis`).
- **`$OUT`** receives everything the pipeline generates — the intermediates and the final
  outputs. `$REPL` is mounted read-only, so nothing is ever written back into the package.

```
$REPL/  (read-only inputs)        $OUT/  (everything generated, steps 4–5)
├── raw_data/                     ├── group_data/    ipeirotis_group.pkl
│   ├── ipeirotis_panel.csv       ├── cleaned_data/  ipeirotis_cleaned.pkl / .csv
│   └── ipeirotis_meta.csv        ├── ml_input/      feature_*, gadiraju_categories_*
└── estimates/                    └── output/        Monopsony_cleaned.csv / _all.csv
    └── residuals_full_*.dta (×3)
```

Because inputs and outputs both live outside this folder, nothing large lands in the repo.

##### Step 3 — Build the Docker image

Build the image once:

```bash
docker build -t dube-monopsony .
```

Every command in steps 4–5 runs inside this image with three mounts — the code at
`/work`, `$REPL` read-only at `/repl`, and `$OUT` at `/out` — with the two path variables
set to match:

```bash
docker run --rm \
  -v "$PWD":/work -v "$REPL":/repl:ro -v "$OUT":/out \
  -e REPL_DIR=/repl -e OUT_DIR=/out \
  dube-monopsony <command>
```

To avoid repeating that, define a shell helper once — the steps below call it as `drun`:

```bash
drun() { docker run --rm -v "$PWD":/work -v "$REPL":/repl:ro -v "$OUT":/out \
                     -e REPL_DIR=/repl -e OUT_DIR=/out dube-monopsony "$@"; }
```

With Colima, allocate memory first — `colima start --memory 8` (the 2 GB default is
OOM-killed in step 4). Step 4 runs Python, step 5 runs R, all in this one image.

##### Step 4 — Build intermediate files (Python)

```bash
drun python build_ipeirotis.py
```

Writes, all under `$OUT`:

- `group_data/ipeirotis_group.pkl` — intermediate
- `cleaned_data/ipeirotis_cleaned.pkl` + `.csv` — 258,352 rows × 32 cols, `group_id`
  unique. **The `.csv` is a required input to step 5.**
- `ml_input/feature_ipeirotis_fullab.csv` — 258,352 × 130. **Required input to step 5.**
- `ml_input/gadiraju_categories_ipeirotis.csv` — byproduct of the feature build; a
  standalone artifact, **not** consumed by step 5.

##### Step 5 — Build final output files (R)

Runs in the same Docker image (R is bundled — see step 3):

```bash
drun Rscript build_monopsony_datasets.R
```

Reads the three read-only `$REPL/estimates/residuals_full_*.dta` files plus the two
step-4 intermediates (`cleaned_data/ipeirotis_cleaned.csv`,
`ml_input/feature_ipeirotis_fullab.csv`), and writes the final deliverables to
`$OUT/output/`:

- `Monopsony_cleaned.csv` (+ `Monopsony_cleaned.dta`) — ipeirotis residuals joined 1:1
  on `group_id` with `description` / `kw_parsed`
- `Monopsony_cleaned_all.csv` — the feature matrix minus the top-100 word-count columns
- `all_residuals_cleaned.dta` — the three appended residual files (intermediate)