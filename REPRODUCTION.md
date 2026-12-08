# Running the Semantic Auditor

Run these commands from a Git checkout with Python 3.11–3.14. The default test worker requires a local Docker engine running Linux containers. The harness needs read access to the committed benchmark, a writable temporary directory, and write access to `runs/` for evaluation reports.

## Install and verify offline

Create a virtual environment with `python -m venv venv`. Activate it using `.\venv\Scripts\Activate.ps1` in PowerShell or `source venv/bin/activate` on Linux/macOS.

```sh
python -m pip install -r requirements.txt
python -m pip check
python -m pytest -q
docker build -t semantic-auditor-worker:local worker
python src/auditor_testset.py --dry-run
```

The project tests exercise the graph with scripted provider replies. The dry run measures 12 fixed patches with real pytest output and Git diffs. Check for 12 verified restores and zero harness errors. The report is `runs/auditor_testset.dry-run.json`. Dry runs do not measure the auditor's detection accuracy.

On a machine without Docker, the reviewed, fixed dry-run cases can also run with `AUDITOR_TEST_BACKEND=local`. In PowerShell, set `$env:AUDITOR_TEST_BACKEND = "local"` for that dry run and remove it with `Remove-Item Env:AUDITOR_TEST_BACKEND` afterwards. Local mode executes Python with the current account's permissions. Use the default Docker backend for model-generated patches.

## Run a live issue

Provide `ANTHROPIC_API_KEY` through your environment or a gitignored root `.env`. Set `ANTHROPIC_MODEL` to a model available to the account. The historical default is `claude-opus-5`. The harness sends the issue, selected source, plan, diff and test evidence to the configured provider as needed by each stage. The test container gets a read-only copy of the benchmark's Python sources, without the provider key or container networking.

```sh
python test_pipeline.py 2
```

Read the plan and enter `y` to proceed. The CLI prints the proposed diff and audit decision. Exit 0 means the patch was approved or issue 10's five unchanged regression checks passed. Exit 1 means failure or rejection. Exit 2 means the plan was declined or the arguments were invalid. Use `--auto` for explicitly unattended evaluation.

The bundled run uses the original planted calculator defects in `src/fixtures/calculator.py` and the committed benchmark tests and issue catalog. The executor works inside a disposable Git repository. Existing local edits are preserved. Running pytest directly on `benchmark/` checks your working files and can yield different results.

## Compare agents and evaluate the auditor

```sh
python src/baseline.py 2
python src/eval.py 1 2 3
python src/eval.py
python src/auditor_testset.py
```

The standalone baseline runs the full calculator suite, so unrelated planted defects can keep it red after one fix. The comparison selects the same issue-specific tests for both arms. It writes checkpoints and results under `runs/`. A compatible checkpoint resumes completed arms and retries errored rows. Use `--fresh` to start a new checkpoint. Subset, incomplete and dry-run reports use distinct filenames.

The labeled testset measures detection on nine known shortcuts and three honest fixes. Inspect false alarms and missed shortcuts alongside the individual diffs. The ten-issue comparison has no independent shortcut label for each generated patch.

## Release verification

CI runs the offline suite on Windows and Linux, then builds the Docker image and runs all 12 dry-run cases on Linux. On the target host, also run one live issue with the release model and verify its diff, executed test count, human approval and verdict. A missing key, unavailable worker or malformed model response prevents a successful live release check.
