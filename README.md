# debug-assistant

CS6170 Capstone Project - Locates and provides hints for Python bugs

## Demo

Give it a bug's traceback and it shows the top 5 functions most likely to
contain the bug: file, function name, line range, and a match score.

From a clean checkout (the first run also downloads the all-MiniLM-L6-v2
model, about 90 MB):

```bash
uv sync
uv run scripts/data/download_bugsinpy.py
uv run scripts/data/parse_bugsinpy.py

# cache the source for the two demo bugs
uv run scripts/baseline/checkout_bug.py --project scrapy --bug 27
uv run scripts/baseline/checkout_bug.py --project tornado --bug 2

# a case the system gets right
uv run scripts/deep/demo.py --project scrapy --bug 27

# a case the system gets wrong
uv run scripts/deep/demo.py --project tornado --bug 2
```

After the hints appear, the demo asks whether they look right. Answer `n` to
keep them. Answer `y` to dismiss them, and the demo falls back to BM25 keyword
search over the same code. Nothing in the codebase is changed either way.

Scores: the deep model shows cosine similarity (0 to 1). BM25 scores are shown
relative to its top hit (top = 1.00). Neither is a calibrated probability, and
the two are not comparable. A high deep score does not mean the hint is right.

To run the keyword baseline on its own:

```bash
uv run scripts/deep/demo.py --project scrapy --bug 27 --model bm25
```

The demo reads each bug's real traceback from `runs/<project>/<bug_id>.json`
and searches the project's non-test source at the buggy commit. The two demo
bugs come from the validation split.

## Smoke test

One command. No GPU and no API key. It downloads the pinned BugsInPy commit and a
small Stack Overflow sample, then prints Recall@5.

```bash
uv sync && uv run scripts/smoketest/run_baseline_smoke.py
```

`data/` is not in git. That command rebuilds it. Same commit and same corpus
revision every time, hashes in `manifests/smoke.json`. The project split is
`splits/projects.json`. The number, the git commit, and those hashes are written
to `results/baseline_smoke.json`.

The smoke query is the failing test file, not a traceback. A traceback means
running each project's old tests. Like BugsInPy's own checkout, the test files
come from the fixed commit, since the fix usually adds the failing test. The
buggy source files come from the buggy commit. The score is BM25 from the test
text to posts, then BM25 from each post onto the buggy file lines. The smoke
bugs are the three PySnooper ones, and PySnooper is in the test split. The
ground truth is the source lines the fix touched. Edits the fix made to test
files are kept in `test_changes` in `bugs.jsonl` and are not scored.

## Full baseline

The query is the real traceback of each bug's failing test. Getting it means
running the project's old tests, so this needs Docker and takes hours per split.

```bash
uv run scripts/baseline/run_bugs.py --split validation      # check out and run every bug
uv run scripts/baseline/run_baseline.py --split validation  # score them
```

`run_bugs.py` runs each bug's buggy and fixed versions in one `python:<version>`
container (`checkout_bug.py`, then `run_bug.py`), deletes the checkouts, and
skips bugs it has already run, so it can be stopped and started again. It runs
two bugs at once and splits the cores between them (`--jobs 1` for one at a
time). Each bug's
outcome and tracebacks go to `runs/<project>/<bug_id>.json`, which holds no host
paths and is small enough to commit. A bug counts only when its test fails on
the buggy version and passes on the fixed one (`"reproduced": true`). Build logs
stay in `data/work/`.

`run_baseline.py` ranks every non-test source line at the buggy commit. It
writes `results/baseline_<split>_hints.json` and leaves the older
`results/baseline_<split>.json` alone.

A retrieved post is the question plus one code block from an answer. Comments
are not in the StaQC corpus, so a hint cannot be a comment. Each hint is the
question's first line and that code block. Lines are ranked three ways: the
five posts alone, the traceback alone, and the traceback with those posts
added. The third keeps the file names that the traceback already has.

## Classical reranker

Logistic regression reranks the BM25 top 50 posts. It is fit on train
projects only. A post is a positive when that post's own text puts a fix
line in the top 5. The features are the BM25 score, how much of the question
shows up in the traceback, and how much of the snippet does. An accepted
answer and comment overlap are included when the post has them, and stay 0
on StaQC rows. Those five posts are the hints. The lines are ranked from
the traceback alone. The test split is not read. The baseline logs are not rewritten.

```bash
uv run scripts/classical/run_logistic.py
```

The fit needs reproduced train bugs and a cached repo for each of those
projects. One train bug is not enough, and the script stops instead of
writing a model. The reported fit is seed 0 on the full train set. The
script also fits seeds 1, 2, and 3, and for each seed it fits again on 80%
of the train bugs. Validation is the same bugs every time. The seed 0
number, the mean, and the spread are written to
`results/classical_validation.json`.

## Deep row

The dense ranker lives in `scripts/baseline/run_deep.py` and
`scripts/baseline/run_deep_func.py`. Its validation logs are
`results/deep_validation.json`, `results/deep_validation_func.json`,
`results/deep_validation_via_posts.json`, and
`results/deep_validation_with_posts.json`. The classical script does not
read or rewrite those files.
