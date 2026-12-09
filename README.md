# MedLab

Five health + AI projects in one clean Streamlit app. Each uses real public data where it exists, says plainly where it
doesn't, and reports results the fair way. **Research demos, not medical devices.**

| Home | Pill Identifier | Fall-Risk Walk Test |
|---|---|---|
| ![MedLab home](docs/screenshots/home.jpg) | ![Closest matches for a test pill photo](docs/screenshots/pill-identifier.jpg) | ![CDC Timed Up and Go measured at 11.4 s](docs/screenshots/fall-risk-walk-test.jpg) |

| # | Project | What it does | Stack | Data |
|---|---------|--------------|-------|------|
| 01 | **Surgery Phase Recognizer** | Labels which of 7 steps of a gallbladder removal is happening, live | PyTorch, ResNet-18 CNN + causal LSTM, OpenCV | Cholec80 (needs access request); simulated stand-in until then |
| 02 | **Baby Cry Translator** | Hungry / tired / pain / burping / discomfort from a cry | librosa log-mel spectrograms, CNN, Audio Spectrogram Transformer | Donate-a-Cry corpus (457 clips) |
| 03 | **Pill Identifier** | Photo of a loose pill → closest medicines | DINOv2 (pretrained) + colour fingerprint, similarity search | NLM C3PI pill images (public domain) |
| 04 | **Fall-Risk Walk Test** | Times the CDC Timed Up and Go test from video, flags unsteady movement | MediaPipe Pose, OpenCV, SciPy | CDC STEADI demo video (public domain) |
| 05 | **Clinical Trial Matcher** | Finds recruiting trials and explains each eligibility rule | ClinicalTrials.gov API v2, sentence-transformers, Claude | live API |

## Results (honest versions)

- **Pill Identifier**: 600 phone-style test photos vs 300 medicines: correct pill **#1 in 82.8%**, **top-5 in 95.7%** (random top-5: 1.7%).
  Steps: shape model alone 57% top-1 → crop to the pill 64.5% → add a colour fingerprint 82.8% (colour weight cross-validated over drugs).
- **Fall-Risk Walk Test**: simulated tracks with known times read 9.2 s (true 9.0) and 14.2 s (true 14.0). On the CDC demo video it measures
  **11.4 s** (stands 0:51.0 → seated 1:02.4), while ignoring the clinician walking alongside.
- **Baby Cry Translator**: mostly a null result. 5-fold cross-validated balanced accuracy: guessing 20%, MFCC + logistic regression 26%,
  spectrogram CNN 24%, AudioSet transformer + logistic regression **32%**. "Always hungry" scores 84% plain accuracy, which is why plain accuracy is the wrong metric here.
- **Surgery Phase Recognizer**: on simulated footage only (a pipeline test), CNN alone 95.9% frame accuracy, CNN + LSTM 99.3%. The real test is Cholec80.
- **Trial Matcher**: no accuracy number yet. It needs a set of real patient cases checked by a clinician.

## Run it

```bash
~/.venvs/finlab/bin/pip install -r requirements.txt      # or a fresh venv
python -m projects.pills.fetch --drugs 300 && python -m projects.pills.search   # ~150 MB of NLM pill images, then the index
git clone --depth 1 https://github.com/gveres/donateacry-corpus data/cry/raw
python -m projects.cry.model && python -m projects.cry.pretrained
python -m projects.surgery.model --demo                  # or --cholec80 /path once you have access
streamlit run app.py --server.port 8540
```


## Host it free (Streamlit Community Cloud)

Sign in at [share.streamlit.io](https://share.streamlit.io) with GitHub → **Create app** → this repo, branch `main`, file `app.py`.
`requirements.txt` and `packages.txt` are picked up automatically (CPU-only PyTorch for Python 3.12 or 3.13).
The free tier has about 1 GB of memory, so online the app keeps one large model in memory at a time (`core/heavy.py`)
and reloads a model from disk when you switch projects.

Optional `.env`: `ANTHROPIC_API_KEY` (Claude explains trial eligibility; otherwise a cautious rule-based checker does).

## Layout

```
app.py              navigation + home
core/               theme (clean clinical look), Claude wrapper, cache, config
projects/<name>/    logic for each project (no Streamlit, testable)
views/<name>.py     each project's screen
tests/              pytest (7 tests)
```
