# sarvam-asr-benchmark

**On 16 real clips, Whisper small matches Sarvam `saaras:v3` in English and falls
far behind in Hindi.**

| Language | Clips | Words | Sarvam WER | Whisper small WER | Gap (95% interval) |
| --- | ---: | ---: | ---: | ---: | --- |
| English (LibriSpeech) | 10 | 254 | 0.079 | 0.079 | 0.000 (-0.021 to 0.012) |
| Hindi (FLEURS) | 6 | 156 | 0.109 | 0.615 | 0.506 (0.405 to 0.649) |

Lower is better. The sample is small and read aloud, so this shows a large Hindi
gap on these clips and is not a ranking of the two systems.
[Details and limits](#sarvam-and-whisper-on-the-same-clips).

This repo is a small, reproducible **ASR evaluation harness for Indian-language speech** —
micro-averaged **WER / CER broken down by language × domain**, with pluggable
transcription providers (offline mock, Sarvam AI platform API, local
Whisper) and zero required dependencies.

Built because Sarvam AI published *"Evaluating Indian Language ASR"* and
hires for evaluation work: this repo is a working answer to the question
*"how would you measure whether an ASR model is good for Marathi
code-mixed speech?"* — with the harness, the metric definitions and the
reporting already in place.

## Part of a set

Four small Indian-language AI evaluation harnesses, each reproducible with no API key:
[voice-agent regression](https://github.com/adityashirsatrao007/voice-agent-regression) · [document extraction](https://github.com/adityashirsatrao007/sarvam-vision-doc-extract) · [Indic RAG evals](https://github.com/adityashirsatrao007/indic-rag-evals).

---

## Quickstart (no install, no network, no API key)

```bash
python3 scripts/make_sample_audio.py      # placeholder clips for the sample set
PYTHONPATH=src python3 -m unittest discover -s tests -v   # 63 tests
PYTHONPATH=src python3 -m asrbench run --out results --quiet
```

That last command prints (real output, captured from this repo):

```text
## ASR benchmark — provider: mock

| Language | Domain | Provider | Utterances | Words | WER | CER |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| en | broadcast | mock | 1 | 8 | 0.375 | 0.383 |
| en | code-mixed | mock | 1 | 8 | 0.375 | 0.312 |
| en | conversational | mock | 1 | 9 | 0.222 | 0.179 |
| en | read-speech | mock | 1 | 10 | 0.100 | 0.082 |
| hi | broadcast | mock | 1 | 8 | 0.375 | 0.250 |
| hi | code-mixed | mock | 1 | 10 | 0.100 | 0.025 |
| hi | conversational | mock | 1 | 10 | 0.200 | 0.121 |
| hi | read-speech | mock | 2 | 22 | 0.182 | 0.057 |
| hi | telephony | mock | 1 | 8 | 0.250 | 0.219 |
| mr | code-mixed | mock | 1 | 9 | 0.111 | 0.054 |
| mr | conversational | mock | 1 | 7 | 0.429 | 0.275 |
| mr | read-speech | mock | 2 | 14 | 0.429 | 0.172 |
| all | all | mock | 14 | 123 | 0.252 | 0.162 |

wrote results/results.csv
wrote results/report.md
```

> **These numbers are synthetic.** `mock` never opens an audio file — it
> applies a seeded corruption to each reference transcript to exercise the
> pipeline end-to-end without keys or GPUs. Real measurements come from the
> `sarvam` and Whisper providers below. The table above exists to prove the
> harness runs, not to claim anything about model quality.

---

## Providers

| `--provider` | What it does | Requirements |
| --- | --- | --- |
| `mock` (default) | Seeded, deterministic transcript corruption — pipeline check | nothing (stdlib only) |
| `sarvam` | Sarvam AI platform ASR (`saaras:v3`) | `SARVAM_API_KEY` + `pip install requests` |
| `whisper` | Local `faster-whisper` baseline for comparison | `pip install faster-whisper` |
| `whisper-onnx` | Local Whisper through ONNX Runtime, from weights on disk | `pip install sherpa-onnx` and an unpacked `sherpa-onnx-whisper-small` [release](https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models) |

```bash
# real run against the Sarvam platform
cp .env.example .env      # fill in SARVAM_API_KEY  (never committed)
PYTHONPATH=src python3 -m asrbench run --provider sarvam --languages hi,mr --out results/sarvam

# comparison arm
PYTHONPATH=src python3 -m asrbench run --provider whisper --model small --out results/whisper
```

The endpoint path, form fields and `language_code` tags were verified live
against `https://api.sarvam.ai/speech-to-text` on 2026-10-03 — 30 requests
across two runs, all HTTP 200, `hi`/`mr`/`en` tags accepted, model
`saaras:v3` (`saarika:v2` was retired by the API itself). Base URL and path
stay overridable via `SARVAM_API_BASE` / `SARVAM_ASR_PATH` in case the API
moves; re-check `https://api.sarvam.ai/docs`. The key itself is never
stored in this repo.

## Live results — Sarvam `saaras:v3` on real speech (2026-10-03)

16 bundled real-speech clips (FLEURS Hindi + LibriSpeech English), one live
run against the platform:

| Language | Dataset | Clips | Words | WER | CER |
| --- | --- | ---: | ---: | ---: | ---: |
| hi | FLEURS `hi_in` validation | 6 | 156 | 0.109 | 0.039 |
| en | LibriSpeech `dev-clean` dummy | 10 | 254 | 0.079 | 0.035 |
| **all** | | **16** | **410** | **0.090** | **0.037** |

![Word and character error rate by language: English 0.079 and 0.035, Hindi 0.109 and 0.039](figures/wer-by-language.png)

Reproduce with one command (needs a Sarvam key, ~30 seconds):

```bash
SARVAM_API_KEY=... PYTHONPATH=src python3 -m asrbench run \
  --manifest data/real/manifest.csv --provider sarvam --out results/live
```

Read this table as what it is: **an integration measurement, not a
leaderboard claim** — n = 16, read-speech only, a single run. Clips are bundled under [`data/real/audio/`](data/real/) with
provenance and licence (both CC-BY 4.0, fetched 2026-10-03). A separate
live pass over the 14 placeholder-tone clips went 14/14 (Marathi included):
tones yield empty hypotheses and WER = 1.0 by construction, which is what a
no-speech input *should* produce.

## Sarvam and Whisper on the same clips

Whisper small (full-precision ONNX export, CPU, greedy decoding, language given)
on the 16 clips above. The Sarvam side is the saved run from 2026-10-03.

| Language | Clips | Sarvam WER | Whisper WER | Gap (Whisper - Sarvam) | Sarvam CER | Whisper CER |
| --- | ---: | --- | --- | --- | ---: | ---: |
| en | 10 | 0.079 [0.036, 0.115] | 0.079 [0.035, 0.120] | 0.000 [-0.021, 0.012] | 0.035 | 0.041 |
| hi | 6 | 0.109 [0.043, 0.190] | 0.615 [0.512, 0.739] | 0.506 [0.405, 0.649] | 0.039 | 0.324 |
| all | 16 | 0.090 [0.053, 0.128] | 0.283 [0.152, 0.437] | 0.193 [0.069, 0.345] | 0.037 | 0.139 |

Brackets are 95% bootstrap intervals over clips. The gap is paired, meaning both
systems are resampled on the same clips.

- Many Hindi errors are near-miss spellings (`कहाँ` written as `कहा`), which is why
  Whisper's CER is about half its WER. WER counts each one as a full word error.
- On one Hindi clip Whisper started repeating itself until it hit its token limit.
  That clip is scored as it came out.
- sherpa-onnx stops after 6 tokens per second of audio by default, which cut all six
  Hindi clips short and pushed Hindi WER to 0.782. The provider lifts that cap and
  keeps Whisper's own limit of 224 tokens.
- Both datasets are public, so either system may have seen them in training.

```bash
PYTHONPATH=src python3 -m asrbench run --manifest data/real/manifest.csv \
  --provider whisper-onnx --model ./sherpa-onnx-whisper-small --out results/whisper
PYTHONPATH=src python3 -m asrbench compare \
  results/live-real-speech/results.csv results/whisper/results.csv
```

Every transcript is in
[`results/whisper-small-real-speech/`](results/whisper-small-real-speech/).

## Getting real data

A real manifest is already bundled —
[`data/real/manifest.csv`](data/real/manifest.csv), 16 clips with
provenance documented in [`data/real/README.md`](data/real/README.md).
The 14-utterance sample set (hi/mr/en, 5 domains) stays *placeholder tones*
on purpose: it proves the harness offline without keys. To build another
real manifest:

1. Download labelled speech: [FLEURS](https://huggingface.co/datasets/google/fleurs)
   (`hi_in`, `mr_in`) or [Common Voice](https://commonvoice.mozilla.org/)
   (`hi`, `mr`). Practical note from building this repo: FLEURS's `train`
   split exceeds the Hugging Face datasets-server 300 MB scan limit — the
   `hi_in` / `en_in` **validation** splits serve fine.
2. Export a manifest in the same shape — one row per clip:
   `utt_id,audio_path,language,domain,dataset,reference`
3. Run the same command with `--manifest /path/to/manifest.csv`.

Nothing else changes: metrics, aggregation and reporting are
dataset-agnostic.

## Metric definitions

- **WER** = `edit_distance(ref_words, hyp_words) / len(ref_words)` — Levenshtein
  at word level; **can exceed 1.0** when the hypothesis contains insertions.
  Corpus numbers are **micro-averaged** (Σedits / Σreference tokens), the
  standard for ASR reporting.
- **CER** = same, at character level with spaces removed (comparable across
  languages that don't always space-separate words).
- **Normalisation** is Unicode-category based, deliberately: Python's `\w`
  regex excludes combining marks, so the usual `[^\w\s]` "strip punctuation"
  trick silently deletes Devanagari matras and viramas
  (`नमस्ते` → `नमस त`), corrupting every Hindi/Marathi score. A regression
  test (`test_devanagari_matras_and_viramas_preserved`) pins this down.

## Repository layout

```text
data/sample/manifest.csv     14 labelled utterances (hi/mr/en, 5 domains)
data/real/                   16 real clips (FLEURS hi + LibriSpeech en)
scripts/make_sample_audio.py placeholder clip generator
src/asrbench/
  textnorm.py                category-based normalisation
  metrics.py                 WER / CER / edit distance (stdlib)
  manifest.py                CSV manifest loading + validation
  report.py                  micro-aggregation, CSV + markdown reports
  compare.py                 paired comparison with bootstrap intervals
  cli.py                     `python3 -m asrbench {run,report,compare}`
  providers/                 mock · sarvam API · local whisper (two runtimes)
tests/                       63 unittest tests (offline)
results/                     generated (default outputs gitignored;
                             the real-run snapshots are committed)
```

## Limits, honestly

- The bundled 14-clip sample set is placeholder tones — it proves the
  *harness*, not model quality (its live WER of 1.0 is the expected result
  for no-speech input, not a measurement).
- Live numbers exist for **hi/en only** (n = 16, read-speech, single run):
  Marathi has no openly accessible eval audio yet — FLEURS `mr_in` row
  groups exceed the datasets-server scan limit and Common Voice downloads
  are gated. The Marathi path is exercised by the tone run and the mock
  suite instead.
- `report` groups by language × domain only; speaker/gender stratification
  would need manifest columns.

## Roadmap

- [x] Whisper-vs-Sarvam table on the same `data/real` manifest
- [ ] Marathi real-speech manifest (Common Voice download) + larger n
- [x] Confidence intervals (bootstrap) on WER
- [ ] Code-mixed slice metrics (word-level script detection: Devanagari vs Latin)
- [ ] Sign-error / latency columns for the platform API

## License

MIT — see [LICENSE](LICENSE).
