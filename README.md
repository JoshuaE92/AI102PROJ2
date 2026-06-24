# TakeMeter 🏀 — Classifying Discourse Quality on r/nba

A fine-tuned text classifier that sorts r/nba comments into three kinds of take:
**analysis**, **hot_take**, and **reaction**. I fine-tuned `distilbert-base-uncased` on 267
hand-labeled comments and compared it head-to-head against a zero-shot Groq baseline
(`llama-3.3-70b-versatile`) on the same locked test set.

**Headline result:** the zero-shot 70B baseline scored **97.6%** and my fine-tuned DistilBERT
scored **92.7%** — a 2-comment difference on a 41-comment test set. Both models nailed `reaction`
and both stumbled on the exact same boundary: a *hot take dressed up with a decorative stat*,
which both read as `analysis`. More on why that's the interesting part below.

> Design notes and the thinking *before* I collected data live in [planning.md](planning.md).
> This README is the standalone report.

---

## Community choice and reasoning

I chose **r/nba**. I'm in the game threads most nights, so I know the discourse well enough to
label it confidently — which matters, because the hard calls in this project are judgment calls
about *how* a comment argues, not just what it says.

r/nba is a good fit because take quality there is genuinely all over the map and the differences
are real, not invented. In one game thread you'll see a detailed breakdown of pick-and-roll
coverage with on/off numbers, a confident "JOKIC IS THE GOAT IT'S NOT CLOSE" with zero backup,
and a pure "NOOOO" after a blown lead. Those are three different kinds of post, and regulars
recognize the difference instantly — people literally reply "that's a hot take with no substance"
or "actual analysis for once." That gives me naturally-occurring categories grounded in how the
community already talks.

## Label taxonomy

I'm classifying **how a comment makes its point**, not whether the take is correct or whether I
agree with it.

| Label | One-line definition | Example 1 | Example 2 |
|---|---|---|---|
| **`analysis`** | A structured argument backed by specific, verifiable evidence (stat / film / history). Holds up even if you strip the opinion. | "Jokic's passing isn't just highlights — the Nuggets run a ton of DHOs through him and he reads the second defender perfectly." | "Boston's top 5 in both offensive and defensive rating, and teams that hit both historically win the title at a high rate." |
| **`hot_take`** | A bold, confident opinion stated **without** real evidence. May be true, but asserts instead of arguing. Decorative/cherry-picked stats don't count. | "Tatum is wildly overrated and people will realize it eventually." | "SGA is already a top 3 player in the league right now, period." |
| **`reaction`** | An immediate emotional response to a specific game event. Little to no argument. | "LETS GOOOO Tatum with the dagger three!!! I'm losing my mind" | "bruh that travel call was insane the refs are robbing us" |

## Data collection, labeling, and distribution

- **Source:** public r/nba comments — game threads, post-game threads, and discussion threads.
  Public content only. Comments were lightly cleaned (trimmed whitespace, dropped usernames/links)
  and a handful were paraphrased to keep them self-contained without changing their character. The
  full labeled file is [`takemeter_dataset.csv`](takemeter_dataset.csv) (`text`, `label`, `notes`).
- **Labeling process:** I labeled every comment by hand against the definitions above — no bulk
  LLM pre-labeling. I read each one, applied the decision rule, and logged anything that made me
  hesitate in the `notes` column. The `analysis`↔`hot_take` line is where almost all the hard calls
  were; `reaction` was nearly always obvious.
- **Label distribution (267 total):**

  | Label | Count | Share |
  |---|---|---|
  | analysis | 93 | 34.8% |
  | hot_take | 93 | 34.8% |
  | reaction | 81 | 30.3% |

  No class is anywhere near the 70% red line, so the model can't win by guessing one label.

### Three genuinely difficult examples

1. **"Morant is averaging career highs and the Grizzlies are still losing, so what exactly are
   those numbers worth."** — It cites real stats, so it *looks* like `analysis`, but the stats are
   there to dismiss, not to reason. **Decision: `hot_take`** (decorative-stat rule). *Both* the
   baseline and my model disagreed with me and called it `analysis` — which tells me this one is
   genuinely on the line, not just a model error.
2. **"They switch one through five so there's no mismatch to hunt — that's the whole reason their
   half court defense holds up late."** — No stat at all, and it's short, so it pattern-matches to
   a `hot_take`. But it gives a concrete *tactical* reason. **Decision: `analysis`** — evidence
   doesn't have to be a number.
3. **"well that was hard to watch, think I need to step away from this team for a bit."** —
   "hard to watch" and "step away from this team" sound like an opinion about the team
   (`hot_take`), but it's really a feeling about a specific game that just ended.
   **Decision: `reaction`.**

## Fine-tuning approach

- **Base model:** `distilbert-base-uncased` (HuggingFace) with a 3-class classification head.
- **Split:** 70/15/15 stratified (train 186 / val 40 / test 41), `random_state=42`. The test set
  was locked before I ran the baseline.
- **Training setup:** HuggingFace `Trainer`, learning rate `2e-5`, batch size 16, weight decay
  0.01, `load_best_model_at_end` on validation accuracy. Run in
  [the Colab notebook](copy_of_ai201_project3_takemeter_starter_clean.py) on a T4 GPU (and mirrored
  locally to produce the committed outputs).

### Hyperparameter decision (epochs 3 → 8, warmup 50 → 10)

The starter defaults (3 epochs, `warmup_steps=50`) **under-trained** the model. With only ~186
training examples there are ~24 optimizer steps *total*, so a 50-step warmup means the learning
rate never finishes ramping up — the model barely moves and collapses to predicting one class
(my first run got `hot_take` recall of **0.10**). I raised epochs to **8** and dropped warmup to
**10**. Validation accuracy plateaus around epoch 4–5 at ~0.92, and `load_best_model_at_end`
keeps the best checkpoint so the extra epochs don't cause overfitting. This was the single most
important knob in the whole project.

## Baseline (zero-shot Groq)

I prompted `llama-3.3-70b-versatile` at `temperature=0` to classify every test comment with **no**
task-specific training. The system prompt gives the three definitions (copied from planning.md),
one example per label, and tells the model to output **only** the label name so the notebook's
parser can read it cleanly. Key instruction: *"classify based on HOW it makes its point, not
whether you agree,"* plus *"vague or decorative stats don't count as evidence."* All 41 responses
parsed cleanly (0 unparseable). Prompt is in Section 5 of the notebook.

---

## Evaluation report

### Overall accuracy

| Model | Accuracy |
|---|---|
| Zero-shot baseline (Groq `llama-3.3-70b-versatile`) | **0.976** |
| Fine-tuned DistilBERT | **0.927** |

### Per-class metrics

**Baseline (Groq):**

| Label | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| analysis | 0.93 | 1.00 | 0.97 | 14 |
| hot_take | 1.00 | 0.93 | 0.96 | 14 |
| reaction | 1.00 | 1.00 | 1.00 | 13 |

**Fine-tuned DistilBERT:**

| Label | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| analysis | 0.82 | 1.00 | 0.90 | 14 |
| hot_take | 1.00 | 0.79 | 0.88 | 14 |
| reaction | 1.00 | 1.00 | 1.00 | 13 |

The pattern is clear: `reaction` is solved by both. The fine-tuned model's `analysis` recall is
perfect but its precision is only 0.82, while `hot_take` is the mirror image (precision 1.00,
recall 0.79). That means **everything it gets wrong is a `hot_take` it called `analysis`** — never
the other direction, and never anything involving `reaction`.

### Confusion matrix (fine-tuned model)

Rows = true label, columns = predicted label.

| true ↓ / pred → | analysis | hot_take | reaction |
|---|---|---|---|
| **analysis** | 14 | 0 | 0 |
| **hot_take** | **3** | 11 | 0 |
| **reaction** | 0 | 0 | 13 |

All three errors live in one cell: (true=`hot_take`, pred=`analysis`).

### Three wrong predictions (analyzed)

| # | Comment | True | Predicted | Conf |
|---|---|---|---|---|
| 1 | "Trae averages 10 assists but half of them are empty stats on a team going absolutely nowhere." | hot_take | analysis | 0.61 |
| 2 | "Morant is averaging career highs and the Grizzlies are still losing, so what exactly are those numbers worth." | hot_take | analysis | 0.48 |
| 3 | "The Pacers play no defense and will never win a title with that style." | hot_take | analysis | 0.67 |

**Which labels are confused, and in which direction?** 100% of errors are `hot_take` → `analysis`.
There is one boundary the model hasn't fully learned, and it's directional.

**Why is that boundary hard?** Examples 1 and 2 are *decorative-stat* hot takes — they contain
stat-flavored words ("averages 10 assists", "career highs", "still losing") that, in the training
data, correlate strongly with `analysis`. The model learned a shortcut: *numbers and stat-words →
analysis*. It didn't learn the harder thing I actually wanted — whether the stat is doing
argumentative work or is just there to dunk on a player. Example 3 has no stat at all, but
"play no defense / win a title with that style" reads as a structural basketball claim, so it got
pulled into `analysis` too.

**Labeling problem or data/model problem?** I labeled these consistently with my decorative-stat
rule (and example 2 is in the `notes` column as a known hard case). So this isn't annotation drift
— it's the training distribution. With ~93 `hot_take` examples and only ~12 of them being the
decorative-stat kind, the model never saw enough of that sub-type to override the
"stat-word = analysis" shortcut. Notably, the **70B baseline made the *same* mistake on example 2**,
which is strong evidence this comment genuinely sits on the boundary rather than being a fluke.

**What would fix it?** More decorative-stat hot takes in training (say 25–30 instead of 12) so the
model sees that a number can appear in a non-argument, plus more short stat-free `analysis` like
example 3's mirror image to break the "structural-sounding claim = analysis" association.

### Sample classifications (run through `predict.py`)

| Comment | Predicted | Confidence |
|---|---|---|
| "Gobert deserves DPOY — the Wolves allow the fewest rim attempts in the league and their defense drops 10 pts/100 when he sits" | analysis | 86% |
| "Jokic reads the second defender perfectly on every dribble handoff, that's why their assist rate is so high" | analysis | 79% |
| "LETS GOOOO that dagger three just sent me I'm screaming" | reaction | 83% |
| "Tatum is wildly overrated and people will realize it eventually" | hot_take | 51% |
| "Trae averages 10 assists but half of them are empty stats on a team going nowhere" | analysis ❌ *(should be hot_take)* | 44% |

**Why the first one is reasonable:** the Gobert comment opens like a hot take ("X deserves DPOY")
but immediately backs it with two specific, checkable claims (fewest rim attempts allowed; a
defensive on/off split). That's exactly my `analysis` definition — opinion framing on top of real
evidence — and the model correctly looked past the framing to the evidence, with high confidence
(86%). The last row is the documented failure mode: a decorative stat pulls a hot take over the
line, and tellingly the model is only 44% sure — its lowest confidence in the table.

---

## Reflection: what the model learned vs. what I intended

I intended the model to learn a **rhetorical** distinction: *is this comment doing the work of an
argument?* What it actually learned is closer to a **lexical** one: *does this comment contain the
vocabulary of arguments?* — stat words, team/scheme nouns, comparison structures. On clean
examples those two things line up, which is why it hits 92.7%. They come apart exactly on the
decorative-stat hot take, and that's precisely where every error landed.

What it overfit to: surface markers of evidence (numbers, "rating", "per 100", scheme terms). What
it missed: the *function* of those markers — whether a stat is load-bearing or ornamental. That
gap is the whole project in one sentence, and it's not really fixable with 186 training examples
because the distinction is subtle enough that even a 70B model and I myself land on opposite sides
of the same borderline comment.

The honest takeaway on fine-tuning: on a task this clean, a strong zero-shot LLM is already at the
ceiling, so fine-tuning a 66M-parameter model didn't *beat* it — it got within two comments while
running locally for free, and it failed in the same place the big model did. That's a useful
result: it tells me the value of fine-tuning here isn't accuracy, it's cost/independence, and that
the remaining errors are a property of the *task boundary*, not of model size.

## Spec reflection

**One way the spec helped:** the warning that ">95% on a hard subjective task" is a red flag saved
me from shipping a bad project. My *first* dataset was too easy — the baseline scored a clean
**100%** and so did the fine-tune. That's a useless result. The spec pushed me to go back, add
surface-ambiguous examples (long rambly hot takes, short stat-free analysis, calm reactions, and
the decorative-stat pairs), and that's what created a real boundary worth analyzing.

**One way I diverged:** the spec frames the baseline as "what you're trying to beat," implying the
fine-tuned model should win. Mine didn't — it lost by two comments. I kept the honest result
instead of tuning the dataset until the fine-tune "won," because the spec also says to run the
comparison honestly and that a fine-tune failing to beat the baseline is itself a finding. The
diverge was: I treated "baseline beats fine-tune" as a legitimate outcome to report and explain,
not a bug to engineer away.

## AI usage

I planned the project myself (community, the three labels, the decorative-stat decision rule, the
metrics, the success bar) and used AI as a tool in a few specific, disclosed places:

1. **Label stress-testing (before annotating).** I gave Claude my three definitions and the
   decorative-stat edge case and asked it to generate ~10 comments sitting *on* the
   analysis/hot_take line. Several were ones I genuinely couldn't classify cleanly, which is what
   convinced me to write the explicit "decorative/cherry-picked stats don't count as evidence"
   rule into the taxonomy *before* labeling 267 comments. I wrote the rule; the AI just produced
   pressure-test cases.
2. **Coding / pipeline scaffolding.** I used AI to help write the local mirror of the notebook
   (so I could produce `evaluation_results.json` and `confusion_matrix.png` without re-running
   Colab) and the `predict.py` / `app.py` interface. I reviewed and ran all of it; the
   hyperparameter fix (epochs/warmup) was my diagnosis after seeing the model collapse to one
   class.
3. **Failure-pattern surfacing.** I pasted my three misclassified comments into an LLM and asked
   for a common theme. It proposed "the model treats any stat as analysis." I verified that myself
   by re-reading the errors and checking confidences — it held up for examples 1 and 2 but *not*
   example 3 (which has no stat), so I corrected the pattern in my writeup to "stat-words **or**
   structural-sounding claims," rather than accept the cleaner-but-wrong version.

**Annotation disclosure:** I did **not** use an LLM to pre-label the dataset. Every one of the 267
labels is my own hand call. The only AI involvement in the data was generating the boundary
stress-test comments in (1).

---

## Stretch features attempted

- ✅ **Deployed interface** — `predict.py` (CLI) and `app.py` (Streamlit). See below.
- ✅ **Confidence calibration** — see below.
- ✅ **Error pattern analysis** — the directional `hot_take`→`analysis` finding above is a
  systematic pattern, not a list of one-offs.

### Confidence calibration

Are the model's confidence scores meaningful? On this test set, yes — directionally clearly,
though n is small (41).

| Confidence bucket | Accuracy | n |
|---|---|---|
| High (≥ 0.80) | **100%** | 23 |
| Low (< 0.60) | 50% | 2 |
| Correct predictions (mean conf) | 0.80 | 38 |
| Wrong predictions (mean conf) | 0.59 | 3 |

Every prediction the model made at ≥80% confidence was correct, and all three errors landed at
0.67 or below. So a high-confidence TakeMeter prediction is trustworthy, and a sub-0.60 score is a
genuine "this one's on the boundary" flag — which lines up perfectly with the decorative-stat
failure mode (the Trae miss came in at 0.44).

## How to run the interface

The interface needs the fine-tuned model in a local `./model` directory. Produce it by running the
notebook (it saves the model) or by training locally, then:

```bash
pip install -r requirements.txt

# Option A — command line
python predict.py "Jokic is the most skilled big to ever play, it's not close"
python predict.py            # interactive loop

# Option B — narrated demo (fixed set of comments, Enter to advance; --auto to roll on its own)
python demo.py

# Option C — web UI
streamlit run app.py
```

> Note: `model/` and `takemeter-model/` are gitignored (256MB+ of weights). Regenerate them from
> the notebook — the repo ships the dataset, code, and evaluation outputs, not the binaries.

## Repo contents

| File | What it is |
|---|---|
| `planning.md` | Pre-data design doc (labels, edge cases, metrics, AI plan) |
| `takemeter_dataset.csv` | 267 hand-labeled r/nba comments (`text`, `label`, `notes`) |
| `copy_of_ai201_project3_takemeter_starter_clean.py` | The Colab notebook (label map + Groq prompt + hyperparameters filled in) |
| `evaluation_results.json` | Metrics for both models (committed from the run) |
| `confusion_matrix.png` | Fine-tuned confusion matrix image |
| `predict.py` / `app.py` / `demo.py` | CLI, Streamlit UI, and narrated demo runner (stretch) |
| `requirements.txt` | Deps for the local interface |

## Demo video

📹 [Watch the demo](https://drive.google.com/file/d/10yZEIuJrO026b0nqQxJw95mjO86b9Raj/view?usp=sharing) — 3–5 min: a few comments classified live with label + confidence, one correct
prediction explained, the Trae decorative-stat miss explained, and a walk through this evaluation
report.
