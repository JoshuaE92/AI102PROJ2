# TakeMeter — Planning

*AI201 · Project 3. Written before I collected/labeled anything, updated as I went.*

This is my working doc. The polished writeup is in the README — this is where I actually
thought through the label boundaries and made decisions before annotating 267 comments.

---

## 1. Community

I'm using **r/nba**. I'm on that sub basically every game night so I already have a feel for
the discourse, which matters a lot for labeling — I can tell when a comment is "arguing" vs
just "saying a thing loudly."

Why it's a good fit for classification: the quality of takes on r/nba is *all over the place*
and the differences are real, not made up. In a single game thread you'll get someone breaking
down a pick-and-roll coverage with on/off numbers, someone yelling "JOKIC IS THE GOAT AND IT'S
NOT CLOSE" with zero backup, and someone just typing "NOOOO" in all caps after a blown lead.
Those are three genuinely different kinds of post and regulars instantly recognize the
difference. That gives me varied, naturally-occurring categories instead of something I had to
invent.

## 2. Labels

Three labels. I'm classifying **how a comment makes its point**, not whether the take is correct
or whether I agree.

**`analysis`** — a structured argument backed by specific, verifiable evidence (a stat, a
tactical/film observation, or a historical comparison). If you stripped out the opinion, the
reasoning would still stand on its own.
- *"Jokic's passing isn't just highlight stuff. The Nuggets run a ton of dribble handoffs
  through him and he reads the second defender perfectly."*
- *"Boston is top 5 in both offensive and defensive rating, and historically teams that hit both
  win the title at a high rate, which is why they're the favorite."*

**`hot_take`** — a bold, confident opinion stated **without** real supporting evidence. The claim
might even be true, but it asserts instead of arguing. A vague or cherry-picked stat thrown in
for flavor does **not** count as evidence.
- *"Tatum is wildly overrated and people will realize it eventually."*
- *"SGA is already a top 3 player in the league right now, period."*

**`reaction`** — an immediate emotional response to a specific game event. Little to no argument;
the comment is a feeling in the moment.
- *"LETS GOOOO Tatum with the dagger three!!! I'm losing my mind"*
- *"bruh that travel call was insane the refs are robbing us"*

Why these distinctions matter to the community: r/nba constantly polices its own discourse —
"this is a hot take with no substance," "actual analysis for once," "ratio'd reaction comment."
The three buckets line up with how people there already talk about each other's posts.

## 3. Hard edge cases

The boundary I'm worried about is **`analysis` vs `hot_take`**, specifically the *decorative-stat*
case: a comment that cites a number but uses it for effect rather than to actually reason.

> *"LeBron is overrated — his playoff win rate against top-seeded opponents is below .500."*

Cites a stat, so it *looks* like analysis, but the stat is cherry-picked and the framing is
accusatory — it's there to sound credible, not to build an argument.

**Decision rule:** If the evidence is specific and would support the claim even with the opinion
framing removed → `analysis`. If the evidence is vague, cherry-picked, or decorative (just enough
to sound smart) → `hot_take`. The `reaction` vs the other two is usually easy — if the comment is
reacting to a thing that *just happened* and is mostly emotion, it's `reaction` even if there's a
sliver of opinion in it.

I'll keep a running list of every comment that made me hesitate (the three I'll write up in the
README live in section 7 below).

## 4. Data collection plan

- **Source:** public r/nba comments — game threads, post-game threads, and a few of the
  daily/moderated discussion threads. Public only, no DMs or private servers.
- **Target:** ~250+ comments, roughly balanced across the three labels (aiming for at least ~30%
  each, definitely keeping any single label under the 70% red line from the spec).
- **If a label is underrepresented:** `reaction` and `hot_take` are everywhere; real `analysis`
  is rarer, so if I'm short on a label after the first pass it'll be `analysis` and I'll go
  hunting in post-game film/breakdown threads where the good arguments live.
- **Format:** one CSV, columns `text`, `label`, `notes`. The notebook does the 70/15/15 split.

## 5. Evaluation metrics

Accuracy alone isn't enough here because (a) I want the classes roughly balanced but they won't
be perfectly even, and (b) accuracy hides *which* boundary the model fails on, and that boundary
is the whole point of the project.

- **Overall accuracy** — headline number, and the fair head-to-head vs the baseline.
- **Per-class precision / recall / F1** — this is the one I actually care about. I expect
  `reaction` to be easy and the `analysis`↔`hot_take` line to be hard, so I want to see whether
  one class's F1 tanks while the others look fine.
- **Confusion matrix** — to confirm the *direction* of the errors. My hypothesis is the model
  will over-predict `analysis` whenever a `hot_take` contains a number.

## 6. Definition of success

This is a "help a mod triage discourse quality" tool, not a high-stakes classifier, so I don't
need perfection.

- **Good enough to be useful:** ≥ 80% overall accuracy *and* every class above ~0.70 F1 (no class
  collapses), with errors that are *explainable* rather than random.
- **Genuinely useful:** beats the zero-shot LLM baseline, or at least matches it while running
  locally for free. Honestly, if a 70B model nails this zero-shot, that's a finding too — it tells
  me the task isn't hard enough to *need* a fine-tune, and I'd say so.
- I will **not** trust a > 95% score on a subjective task without checking for leakage or
  too-easy labels first (per the spec's warning).

---

## AI Tool Plan

There's no app to build here, so AI helps in three specific spots:

1. **Label stress-testing (before annotating):** I gave Claude my three definitions + the
   decorative-stat edge case and asked it to generate ~10 comments that sit *on* the
   analysis/hot_take line. The first version of my taxonomy was too clean, so I used these
   boundary cases to add the "decorative stat doesn't count as evidence" rule explicitly. (See
   section 3.)
2. **Annotation assistance:** I am **not** bulk-pre-labeling with an LLM — I want to stay close to
   the data and the boundary calls are the whole point. AI's role on annotation was only the
   stress-test generation above, which I then labeled myself by hand.
3. **Failure analysis:** After the run I'll paste the misclassified comments into Claude and ask
   it to look for a common pattern (length? sarcasm? a specific label pair?), then **verify each
   pattern myself by re-reading the examples** before it goes in the README. I won't take a
   claimed pattern on faith.

*Update log:* added the decorative-stat hard cases and the calm/lowercase `reaction` cases after
my first dataset was too easy (a 70B baseline aced it). Bumped training epochs 3→8 / warmup 50→10
after the default settings under-trained the model. Both documented in the README.
