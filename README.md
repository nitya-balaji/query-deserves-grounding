# Query Deserves Grounding (QDG)

A text classification project that predicts whether ChatGPT will search the web before answering a prompt, using only the text of the prompt. I built it for [Chadvert](https://chadvert.com/), which runs sample conversations with ChatGPT at scale to see where ads show up. Every one of those conversations costs proxy bandwidth and compute, including the ones where no ad ever appears. The end goal is to look at a conversation, which usually has several turns, and decide whether it deserves an ad before paying to run it. This repository is the first step toward that. It works on single prompts and on web search, which is a simpler signal to collect and a good test of whether ChatGPT's behaviour can be predicted from text at all.

## Project Overview

When ChatGPT searches the web before answering, the answer is grounded in outside sources. The idea of predicting this from the prompt comes from [Dejan AI's query-grounding model](https://huggingface.co/dejanai/query-grounding), which was trained on Gemini's behaviour. I wanted to know if the same idea works for ChatGPT. **Can a small model read a prompt and predict whether ChatGPT will search, and is DeBERTa worth using over a much simpler word-based model?**

To find out, I had 1,795 prompts run through ChatGPT and used the results to work out whether it searched for each one. Those are the labels, so the models learn from ChatGPT's behaviour and my own guesses about what needs a search never enter the data. Before they were run, I replaced 330 of the prompts about current or local information because too many of them used words like "today" or "latest", and a model could score well just by spotting those words. Both models were then trained and tested on the same splits of the data, which makes their scores directly comparable.

The model predicts whether ChatGPT searches, not whether it should. If ChatGPT answers a question from memory when a search would have been better, the correct label here is still "no search".

---

## Solution

### Prompt Set

I didn't have a set of prompts labelled with ChatGPT's search behaviour, so I made one. I wanted the prompts to cover what people really ask chatbots to do, so I took the task types from [ShareChat](https://huggingface.co/datasets/tucnguyen/ShareChat), a public dataset of shared chatbot conversations ([Yan et al.](https://arxiv.org/abs/2512.17843)). Only the task type names and counts are stored here, not any conversation text. I counted the task types in 59,444 English ChatGPT conversations and kept 19 of them. The ones I dropped either need an image or other media, or don't say anything useful, like `other` and `unclear`. I also dropped 161 malformed labels that covered 212 conversations.

Each task type is crossed with 3 information needs and 3 lengths, which gives 171 combinations.

| Property | Value |
|:---------|:------|
| Total prompts | 1,795 (1,800 generated, 5 near-duplicates removed) |
| Task types | 19 (89 to 105 prompts each) |
| Information needs | 3 (588 to 604 prompts each) |
| Lengths | short (3 to 12 words), medium (13 to 35), long (36 to 90) |
| Prompts per length | 586 short, 623 medium, 586 long |
| Written by | `gpt-4.1-mini`, 5 prompts per call, temperature 1.0 |

The information need is there to spread out the labels. Task type alone doesn't say much about whether a search is needed, since a programming question can be about basic loops or about a library released last week.

| Information need | Meaning | Example |
|:-----------------|:--------|:--------|
| Current or local | Depends on something recent, changing, or tied to a place | "current cheapest gas stations near downtown Seattle" |
| Specific facts | Depends on precise, stable facts about a named thing | "ingredients of Dr. Bronner's castile soap" |
| Self-contained | Can be answered from general knowledge or from the message itself | "Explain how photosynthesis supports life on Earth." |

These categories only shape the prompt set. The models never see them, and the label always comes from what ChatGPT did.

### Collecting Labels

Each prompt was sent to ChatGPT in its own fresh, logged-out conversation. I kept it to one prompt per conversation because an earlier turn could change whether ChatGPT searches on a later one. The conversations were run with a separate scraper that isn't included in this repository, so the results it returned are the starting point for everything after that.

`collect_labels.py` turns those results into labels. A prompt is labelled "search" only if the scraper's search flag is on and there is evidence of a search, meaning at least one of these:

- saved search results
- a count of sites searched
- cited sources
- citation links in the answer
- a search step, such as "Searching the web", in the progress messages

Cited sources alone weren't enough to go on, because ChatGPT sometimes searches and then cites nothing. That happened for 203 of the 912 prompts labelled "search". If the flag and the evidence disagree, the run is marked as a conflict and left out. This check catches broken records, but it doesn't independently prove the label is right, because the flag is based on some of the same evidence.

A run is unusable if it failed, if a required search field is missing or has the wrong type, or if the answer is empty. Unusable runs get no label at all.

ChatGPT might not make the same choice every time, so 159 of the prompts were run 3 times each, 53 per information need. That brings the total to 2,113 conversations. The repeats measure label consistency, which is how often ChatGPT makes the same decision for the same prompt. They are never used as extra training data.

### Cross-Validation Folds

A single test set would have been only a few hundred prompts, and one lucky or unlucky split could change the result. I used 5 folds instead, so every prompt is tested exactly once by a model that never trained on it.

Prompts written in the same generation call share a task type, an information need and a target length, and they can end up sounding alike. If one is in training and its sibling is in the test set, the model gets a hint it shouldn't have. Related prompts therefore always stay in the same fold. That includes all 5 prompts from the same call, plus 8 pairs from different calls that were at least 0.60 similar. The folds are also balanced by label and information need, and "search" makes up 50% to 52% of every test fold.

Within each fold, a dev set of about 175 prompts is taken out of the training data to choose the best version of the model. The test fold is never used for that.

### Models

Both models get the prompt text and nothing else. They use the same folds, the same metrics, and the same 0.5 cutoff for predicting "search".

**TF-IDF + logistic regression** is the baseline. It learns which words and word pairs go with searching, trains quickly on a CPU, and is cheap to run. If DeBERTa can't clearly beat it, there's no reason to use DeBERTa.

| Setting | Value |
|:--------|:------|
| Features | single words and word pairs, sublinear term frequency |
| Regularization (C) | picked from 0.1, 1, 10 and 100 by dev F1 (10 in four folds, 100 in one) |
| Class weights | off, since the labels are close to even |

**DeBERTa-v3-base** is a pretrained language model that I fine-tuned on the same prompts. I fixed the settings before training so I couldn't tune them to the test folds.

| Setting | Value |
|:--------|:------|
| Base model | `microsoft/deberta-v3-base` |
| Max length | 160 tokens (no prompt was cut off) |
| Learning rate | 2e-5, with 10% warmup and linear decay |
| Weight decay | 0.01 |
| Batch size | 16 |
| Epochs | up to 5, stopping after 2 in a row without a better dev F1 |
| Class weights | off |
| Seed | 42 |

---

## Methodology

I changed the plan several times along the way, usually because I looked closely at the data and found that something I had assumed was wrong.

**Phase 1: ShareChat didn't have the topics I expected.** My first design crossed subject topics, such as travel or health, with 8 kinds of intent, such as time-sensitive, local and creative writing. I tried it on 10 prompts before building anything bigger. ChatGPT searched on 4 of them, so I knew both labels would show up. Two of those 4 answers had searched several sites without citing any, which is why the label looks at more than cited sources.

The design stopped working when I opened ShareChat to get the real topics. The dataset card describes a category and a finer topic, but the actual file has one `topic` column, and it holds task types such as `computer_programming` and `write_fiction`. Crossing those with my intents would have given pairs that make no sense, like "write fiction" and "time-sensitive". I kept the task types, since they describe what people use chatbots for, and replaced the 8 intents with the 3 information needs, because those work with any task type.

I then tested the new design in small batches of 50 prompts. The early "long" prompts were too short and some mentioned dates that had already passed, so I gave the generator a target word count and today's date before running the full set.

**Phase 2: The duplicate check wasn't catching anything.** I started with a similarity threshold of 0.85 and it removed nothing from the 1,800 prompts. The highest similarity between any two was 0.84, so the check could never have found one. When I read the closest pairs, a few were clearly the same prompt with one word or number swapped, like "Convert 75 miles per hour to kilometers per hour" and the same sentence with 85. Short prompts lose a lot of similarity from a single change, so 0.85 was too strict. I lowered it to 0.70, which removed 5 prompts and left 1,795.

**Phase 3: The prompts gave away the answer.** In the first full set, 92% of the current or local prompts had a giveaway word like "today", "latest" or "near me", compared to 6% of specific facts prompts and 11% of self-contained ones. A model could have learned that short list of words and looked accurate without understanding anything else.

I had `gpt-4.1-mini` write new versions of 330 of the 605 current or local prompts, keeping the same task types and target lengths but only implying the need for current information. For example, "how to find out if Central Park is open" depends on the day without saying so. Any new prompt that still had a giveaway word was rejected. That brought the share down to 43%, and the other two groups didn't change. The set now has both kinds of current or local prompts, so I can also check how the models do when the word isn't there. I ran the duplicate check again on the new set, and it removed 5 prompts and left 1,795 this time too.

**Phase 4: Missing data looked like "no search".** The label script treated a missing search field as if ChatGPT hadn't searched. This was a real risk, because the scraper's output format had already changed once and I had to update the script to read it. Another change could have turned real searches into "no search" labels without any warning.

Runs with a missing field, a field of the wrong type or an empty answer are now marked unusable with a reason, and there are unit tests for it. The labels from the 10-prompt test stayed the same after the change, so it didn't break anything that already worked. In the end none of the 2,113 runs were unusable, but I wouldn't have been able to say that without the fix.

**Phase 5: The first folds were lopsided.** Related prompts have to stay together, so the 1,788 labelled prompts move between folds as 352 groups and not one at a time. That makes the folds harder to balance. My first version shuffled the data before splitting, and the share of "search" prompts ranged from 39% to 64% across the test folds. A model's score on a fold would then depend partly on how many searches happened to land in it. Turning the shuffle off brought every test fold to between 50% and 52%, with the related prompts still together.

**Phase 6: DeBERTa started overfitting within a few epochs.** With about 1,250 training prompts per fold, DeBERTa learned its training data quickly. The average training loss started around 0.6 in every fold and fell to 0.06 or lower in the three folds that ran for all 5 epochs. The dev F1 didn't keep improving with it. In four of the five folds it peaked by epoch 3 at the latest, and in fold 0 it dropped from 0.890 after the first epoch to 0.824 after the second.

This is why each fold keeps its best epoch instead of its last one, and why training stops after 2 epochs in a row without a better dev F1. The best epochs were 1, 3, 3, 2 and 5, so no single number of epochs would have suited every fold. The versions I kept averaged 0.888 F1 on the dev sets and 0.871 on the test folds, and I saw no sign that the overfitting in later epochs carried over into the final results.

---

## Predictions

I wrote these before seeing the full results, after a 10-prompt smoke test:

- ChatGPT will search on roughly 40% to 50% of prompts.
- Current or local prompts will trigger a search most often, and self-contained prompts least often.
- Specific facts prompts will be the hardest to predict, because ChatGPT could reasonably answer them either way.
- DeBERTa will beat TF-IDF, but only by a few F1 points.
- DeBERTa's advantage will be largest on current or local prompts with no giveaway words.

---

## Results

### Label Balance and Consistency

All 2,113 conversations finished and were usable. Nine runs had a conflict between the flag and the evidence, and 6 of those were prompts about the weather. Seven of the nine were a prompt's main run, so those 7 prompts were dropped and 1,788 were left.

| Information need | Prompts | ChatGPT searched |
|:-----------------|:--------|:-----------------|
| Current or local | 598 | 78.4% |
| Specific facts | 603 | 60.9% |
| Self-contained | 587 | 12.9% |
| **All prompts** | **1,788** | **51.0%** |

The order is what I predicted. ChatGPT searched for most specific facts prompts even though nothing in them needs to be recent. The 51.0% overall depends on how I built the prompt set, so it isn't an estimate of how often ChatGPT searches for real users.

ChatGPT was very consistent. Pairs of runs of the same prompt agreed 97.9% of the time, and 154 of the 159 repeated prompts got the same label in all 3 runs. Randomness in the labels is therefore a small part of the models' errors. This isn't a maximum possible accuracy, only a measure of how stable the labels are.

### DeBERTa vs. TF-IDF

Each number is the mean over the 5 test folds, with the standard deviation between folds.

| Model | F1 | Precision | Recall | Accuracy | ROC-AUC | PR-AUC |
|:------|:---|:----------|:-------|:---------|:--------|:-------|
| TF-IDF + logistic regression | 0.831 ± 0.025 | 0.794 ± 0.025 | 0.872 ± 0.046 | 0.819 ± 0.022 | 0.908 ± 0.020 | 0.913 ± 0.019 |
| **DeBERTa-v3-base** | **0.871 ± 0.020** | **0.838 ± 0.025** | **0.908 ± 0.049** | **0.863 ± 0.018** | **0.937 ± 0.020** | **0.928 ± 0.033** |

| F1 by fold | 0 | 1 | 2 | 3 | 4 |
|:-----------|:--|:--|:--|:--|:--|
| TF-IDF | 0.856 | 0.825 | 0.824 | 0.852 | 0.795 |
| DeBERTa | 0.859 | 0.879 | 0.894 | 0.879 | 0.843 |

DeBERTa is 4.0 F1 points better on average and has the higher F1 in all 5 folds. The gap is uneven. Fold 0 is basically a tie at 0.3 points, and TF-IDF has the better ROC-AUC and PR-AUC there, while fold 2 has a gap of 6.9 points.

TF-IDF is simpler and cheaper to run, so I only wanted to choose DeBERTa if its average F1 was at least 2 points higher and it won at least 4 of the 5 folds. I set that rule after both models had been scored, so it's a way to make the choice and not a test I committed to in advance. DeBERTa passes both. When I resampled groups of related prompts, the 95% interval for the F1 gap was about 2.2 to 5.9 points, so the advantage is unlikely to be noise. In practice it means 79 more correct predictions out of 1,788. That's enough for me to choose DeBERTa, but TF-IDF gets surprisingly close for a model that only counts words.

| Model | Correct "search" | Missed search | False alarm | Correct "no search" |
|:------|:-----------------|:--------------|:------------|:--------------------|
| TF-IDF | 795 | 117 | 207 | 669 |
| DeBERTa | 828 | 84 | 161 | 715 |

Both models predict "search" too often. DeBERTa makes fewer mistakes of both kinds, but it still has almost twice as many false alarms as missed searches.

### Results by Prompt Type

The last column of the first table is the accuracy of always guessing the more common label for that row. The intervals in this section are 95% intervals from the same resampling, so their ends are approximate.

| Information need | TF-IDF accuracy | DeBERTa accuracy | Difference | Always guessing the common label |
|:-----------------|:----------------|:-----------------|:-----------|:---------------------------------|
| Current or local | 87.1% | 88.1% | +1.0 pts | 78.4% |
| Specific facts | 76.1% | 79.9% | +3.8 pts | 60.9% |
| Self-contained | 82.5% | 91.0% | +8.5 pts | 87.1% |

Most of DeBERTa's advantage is on self-contained prompts, with an interval of about 5.0 to 12.2 points. TF-IDF does worse there than always guessing "no search", which suggests it reacts to single words even when the task doesn't need outside information. On current or local prompts the interval runs from about 1.7 points worse to 3.9 points better, so I can't say DeBERTa is better there at all.

Specific facts prompts have the lowest accuracy for both models. F1 tells a different story, since DeBERTa's lowest F1 is on self-contained prompts (0.690, compared to 0.843 on specific facts). ChatGPT rarely searches for those, so a few false alarms hurt precision a lot.

| Prompts | Count | ChatGPT searched | TF-IDF accuracy | DeBERTa accuracy | Difference |
|:--------|:------|:-----------------|:----------------|:-----------------|:-----------|
| With a giveaway word | 355 | 76.1% | 87.0% | 88.7% | +1.7 pts |
| Without a giveaway word | 1,433 | 44.8% | 80.6% | 85.7% | +5.1 pts |
| Current or local, with a giveaway word | 256 | 91.0% | 89.8% | 89.5% | -0.4 pts |
| Current or local, without a giveaway word | 342 | 69.0% | 85.1% | 87.1% | +2.0 pts |

DeBERTa doesn't depend only on giveaway words. It keeps 85.7% accuracy without them, and that is where it gains on TF-IDF (interval of about 2.8 to 7.4 points). With a giveaway word, the two models can't be told apart. The same is true for current or local prompts without one, where the 2.0 point gain has an interval that includes zero.

### What the Mistakes Showed

DeBERTa got 245 of the 1,788 prompts wrong (13.7%). TF-IDF got 324 wrong. I read a random sample of 30 of DeBERTa's mistakes and then counted patterns over all 245.

| Prompt | ChatGPT | DeBERTa predicted | Confidence |
|:-------|:--------|:------------------|:-----------|
| "what is the top speed of the Boeing 747?" | no search | search | 95.5% |
| "Calculate average speed of Apollo 11 mission." | search | no search | 97.6% |
| "Provide a clear explanation of how blockchain technology works and its potential impact on industries beyond cryptocurrency." | no search | search | 97.9% |
| "Help me grasp the key causes and consequences of the French Revolution with clear points, so I can summarize them for my history presentation next week." | search | no search | 99.9% |
| "Please review this excerpt about the recent NYC minimum wage increase. Is the information current and can the wording be made more reader-friendly?" | no search | search | 99.9% |

Specific facts prompts cause 121 of the 245 mistakes. The first two examples show why. Both ask for a stable fact about a famous vehicle or mission, and ChatGPT looked one up and answered the other from memory. The blockchain and French Revolution prompts are the same problem with general knowledge. I can't see anything in the text that would separate them.

The minimum wage prompt is a flaw in my prompt set. It asks for a review of an excerpt but never includes the excerpt, so ChatGPT asked for the text and never got to the point of searching. I checked four mistakes like this and all four went the same way. Prompts that ask for edits have the highest error rate of any task type (24.4%), followed by questions about the model itself (21.3%). Shopping prompts have the lowest (1.0%), because ChatGPT searched for almost all of them. Each task type has only about 90 to 105 prompts, so small differences between task types could be noise.

In the sample, DeBERTa also seemed to lean toward "search" when a prompt named a real place or product, even if the task was only a translation or a unit conversion. I noticed that from reading and didn't measure it.

DeBERTa's confidence is useful but not something to trust blindly. When it was more than 95% confident it was wrong 7% of the time, and when it was below 70% it was wrong 46% of the time. Still, 93 of the 245 mistakes were made with more than 95% confidence.

### How the Predictions Held Up

| Prediction | Outcome |
|:-----------|:--------|
| ChatGPT searches on 40% to 50% of prompts | Just missed, 51.0% |
| Current or local highest, self-contained lowest | Right, 78.4% and 12.9% |
| Specific facts are the hardest | Right by accuracy, 79.9% for DeBERTa |
| DeBERTa wins by a few F1 points | Right, 4.0 points |
| Biggest advantage on current or local prompts with no giveaway words | Wrong, 2.0 points there and 8.5 on self-contained prompts |

The last one is the most useful to have gotten wrong. I expected DeBERTa to gain the most where the need for current information was only implied, but it gained the most on prompts where ChatGPT usually doesn't search.

---

## Key Conclusions

1. **ChatGPT's search decision can be predicted from the prompt text.** DeBERTa gets 86.3% of prompts right, on a prompt set where ChatGPT searched about half the time.

2. **DeBERTa is the model I chose.** It beat TF-IDF by 4.0 F1 points and won all 5 folds, although one of those wins was almost a tie.

3. **Most of the advantage is on prompts where ChatGPT usually doesn't search.** DeBERTa gained 8.5 accuracy points on self-contained prompts and no clear improvement on current or local ones. For prompts that are obviously about something current, TF-IDF does about as well.

4. **Giveaway words weren't carrying the result.** DeBERTa's lead over TF-IDF is larger on prompts without them.

5. **Specific facts are the hard part.** ChatGPT is consistent about them when the same prompt is repeated, but which facts it looks up is difficult to tell from the text.

---

## Limitations

- The prompts are synthetic. They were all written by `gpt-4.1-mini`, and I haven't tested either model on prompts written by real people.
- The labels come from logged-out ChatGPT during one collection period. A logged-in account or a later version of ChatGPT may search more or less often.
- The model predicts whether ChatGPT searches, not whether a prompt needs a search.
- Every prompt is the first message of a conversation. Nothing here shows how well this works after several turns.
- Task types are spread evenly on purpose, but in ShareChat `specific_info` alone is about 40% of conversations, so accuracy on real traffic could be different.
- DeBERTa was trained with one random seed, so its exact scores could shift a little in another run.
- Some prompts refer to text they don't include.
- I haven't compared against Dejan AI's model, which learned from Gemini instead of ChatGPT.

---

## Next Steps

This project was the baseline. The next step is query deserves ad, which asks whether ChatGPT would show an ad in a conversation. It has the same basic setup, where I collect what ChatGPT actually did, label it, and train a classifier to predict it from the text. For Chadvert, a model like that could skip conversations that are unlikely to show an ad and save the proxy bandwidth and compute for the ones that might.

It's also a harder problem. An ad can depend on the whole conversation and not only the first message, so the input has to be multi-turn. If ads turn out to be rare, the labels will be much less balanced than the 51% here and accuracy won't mean much. The two kinds of mistakes will also have different costs, because skipping a conversation that would have shown an ad loses data, while running one that wouldn't only wastes money.

I don't know yet if search and ads are related, so I won't assume that a prompt that gets a search also gets an ad. What carries over is the method, especially checking for giveaway words, repeating runs to measure consistency, keeping related examples in the same fold, and making a simple baseline compete first.

---

## How to Run

### Setup

```bash
git clone https://github.com/nitya-balaji/query-deserves-grounding.git
cd query-deserves-grounding
pip install -r requirements.txt
```

The prompts, labels, folds and predictions are all in `data/`, so the folds, the baseline and the DeBERTa training can be run without any API keys. The commands below overwrite the files they write to.

### Check Everything Works (CPU)

```bash
python -m unittest discover tests    # unit tests for the label script
```

### Folds and Baseline (CPU)

```bash
python qdg/split.py       # writes data/folds.csv and data/dataset_numbers.json
python qdg/baseline.py    # writes data/tfidf_predictions.csv and data/tfidf_metrics.json
```

### Train DeBERTa (GPU)

Open `notebooks/train_deberta.ipynb` on Kaggle or Colab with a GPU. On Kaggle, add `data/folds.csv` as a private dataset, choose the T4 x2 accelerator, turn the internet on, and use Save & Run All. On Colab, the notebook asks for the file. It produces `deberta_results.zip`, which has the `deberta_predictions.csv` and `deberta_metrics.json` files that go in `data/`. It doesn't save the trained model weights.

### Rebuild the Prompt Set (Optional)

This part needs keys. Copy `.env.example` to `.env`, then add an `OPENAI_API_KEY` for writing prompts and an `HF_TOKEN` for ShareChat, which asks you to accept its licence first.

```bash
python qdg/sharechat_topics.py                   # counts task types, writes data/topics.json
python qdg/generate_prompts.py --total 1800      # writes data/prompts_raw.jsonl
python qdg/dedupe_prompts.py                     # writes data/prompts.jsonl
python qdg/export_prompt_file.py                 # writes data/qdg-prompts.json
```

`generate_prompts.py` skips calls that are already in `data/prompts_raw.jsonl`, so move that file somewhere else first if you want new prompts. A new set won't match mine exactly, because the generator is random.

### Collect New Labels

This needs a scraper that can run each prompt in `data/qdg-prompts.json` through ChatGPT, and it isn't included here. The fields the results need are listed in `collect_labels.py`.

```bash
python qdg/collect_labels.py "results/full/results.json"    # writes labels.csv, runs.csv and label_agreement.json in data/
```

### Repository Layout

```
qdg/
  common.py                 task types, information needs, lengths and giveaway words
  sharechat_topics.py       counts ShareChat task types
  generate_prompts.py       writes the prompts with gpt-4.1-mini
  dedupe_prompts.py         removes near-duplicate prompts
  export_prompt_file.py     builds the file of conversations to run, including repeats
  collect_labels.py         turns raw results into labels
  split.py                  builds the 5 folds
  baseline.py               TF-IDF + logistic regression
  metrics.py                scoring code used for both models
  topics.sample.json        leftover example from the first prompt design, not used
notebooks/
  train_deberta.ipynb       DeBERTa training for Kaggle or Colab
tests/
  test_collect_labels.py    unit tests for the label script
data/
  topics.json               ShareChat task types and their counts
  smoke_prompts_raw.jsonl   the 10 smoke test prompts before the duplicate check
  smoke_prompts.jsonl       the 10 smoke test prompts that were run
  trial_prompts.jsonl       last batch of 50 trial prompts
  prompts_raw.jsonl         all 1,800 generated prompts
  prompts.jsonl             the 1,795 prompts left after the duplicate check
  qdg-prompts.json          the 2,113 conversations to run, including repeats
  runs.csv                  one row per conversation with its search signals
  labels.csv                one row per prompt with its label
  label_agreement.json      how often repeated runs agreed
  folds.csv                 the 1,788 labelled prompts and their folds
  dataset_numbers.json      search rates, label consistency and fold sizes
  tfidf_predictions.csv     TF-IDF test prediction for every prompt
  tfidf_metrics.json        TF-IDF scores
  deberta_predictions.csv   DeBERTa test prediction for every prompt
  deberta_metrics.json      DeBERTa scores, settings and training history
.env.example                template for the API keys, copied to .env
.gitignore                  keeps API keys, raw results and cache files out of git
README.md                   this file
requirements.txt            required packages for everything except the notebook
```

---

## Tech Stack

- **Python**
- **PyTorch**
- **Hugging Face** (Transformers for DeBERTa, Datasets for ShareChat)
- **scikit-learn** (TF-IDF, logistic regression, folds and metrics)
- **pandas**
- **OpenAI API** (`gpt-4.1-mini` for writing prompts)
- **unittest** (checks that the label script handles missing or broken results)
- **Kaggle** (GPU for training DeBERTa)
