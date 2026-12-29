# Can you build a news sorter with Hugging Face on a laptop CPU? A challenge you can repeat.

In November and December, our team worked through a hands-on NLP challenge built around Hugging Face. The goal: route short news texts to one of four topics (World, Sports, Business, Sci/Tech) and find out which approach gives the best accuracy for the least effort. Everything runs on an ordinary laptop with no GPU, and you can repeat the whole challenge yourself.

## What the challenge looks like

The challenge uses the public AG News dataset (`fancyzhx/ag_news` on the Hugging Face Hub). It comes in four levels, so you can choose how much help you want:

1. **Overview.** The challenge in a nutshell. Try to solve it on your own first.
2. **Structured steps.** A step-by-step plan that explains what to do.
3. **Detailed beginner guide.** A walkthrough that explains how to do each step, line by line.
4. **Reference solution.** A complete set of plain Python scripts you can copy and run.

Stuck? Go one level deeper, get unblocked, then return to the level you were on.

The expected effort is about 4 to 6 hours. You need Python 3.10 or newer and a terminal. No Jupyter notebook is required. You run plain scripts with `python my_script.py`, and the results go into CSV files and PNG charts.

## The three approaches

You compare three ways of classifying the same texts.

**A. Zero-shot classification.** A natural language inference model (`cross-encoder/nli-distilroberta-base`) checks whether each news text supports a sentence such as "This example is about sports." You train nothing.

**B. Sentence embeddings plus logistic regression.** A pre-trained encoder (`sentence-transformers/all-MiniLM-L6-v2`) turns each text into a vector of 384 numbers. A simple logistic regression learns to map those vectors to topics. The encoder stays frozen.

**C. Fine-tuning DistilBERT (optional).** The whole `distilbert-base-uncased` model is trained on your labelled examples for one epoch, and all of its weights change.

The challenge sets the constraints. Use 2,000 training texts and 500 test texts, and measure accuracy, macro-F1, a confusion matrix, and speed for each approach on the same test set.

## What you hand in

- Python scripts that run end to end, ideally with one command: `python run_all.py`.
- A short `REPORT.md` with your hypothesis, the errors you analysed, and the results.
- A results table comparing the approaches.
- A recommendation of at most 150 words: which approach would you deploy, and why?
- A 5-minute walkthrough for your team.

## Our results

Our team's run gave these numbers:

| Approach | Accuracy | Macro-F1 | Seconds per 100 texts | Training time |
|---|---|---|---|---|
| A. Zero-shot | 70.6% | 0.688 | 49 | none |
| B. Embeddings + logistic regression | 85.0% | 0.852 | 3.9 | 43 s |
| C. Fine-tuned DistilBERT | 86.4% | 0.866 | 5.1 | 772 s (about 13 min) |

Your numbers will differ by a few points. Timings depend on your laptop, and an earlier run of the naive version gave 73% for zero-shot and 85% for B. If your results land in the same range, the challenge worked as intended.

## What we found

**Zero-shot depends heavily on wording.** With the bare labels "World", "Sports", "Business" and "Sci/Tech", accuracy was 56%. With descriptive labels such as "sports and athletes" or "business, finance and economy", it rose to 74%. Try different wordings yourself. It is the cheapest experiment in the challenge, and it teaches more than any other step.

**Embeddings learn fast.** With 100 labelled examples, approach B reached 78.8%. With 500, it reached 84.4%. With 2,000, it reached 85.0%. Most of the gain came from the first few hundred labels.

**Many errors come from ambiguous texts.** A story about China's inflation slowing was labelled World, and the model predicted Business. An obituary of a baseball player was labelled World, and the model predicted Sports. Some errors are model failures. Others show that the topic labels overlap, so a person could argue for either answer. The challenge asks you to analyse errors for exactly this reason.

## Our recommendation

We would deploy approach B.

It reaches 85% with a few hundred labelled examples, trains in under a minute on a laptop, and predicts in about 40 milliseconds per text. Fine-tuning reached 86.4%, which is 1.4 points higher. On 500 test texts, that gap is 7 examples. The margin of error on a score near 85% is about 3 points, so the gap is not clearly real.

Fine-tuning costs about 13 minutes per training run and more work to maintain. It makes sense once you have a large labelled set and need every point of accuracy.

Zero-shot is useful when you have no labels yet. Pick the label wording with care, and expect to pay for it at prediction time: four model calls per text, about 49 seconds per 100 texts in our run.

## Repeat the challenge

1. Read Level 1 and try the task without help for at least an hour.
2. Set up a virtual environment and install the libraries listed in Level 4. Install the CPU build of PyTorch, which is smaller and faster to install than the GPU build.
3. Use Level 2 or Level 3 when a step blocks you.
4. Run the scripts. The naive reference solution takes about 10 minutes without the fine-tuning step, and 25 to 40 minutes with it. The first run takes longer because the models download.
5. Compare your table with ours, then write your recommendation and your error analysis.

## Lessons for your own projects

- Compare approaches on the same held-out texts, and leave the test set untouched until the end.
- Start with the cheapest approach that meets your target accuracy.
- Test label wording if you use zero-shot. Bare category names performed far worse than descriptive ones.
- Read the errors. Some "failures" are label problems, and fixing them can matter more than changing the model.

What approach would you choose for a text routing problem like this? If you try the challenge, I would like to hear which level you started at and where you got stuck.

#MachineLearning #HuggingFace #NLP #DataScience
