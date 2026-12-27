# Conformal prediction for LLMs on medical questions

A language model can be wrong and still look sure. On medical questions this is a problem.

**Conformal prediction** changes the output. Instead of one answer, the model returns a *set* of answers that contains the correct one 95% of the time, on average. A weaker model gets larger sets. So coverage is fixed, and the size of the sets shows how useful the model is.

This project tests three open models on 4,183 multiple-choice questions with 4 options, and asks two questions.

## 1. At the same 95% coverage, which model gives the smallest sets?

**It depends on the prompt.** Qwen has the smallest sets with the chat prompt, Llama with the plain prompt. Mistral is last with both.

| Model (8-bit) | Set size, chat | Set size, plain | Accuracy, chat | Accuracy, plain |
|---|---|---|---|---|
| Qwen-2.5-7B | **3.01** | 3.03 | 55.5% | 56.0% |
| Llama-3-8B | 3.13 | **2.82** | 52.3% | 59.1% |
| Mistral-7B | 3.62 | 3.49 | 41.0% | 45.0% |

Average coverage is between 95.0% and 95.1% in all six cases.

The chat prompt was chosen as the main comparison before seeing the results. With it, Llama's sets are larger than Qwen's by 0.11 options (95% interval 0.05 to 0.19), and Mistral's by 0.60 (0.55 to 0.67). For the plain prompt, no interval was computed between models.

About 3 options out of 4 is still a lot: the sets are reliable, but often not very informative.

![Coverage and set size for each run](results/figure_2_conformal.png)

## 2. Can the threshold chosen in 8-bit be used in 4-bit?

**Coverage did not drop, but the sets became larger than needed. It is better to recalculate the threshold.**

| Model (4-bit, chat) | Coverage, reused | Coverage, recalculated | Set size, reused | Set size, recalculated | Extra options (95% interval) |
|---|---|---|---|---|---|
| Qwen-2.5-7B | 98.0% | 95.0% | 3.40 | 3.05 | 0.34 (0.29 to 0.40) |
| Llama-3-8B | 95.9% | 95.1% | 3.24 | 3.14 | 0.10 (0.04 to 0.16) |
| Mistral-7B | 96.6% | 95.1% | 3.71 | 3.61 | 0.10 (0.07 to 0.12) |

"Reused" means the 8-bit threshold. It has no 95% guarantee: here coverage went up, in another case it could go down.

## Method

- **Data:** [MedMCQA](https://huggingface.co/datasets/openlifescienceai/medmcqa), validation set. The questions are not copied here.
- **Probabilities:** the model's scores for A, B, C, D as the next token, turned into 4 probabilities.
- **Prompts:** "chat" uses each model's chat format with an instruction. "Plain" is only the question, the options and `Answer:`.
- **Sets:** split conformal prediction, score `1 - p`. 30% of the questions set the threshold, 70% test it. Averages over 1,000 random splits.
- **Checks:** 95% intervals with 1,000 bootstrap draws of the questions, tests in the notebook, and the same sets as the `crepes` library.

## How to run

Notebook: [notebooks/full_run_T4.ipynb](notebooks/full_run_T4.ipynb). The models ran on a Colab T4 GPU. The outputs shown come from a later run without a GPU, on the saved probabilities (`results/*.npz`).

- **Only the analysis, no GPU:** run `pip install -r requirements.txt`, copy `results/` to `notebooks/cp_medmcqa_results/`, then run all cells. The dataset is downloaded, and the saved models are skipped.
- **Everything, in Google Colab:** choose a GPU, save a Hugging Face token with access to Llama-3 in Colab Secrets as `HF_TOKEN`, and run all cells. Set `QUICK_TEST = True` first for a short check.

## Limits

- One dataset and three models. The ranking may change with others.
- No 16-bit run, so the effect of quantization itself was not measured, only 8-bit against 4-bit.
- The two prompts differ in both instruction and format, so the cause of the difference is unknown.
- With the chat prompt, Mistral in 8-bit gave only 68% of its probability to the four letters (median). Those results are less reliable.
- The 95% is an average over questions, not a promise for one question.

## Note

An earlier version had a rounding error in how the sets were built. It is fixed and covered by a test: see section 7 of the notebook.

License: [MIT](LICENSE). The dataset and the models have their own licenses.
