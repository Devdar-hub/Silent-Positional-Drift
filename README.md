# How I Ran the NLP Experiment

## Project Title

**Silent Positional Drift: Position-Dependent Failure and Calibration Breakdown in Long-Document Question Answering**

## Short Walkthrough

My experiment tested whether extractive question-answering models become less reliable when the answer appears in different parts of a long document. I used a controlled position-injection setup. For each question-answer pair, I kept the question, gold answer, answer sentence, model, and distractor content constant. The only variable I changed was the location of the answer sentence inside the generated long context.

I divided each context into five position buckets, or quintiles:

- Quintile 1: 0%-20% of the document
- Quintile 2: 20%-40% of the document
- Quintile 3: 40%-60% of the document
- Quintile 4: 60%-80% of the document
- Quintile 5: 80%-100% of the document

For every QA example, the script generates five versions of the same context. The answer sentence is inserted once into each quintile. The model then answers the same question five times, once for each controlled answer position. This lets me check whether performance changes because of position rather than because of question difficulty or content differences.

## Dataset and Models

The main experiment is designed for the **SQuAD v1.1 validation set**, loaded through Hugging Face `datasets`.

The default models are:

- `distilbert-base-cased-distilled-squad`
- `deepset/roberta-base-squad2`

These correspond to the two extractive QA models discussed in my proposal: DistilBERT and RoBERTa-base.

## What Code Places the Answer at Different Quintile Positions?

The answer-position manipulation happens in two functions inside `answer_quintile_experiment.py`.

First, `quintile_index()` converts a target quintile into a sentence insertion index:

```python
def quintile_index(quintile: int, total_sentences: int) -> int:
    if quintile < 1 or quintile > 5:
        raise ValueError("quintile must be between 1 and 5")
    if total_sentences < 5:
        raise ValueError("total_sentences must be at least 5")

    start = math.floor((quintile - 1) * total_sentences / 5)
    end = math.floor(quintile * total_sentences / 5) - 1
    return max(0, min(total_sentences - 1, (start + end) // 2))
```

This divides the generated context into five equal regions and chooses the middle index of the requested quintile. For example, if the generated context has 20 sentences, the answer sentence is inserted around these indexes:

| Quintile | Position bucket | Insert index |
|---:|---|---:|
| 1 | 0%-20% | 1 |
| 2 | 20%-40% | 5 |
| 3 | 40%-60% | 9 |
| 4 | 60%-80% | 13 |
| 5 | 80%-100% | 17 |

Second, `build_context_for_quintile()` actually creates the modified passage:

```python
def build_context_for_quintile(
    answer_sentence: str,
    distractor_sentences: Sequence[str],
    quintile: int,
    total_sentences: Optional[int] = None,
) -> BuiltContext:
    if total_sentences is None:
        total_sentences = len(distractor_sentences) + 1
    required_distractors = max(0, total_sentences - 1)

    insert_at = quintile_index(quintile, total_sentences)
    selected_distractors = list(distractor_sentences[:required_distractors])
    sentences = selected_distractors[:insert_at]
    sentences.append(answer_sentence)
    sentences.extend(selected_distractors[insert_at:])

    return BuiltContext(
        context=" ".join(sentences),
        answer_sentence=answer_sentence,
        answer_sentence_index=insert_at,
        total_sentences=total_sentences,
        target_quintile=quintile,
    )
```

This is the controlled injection step. The distractor sentences stay in a stable order, and only the answer sentence changes position.

## Metrics I Calculated

I saved detailed results for every model prediction and then aggregated the metrics by quintile.

The metrics are:

- **Token F1**: token overlap between the model prediction and the gold answer.
- **Exact Match**: whether the prediction exactly matches the gold answer after normalization.
- **Model confidence**: the confidence score returned by the Hugging Face QA pipeline.
- **Expected Calibration Error (ECE)**: measures whether confidence matches actual correctness.
- **Position Bias Score (PBS)**: measures how uneven the model's F1 performance is across the five answer positions.

The PBS implementation is:

```python
def position_bias_score(mean_f1_values: Sequence[float]) -> float:
    values = [float(value) for value in mean_f1_values if value is not None]
    if not values or statistics.mean(values) == 0:
        return 0.0
    return statistics.pvariance(values) / statistics.mean(values)
```

The ECE implementation is:

```python
def expected_calibration_error(
    rows: Sequence[Dict[str, object]],
    bins: int = 10,
) -> float:
    if not rows:
        return 0.0

    ece = 0.0
    n = len(rows)
    for bin_id in range(bins):
        lower = bin_id / bins
        upper = (bin_id + 1) / bins
        if bin_id == bins - 1:
            group = [
                row
                for row in rows
                if lower <= float(row["model_score"]) <= upper
            ]
        else:
            group = [
                row
                for row in rows
                if lower <= float(row["model_score"]) < upper
            ]
        if not group:
            continue
        avg_confidence = statistics.mean(float(row["model_score"]) for row in group)
        avg_accuracy = statistics.mean(float(row["exact_match"]) for row in group)
        ece += (len(group) / n) * abs(avg_confidence - avg_accuracy)
    return ece
```

## Reproduction Steps

Install dependencies:

```powershell
pip install -r requirements.txt
```

Run a quick demo:

```powershell
python answer_quintile_experiment.py --demo --output-dir results_demo
```

Run the full SQuAD-style experiment:

```powershell
python answer_quintile_experiment.py --source squad --max-examples 100 --target-tokens 950 --output-dir results_squad
```

If Hugging Face `datasets` gives a cache or metadata error, bypass that cache and load the official SQuAD JSON directly:

```powershell
python answer_quintile_experiment.py --source squad --squad-loader official-json --max-examples 100 --target-tokens 950 --output-dir results_squad
```

Run with explicit model names:

```powershell
python answer_quintile_experiment.py --source squad --max-examples 100 --target-tokens 950 --models "distilbert-base-cased-distilled-squad,deepset/roberta-base-squad2" --output-dir results_squad
```

The script outputs:

- `quintile_detailed_results.csv`
- `quintile_summary.json`
- `quintile_summary.md`
- `quintile_f1_plot.png`, if `matplotlib` is installed
