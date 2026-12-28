# Evaluating Evidence Position and Prompting Strategies in Multi-Hop Reasoning Under Adversarial Distractors

A controlled evaluation of how plausible distractors, supporting-evidence placement, and prompting strategy relate to multi-hop question-answering performance in **Qwen3-4B-Instruct-2507**.

**Course:** Foundation of Large Language Models (FLLM)  
**Course code:** AI60213  
**Group:** 34

## Team

- Bhukya Saidulu — 24AI10002
- Sabavath Arun Singh — 24AI10005
- Gande Rani — 24AI10008
- Rohit — 24AI10045

---

## 1. Project overview

Multi-hop question answering requires a language model to combine information from multiple passages to produce an answer. Even when the necessary information is present, performance may be affected by plausible distractor passages, the position of supporting evidence in the context, and the prompt used to ask the model to answer.

This project evaluates these factors in a controlled experiment using Qwen3-4B-Instruct-2507 and a prepared set of **417 multi-hop questions**.

The experiment compares:

- **Context type:** control and adversarial.
- **Evidence position:** original, beginning, middle, and end.
- **Prompt strategy:** direct-answer and evidence-first.

The full factorial design contains:

`2 context types × 4 evidence positions × 2 prompt strategies = 16 conditions per question`

`417 questions × 16 conditions = 6,672 generations`

The two supporting passages for each question are retained and rearranged to create the four evidence-position conditions. The original arrangement preserves the prepared source order; the other arrangements place the two supporting passages at the beginning, midpoint, or end of the non-supporting passage sequence.

## 2. Research questions

1. How does adversarial context relate to answer accuracy compared with control context?
2. How does the position of supporting passages affect multi-hop answer performance?
3. How does evidence-first prompting compare with direct-answer prompting for answer accuracy and evidence identification?
4. How do context type, evidence position, and prompt strategy vary jointly with model performance?

## 3. Experimental pipeline

The project follows this workflow:

1. Prepare and pair control and adversarial records by question identifier.
2. Check that paired records have matching gold answers and supporting facts.
3. Identify the two supporting passage titles for each question.
4. Construct the original, beginning, middle, and end evidence arrangements.
5. Build either a direct-answer prompt or an evidence-first prompt.
6. Run the prompt through Qwen3-4B-Instruct-2507.
7. Parse the model response and record the answer and, when requested, evidence titles.
8. Calculate evaluation metrics and export the results for analysis.

### Prompting strategies

- **Direct-answer:** asks the model to answer the question using the supplied passages.
- **Evidence-first:** asks the model to identify exactly two supporting passage titles and then provide the answer. Evidence F1 is evaluated only for this strategy because direct-answer prompts do not request evidence titles.

## 4. Model and implementation

**Model:** `Qwen/Qwen3-4B-Instruct-2507`

The notebook uses:

- Python
- Hugging Face Transformers
- PyTorch
- BitsAndBytes
- pandas
- NumPy
- Matplotlib

The model is loaded using 4-bit BitsAndBytes NF4 quantization, with double quantization enabled, FP16 computation, and automatic device mapping. Generation uses the tokenizer's chat template, `do_sample=False`, and a maximum of 128 new tokens.

> The supplied project artifacts do not establish the exact GPU model, package versions, or exact model revision. These details are therefore not specified here.

## 5. Evaluation metrics

- **Exact Match (EM):** checks whether the normalized predicted answer exactly matches the normalized gold answer.
- **Answer F1:** measures token-level precision, recall, and F1 between the predicted and gold answers.
- **Evidence F1:** measures overlap between predicted and gold supporting passage titles. This is calculated only for evidence-first outputs.
- **JSON validity:** checks whether the model response can be parsed as a JSON object.
- **Response-format validity:** checks whether the required response fields and types are present.

## 6. Results

The final exported results contain **6,672 condition records** for 417 questions, with 16 conditions per question.

### Overall performance

| Metric | Result |
|---|---:|
| Overall Exact Match | 54.74% |
| Overall Answer F1 | 68.23% |
| Control-context Exact Match | 55.70% |
| Adversarial-context Exact Match | 53.78% |
| Direct-answer Exact Match | 55.19% |
| Evidence-first Exact Match | 54.29% |

### Performance by evidence position

| Evidence position | Exact Match | Answer F1 |
|---|---:|---:|
| Original | 53.24% | 66.28% |
| Beginning | **61.81%** | **76.37%** |
| Middle | 52.58% | 66.26% |
| End | 51.32% | 64.03% |

Placing the two supporting passages at the beginning produced the strongest aggregate answer scores in this experiment.

### Evidence identification

For evidence-first prompting, Evidence F1 was:

| Evidence position | Control | Adversarial |
|---|---:|---:|
| Original | 70.50% | 67.15% |
| Beginning | **94.48%** | **91.73%** |
| Middle | 61.75% | 60.79% |
| End | 58.75% | 53.48% |

A high Evidence F1 does not necessarily mean that the final answer is correct. For example, control–beginning–evidence-first achieved 94.48% Evidence F1 and 61.87% Exact Match.

### Output audit

- 6,650 of 6,672 responses (99.67%) were valid JSON objects and met the required response-field format.
- 22 responses (0.33%) were not valid JSON.
- The final exported results report zero execution-error records.
- Invalid responses were retained in the result set and contributed empty predicted answers to answer scoring when no answer could be extracted.

The project report also includes question-level paired bootstrap intervals for selected comparisons. Those intervals are conditional on this prepared 417-question sample and should not be interpreted as proof of generalization to other datasets or models.

## 7. Repository structure

The repository is organized as follows:

```text
fllm/
├── README.md
├── notebooks/
│   └── FLLM_MultiHop_Distractor.ipynb
├── data/
│   └── FLLM_Prepared_Experiment_Dataset.json
├── checkpoints/
│   └── FLLM_Checkpoint_After_Batch23_3840.json
├── results/
│   ├── final_checkpoint.json
│   ├── all_experiment_results.csv
│   ├── evidence_metrics.csv
│   ├── grouped_metrics.csv
│   └── paired_position_comparisons.csv
└── docs/
    ├── FLLM_project_report.pdf
    └── FLLM_Group34_Project_Presentation.pptx
```

The names above describe the recommended organization. Keep the final exported result files together in `results/`. The original `FLLM_Final_Results` ZIP may also be retained as a convenience archive, but it is not a substitute for the individual result files.

## 8. How to run the notebook

The notebook was prepared for a Google Colab-style environment and uses paths under `/content/`.

1. Open `notebooks/FLLM_MultiHop_Distractor.ipynb` in Google Colab or a compatible Jupyter environment.
2. Provide the prepared dataset from `data/`.
3. If resuming from the intermediate checkpoint, provide `checkpoints/FLLM_Checkpoint_After_Batch23_3840.json` as well.
4. Install or enable the Python dependencies used by the notebook: Transformers, PyTorch, BitsAndBytes, pandas, NumPy, and Matplotlib.
5. Ensure the runtime has compatible hardware and enough memory for the selected model and quantization configuration.
6. Follow the notebook cells to load the model, run the experiment, audit the records, and export the result files.

**Important:** The notebook's opening progress note describes the intermediate Batch 23 checkpoint (3,840 records and 240 completed questions). The supplied final results archive contains the completed 6,672-record experiment and its final checkpoint. Do not mistake the intermediate checkpoint for the final experiment output.

The raw source control and adversarial dataset files used during preparation are not included in the supplied project ZIP. The prepared dataset is included, but recreating the original data-preparation process may require those source files.

## 9. Findings and limitations

The results show that, in this experiment, answer performance was highest when the supporting passages appeared at the beginning of the context. Control contexts also achieved slightly higher aggregate answer scores than adversarial contexts. Direct-answer prompting had slightly higher aggregate answer scores than evidence-first prompting, while evidence-first prompting made passage-title selection measurable.

The findings are limited to one model and the prepared 417-question subset. They do not establish that the same patterns will hold for other models, datasets, or context formats. Evidence-title selection and answer correctness are related but distinct outcomes.

## 10. Project documents and results

- **Notebook:** experiment configuration, prompt construction, inference, evaluation, audit, and analysis.
- **Prepared dataset:** paired question records and the constructed context arrangements used by the experiment.
- **Final results:** per-condition outputs, grouped metrics, evidence metrics, paired position comparisons, and final checkpoint.
- **Project report:** detailed methodology, evaluation, results, discussion, limitations, and references.
- **Presentation:** project overview, architecture, methodology, evaluation, results, and discussion.

## 11. References

1. Neeladri Bhuiya, Viktor Schlegel, and Stefan Winkler. “Seemingly Plausible Distractors in Multi-Hop Reasoning: Are Large Language Models Attentive Readers?” *Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing*, 2024. https://doi.org/10.18653/v1/2024.emnlp-main.147
2. Nelson F. Liu, Kevin Lin, John Hewitt, Ashwin Paranjape, Michele Bevilacqua, Fabio Petroni, and Percy Liang. “Lost in the Middle: How Language Models Use Long Contexts.” *Transactions of the Association for Computational Linguistics*, 12:157–173, 2024. https://doi.org/10.1162/tacl_a_00638

---

**Academic project — Foundation of Large Language Models (AI60213), Group 34.**
