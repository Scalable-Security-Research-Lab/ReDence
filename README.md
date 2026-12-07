# ReDence

Repository for *ReDence: A Hybrid Agentic and System One Model Framework for Rapid, Evidence-Grounded Detection of Social Engineering Scams* by Jaishnoor Kaur, Josef Horáček, Ian Waskom, and Sayak Saha Roy. [Paper on arXiv](https://arxiv.org/abs/2610.30963v2)

ReDence is a hybrid agentic and System One model framework for rapid, evidence-grounded detection of social engineering scams. It combines the investigative capabilities of a multimodal agentic model with the efficiency of a specialized System One model to actively investigate websites, verify suspicious claims, and generate evidence-grounded assessments.

This repository includes the complete investigation framework, training datasets, and scripts for local deployment and reproducibility. Fine-tuned model adapters are available separately through the download link below.

**Organization.** ReDence is developed at [**Louisiana State University (LSU)**](https://www.lsu.edu/) by the [**Scalable Security Research Laboratory (SSR Lab)**](https://www.ssrlab.org/).

## How an investigation works

1. The **Controller** opens the entry URL in Chromium and records the rendered page as the first observation. Observations receive IDs such as `E1` and `E2`.
2. The **Investigator** examines the page, plans what to verify, and can request a search, a page interaction, or an assessment of specific evidence.
3. The **Decider** chooses among the options presented to it. These decisions include which action to take, whether to continue, revise, or conclude, and which final verdict and category the evidence supports.
4. The **Investigator** writes the findings. The **Controller** checks the report structure, verdict, category, and evidence references before returning it.

## Setup

Use Linux and Python 3.12. Training and inference use an NVIDIA GPU with a CUDA-compatible driver. Dataset preparation also runs on CPU. Run the following commands from the directory containing this README.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m playwright install chromium
```

## Download the models

Download from Dropbox link: [https://tinyurl.com/c9xmms3e](https://tinyurl.com/c9xmms3e). The link is also saved in [models/how_to_download.txt](models/how_to_download.txt).

Place the downloaded Investigator and Decider model files, including their tokenizers and the Investigator's multimodal processor, in `models/investigator/` and `models/decider/`, respectively. The model files are not bundled in this repository.

The evaluator loads the trained LoRA adapters from these directories by default. On first use it downloads each base checkpoint from Hugging Face, then uses its local cache for subsequent runs.

| Adapter | Base checkpoint | Training | Download destination |
| --- | --- | --- | --- |
| Investigator | Qwen/Qwen3.5-4B | 3 epochs, 16,384-token context | `models/investigator/` |
| Decider | togethercomputer/Tev1-4B-experimental | 1 epoch, 2,048-token context | `models/decider/` |

[Investigator base](https://huggingface.co/Qwen/Qwen3.5-4B) · [Decider base](https://huggingface.co/togethercomputer/Tev1-4B-experimental)

## Check one website

```bash
python evaluate.py -i https://example.org/
```

Single-URL mode writes one JSON report to standard output and progress messages to standard error. Use `-o` to save the report, or pass adapter directories explicitly if they are stored elsewhere.

```bash
python evaluate.py -i https://example.org/ -o example-report.json
python evaluate.py -i https://example.org/ --investigator /path/to/investigator --decider /path/to/decider
```

## Process a CSV

Edit `framework/urls.csv` inside the release. This is the default input from any working directory. Give each row a unique `url_id` and a full HTTP or HTTPS URL. For example, a batch with two rows looks like this.

```csv
url_id,url
001,https://example.org/
002,https://example.com/
```

```bash
python evaluate.py
```

The evaluator validates the full CSV before loading the models, visits the URLs in file order, and writes one complete JSON object per line to `results.jsonl`. To use different paths or inspect all options, run the following.

```bash
python evaluate.py --csv my-sites.csv -o my-results.jsonl
python evaluate.py --help
```

## Read the results

| Field | Meaning |
| --- | --- |
| `url_id`, `url` | Input identifier and target URL. Single-URL mode uses the ID `single`. |
| `status`, `verdict` | A validated report has status `completed`. The Decider can select `Benign`, `Malicious`, or `Insufficient evidence`. If the framework cannot complete a report, the status is `inconclusive` and the summary gives the reason. |
| `category`, `confidence` | The selected scam category, when supported, and the report's qualitative confidence. |
| `summary`, `findings` | The assessment and its observations or inferences. Each finding cites IDs in the evidence ledger. |
| `evidence`, `trace` | Recorded observations, model choices, tool actions, and errors for inspection. |
| `seconds` | Per-site runtime, including browser startup and report generation. Initial model loading is timed separately from this value. |

For example, this prints one verdict per input from a batch run.

```bash
python - <<'PY'
import json
with open("results.jsonl", encoding="utf-8") as reports:
    for line in reports:
        r = json.loads(line)
        print(r["url_id"], r["status"], r["verdict"], r["seconds"])
PY
```

## Labels and distillation

Training is optional. To reproduce the adapters, run the commands sequentially from the release root.

```bash
python training/train_investigator.py
python training/train_decider.py
```
The trainers save new runs to `models/retrained/investigator/` and `models/retrained/decider/`. Pass those directories to `evaluate.py` using `--investigator` and `--decider` to evaluate your own run. 

## Repository layout

| Path | Contents |
| --- | --- |
| `evaluate.py`, [framework/urls.csv](framework/urls.csv) | Single-URL and batch entry point, with the default batch input. |
| `models/` | Download instructions in `how_to_download.txt`; place downloaded Investigator and Decider adapters here for inference. |
| `training/` | Development data, preparation code, and both adapter trainers. |
| `framework/` | Controller, adapter inference, model prompts, browser, and per-site time limits. |
| `framework/tools/` | Page observation, marked browser interactions, and web search. |
| `requirements.txt` | Python dependencies for training and inference. |

After installing Chromium, run the tests from the release root. They cover the evaluator interface, delegated decisions, evidence validation, and replay on a local browser fixture.

```bash
python -m unittest -v test_evaluate framework.test_redence
```

## Citation

If you use ReDence in your research, please cite the paper.

```bibtex
@misc{kaur2026redencehybridagenticmodel,
  title         = {{ReDence}: A Hybrid Agentic and System One Model Framework for Rapid, Evidence-Grounded Detection of Social Engineering Scams},
  author        = {Kaur, Jaishnoor and Horáček, Josef and Waskom, Ian and Saha Roy, Sayak},
  year          = {2026},
  eprint        = {2610.30963},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CR},
  url           = {https://arxiv.org/abs/2610.30963}
}
```

## License

**License (Apache-2.0).** The ReDence source code is released under the [Apache License, Version 2.0](https://www.apache.org/licenses/LICENSE-2.0). The full text is in [**LICENSE**](LICENSE).

Separate redistribution terms for the bundled training data have not been specified. The base checkpoints are available from their respective publishers.
