# Temporal QA Evaluation Project - Summary

## Project Overview

This is a **complete, production-ready framework** for evaluating Large Language Models (LLMs) on temporal question-answering tasks in a closed-book setting (without retrieval).

**Created**: December 2024
**Purpose**: Determine if LLMs solve temporal QA through retrieval or internal knowledge/reasoning

## What Was Built

### 🎯 Core Components

1. **Dataset Preprocessing System** (`src/preprocessing/`)
   - Base preprocessor with unified interface
   - 5 dataset-specific preprocessors (TimeQA, MultiTQ, NewsQA, ExaQT, FAITH)
   - Converts different formats to standardized JSONL

2. **Sampling & Unification** (`src/sampling.py`)
   - Random sampling with configurable seed
   - Optional stratified sampling
   - Combines multiple datasets into single unified format

3. **LLM Processor** (`src/llm_processor.py`)
   - Supports API-based models (OpenAI, Gemini, Kimi, etc.)
   - Supports local models via vLLM
   - Configurable prompts and generation parameters
   - Rate limiting and error handling

4. **LLM-as-Judge** (`src/judge.py`)
   - Automated correctness evaluation
   - Strict mode (all-or-nothing) and lenient mode
   - JSON-formatted judgments with explanations

5. **Statistics & Analysis** (`src/statistics.py`)
   - Accuracy calculations per model and dataset
   - Multi-answer question analysis
   - Visualization (bar charts, heatmaps)
   - CSV export for custom analysis

### 📋 Execution Scripts

6 step-by-step scripts in `scripts/`:

1. `01_download_datasets.py` - Downloads datasets from HuggingFace
2. `02_preprocess_datasets.py` - Converts to unified format
3. `03_create_unified_dataset.py` - Samples and combines datasets
4. `04_run_llm_evaluation.py` - Generates LLM responses
5. `05_judge_responses.py` - Judges correctness
6. `06_generate_statistics.py` - Produces analysis

### 📚 Documentation

- **README.md** - Comprehensive guide (13KB)
  - Full setup instructions
  - Step-by-step usage
  - Configuration guide
  - Troubleshooting

- **QUICKSTART.md** - Get started in 5 minutes
  - Minimal setup
  - Quick test run
  - Next steps

- **PROJECT_SUMMARY.md** - This file

### ⚙️ Configuration

- **config/config.yaml** - Main configuration
  - API endpoints and models
  - Sampling parameters
  - Generation settings
  - Judge configuration

- **config/prompts.json** - Prompt templates
  - Multiple answer generation prompts
  - Judgment prompts
  - Easy to customize

### 🛠️ Utilities

- **verify_setup.py** - Installation verification
- **example_usage.py** - Programmatic API examples
- **.env.example** - Environment variable template
- **.gitignore** - Git ignore rules

## Project Structure

```
temporal_qa_evaluation/
├── README.md                 # Main documentation
├── QUICKSTART.md            # Quick start guide
├── PROJECT_SUMMARY.md       # This file
├── requirements.txt         # Python dependencies
├── verify_setup.py          # Setup verification
├── example_usage.py         # Usage examples
├── .env.example             # Environment template
├── .gitignore              # Git ignore
│
├── config/
│   ├── config.yaml         # Main configuration
│   └── prompts.json        # Prompt templates
│
├── data/
│   ├── raw/                # Downloaded datasets
│   ├── processed/          # Preprocessed JSONL
│   └── unified/            # Unified sampled dataset
│
├── src/
│   ├── __init__.py
│   ├── preprocessing/      # Dataset preprocessors
│   │   ├── __init__.py
│   │   ├── base.py        # Base class
│   │   ├── timeqa.py
│   │   ├── multitq.py
│   │   ├── newsqa.py
│   │   ├── exaqt.py
│   │   └── faith.py
│   ├── sampling.py         # Dataset sampling
│   ├── llm_processor.py    # LLM inference
│   ├── judge.py           # LLM-as-judge
│   └── statistics.py      # Analysis
│
├── scripts/
│   ├── 01_download_datasets.py
│   ├── 02_preprocess_datasets.py
│   ├── 03_create_unified_dataset.py
│   ├── 04_run_llm_evaluation.py
│   ├── 05_judge_responses.py
│   └── 06_generate_statistics.py
│
└── outputs/
    ├── responses/          # LLM responses
    ├── judgements/         # Judged results
    └── statistics/         # Analysis results
```

## Key Features

### ✅ Beginner-Friendly
- Step-by-step scripts
- Interactive prompts
- Clear error messages
- Comprehensive documentation

### ✅ Flexible & Configurable
- YAML configuration
- JSON prompt templates
- Multiple API support
- Customizable sampling

### ✅ Production-Ready
- Error handling
- Rate limiting
- Progress bars
- Logging

### ✅ Research-Focused
- Strict evaluation (all-or-nothing)
- Multi-answer support
- Per-dataset analysis
- Export to CSV for custom analysis

## Supported Datasets

1. **TimeQA** - HuggingFace (auto-download)
2. **MultiTQ** - HuggingFace (auto-download)
3. **NewsQA** - HuggingFace (auto-download)
4. **ExaQT** - Manual download required
5. **FAITH** - Manual download required

## Supported Models

### API-Based
- OpenAI (GPT-4, GPT-4-turbo, GPT-3.5, etc.)
- Google Gemini
- Kimi/Moonshot
- Any OpenAI-compatible API

### Local (via vLLM)
- Qwen models
- DeepSeek models
- Mixtral models
- Any model supported by vLLM

## Data Format

### Unified Dataset Format
```json
{
  "id": "timeqa_0",
  "unified_id": 0,
  "dataset": "timeqa",
  "question": "Who was president in 2020?",
  "answers": ["Joe Biden"],
  "metadata": {
    "original_data": {...},
    "source": "TimeQA"
  }
}
```

### Response Format
```json
{
  "id": "timeqa_0",
  "question": "...",
  "answers": ["..."],
  "llm_responses": {
    "gpt-4o": {
      "success": true,
      "content": "Joe Biden",
      "usage": {...},
      "elapsed_time": 1.23
    }
  },
  "prompt_template": "direct_answer"
}
```

### Judgment Format
```json
{
  "id": "timeqa_0",
  "question": "...",
  "answers": ["..."],
  "llm_responses": {...},
  "judgments": {
    "gpt-4o": {
      "success": true,
      "judgment": {
        "correct": true,
        "explanation": "..."
      }
    }
  },
  "judge_model": "gpt-4o",
  "judge_template": "strict_judge"
}
```

## Usage Workflow

```bash
# 1. Setup
pip install -r requirements.txt
cp .env.example .env
# Edit .env with API keys

# 2. Verify
python verify_setup.py

# 3. Download datasets
python scripts/01_download_datasets.py

# 4. Preprocess
python scripts/02_preprocess_datasets.py

# 5. Create unified dataset
python scripts/03_create_unified_dataset.py

# 6. Evaluate with LLMs
python scripts/04_run_llm_evaluation.py

# 7. Judge responses
python scripts/05_judge_responses.py

# 8. Generate statistics
python scripts/06_generate_statistics.py
```

## Output Files

### After Step 6 (LLM Evaluation)
- `outputs/responses/responses_*.jsonl` - LLM responses

### After Step 7 (Judgment)
- `outputs/judgements/judged_*.jsonl` - Judged results

### After Step 8 (Statistics)
- `outputs/statistics/statistics_report.txt` - Text report
- `outputs/statistics/model_comparison.png` - Bar chart
- `outputs/statistics/dataset_heatmap.png` - Heatmap
- `outputs/statistics/detailed_results.csv` - Full data

## Customization Points

1. **Sampling** - Change `samples_per_dataset` in config.yaml
2. **Models** - Add/remove models in config.yaml
3. **Prompts** - Edit/add prompts in prompts.json
4. **Generation** - Adjust temperature, max_tokens, etc.
5. **Judgment** - Switch between strict/lenient modes

## Research Applications

### Use Case 1: Evaluate Model Memorization
- Run closed-book evaluation
- High accuracy → model memorized the facts
- Low accuracy → retrieval needed

### Use Case 2: Compare Models
- Test multiple models
- Compare performance across datasets
- Identify strengths/weaknesses

### Use Case 3: Prompt Engineering
- Test different prompts
- Measure impact on accuracy
- Optimize for temporal QA

### Use Case 4: Dataset Analysis
- Identify hard vs easy questions
- Analyze error patterns
- Improve dataset quality

## Dependencies

Core:
- Python 3.9+
- datasets (HuggingFace)
- openai
- pandas
- matplotlib
- seaborn
- pyyaml
- tqdm
- jsonlines

Optional:
- google-generativeai (for Gemini)
- anthropic (for Claude)
- vllm (for local models)

## Testing

Minimal test (5 questions, 1 model):
```bash
python scripts/04_run_llm_evaluation.py
# Choose option 3 (Test run)
```

Full test (100 questions per dataset, all models):
```bash
# Edit config.yaml: samples_per_dataset: 100
# Run all scripts in sequence
```

## Performance Considerations

- **Cost**: API calls cost money. Start with small samples.
- **Time**: 100 questions × 5 models ≈ 500 API calls
- **Rate Limits**: Built-in delays to prevent rate limiting
- **Memory**: Datasets stored in JSONL (line-by-line loading)

## Maintenance

The code is structured for easy maintenance:

- **Base classes** for easy extension
- **Modular design** - each component independent
- **Configuration files** - no hardcoded values
- **Type hints** and docstrings throughout

## Next Steps

1. **Run the pipeline** - Follow QUICKSTART.md
2. **Analyze results** - Review statistics and plots
3. **Customize** - Adjust prompts and models
4. **Extend** - Add new datasets or metrics
5. **Publish** - Share your findings

## Future Enhancements (Ideas)

- [ ] Add more datasets (TempQuestions, SituatedQA, etc.)
- [ ] Support for multimodal temporal QA
- [ ] Automated hyperparameter tuning
- [ ] Confidence calibration analysis
- [ ] Temporal drift detection
- [ ] Web UI for easier interaction

## License

MIT License - Free for research and commercial use

## Credits

Built for temporal QA research to help distinguish between retrieval and reasoning capabilities in modern LLMs.

---

**Status**: ✅ Complete and ready to use

**Last Updated**: December 2024

**Support**: See README.md for documentation and troubleshooting
