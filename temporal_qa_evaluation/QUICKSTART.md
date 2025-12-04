# Quick Start Guide

Get started with temporal QA evaluation in 5 minutes!

## Prerequisites

- Python 3.9 or higher
- pip package manager
- At least one LLM API key (OpenAI recommended)

## Installation (5 minutes)

```bash
# 1. Navigate to project directory
cd temporal_qa_evaluation

# 2. Create virtual environment
python -m venv venv

# 3. Activate virtual environment
# On Linux/Mac:
source venv/bin/activate
# On Windows:
venv\Scripts\activate

# 4. Install dependencies
pip install -r requirements.txt

# 5. Set up environment variables
cp .env.example .env
# Edit .env and add your API keys
```

## Minimal Setup (Use GPT-4 only)

Edit `.env`:
```bash
OPENAI_API_KEY=sk-your-key-here
```

Edit `config/config.yaml` - enable only one dataset and one model:
```yaml
sampling:
  samples_per_dataset: 10  # Start small

llm_apis:
  openai:
    models:
      - "gpt-4o-mini"  # Cheaper for testing

datasets:
  timeqa:
    enabled: true
  multitq:
    enabled: false  # Disable others for quick test
  newsqa:
    enabled: false
  exaqt:
    enabled: false
  faith:
    enabled: false
```

## Run the Pipeline (10 minutes)

### Step 1: Download Dataset
```bash
python scripts/01_download_datasets.py
```
Wait for TimeQA to download (~1 minute)

### Step 2: Preprocess
```bash
python scripts/02_preprocess_datasets.py
```
Processes TimeQA (~30 seconds)

### Step 3: Create Unified Dataset
```bash
python scripts/03_create_unified_dataset.py
```
Samples 10 questions (~5 seconds)

### Step 4: Test Run LLM Evaluation
```bash
python scripts/04_run_llm_evaluation.py
```
- Choose option **3** (Test run)
- This evaluates only 5 questions with 1 model (~30 seconds)

### Step 5: Judge Responses
```bash
python scripts/05_judge_responses.py
```
- Choose option **1** (Judge all files)
- Choose option **1** (strict_judge)
- Judges the 5 responses (~20 seconds)

### Step 6: View Statistics
```bash
python scripts/06_generate_statistics.py
```
Generates report and plots (~10 seconds)

## View Results

```bash
# View text report
cat outputs/statistics/statistics_report.txt

# View detailed CSV
# Open outputs/statistics/detailed_results.csv in Excel/Google Sheets

# View plots
# Open outputs/statistics/*.png files
```

## What You Should See

**Statistics Report Example:**
```
==================================================
TEMPORAL QA EVALUATION - STATISTICS REPORT
==================================================

OVERALL STATISTICS
--------------------------------------------------
Model                  Correct    Total      Accuracy
--------------------------------------------------
gpt-4o-mini           3          5          60.00%

DATASET-LEVEL STATISTICS
--------------------------------------------------

Dataset: timeqa
----------------------------------------
  gpt-4o-mini            3/5   (60.00%)
```

## Next Steps

### Full Evaluation

Once the test works, run full evaluation:

1. **Enable all datasets** in `config/config.yaml`
```yaml
datasets:
  timeqa:
    enabled: true
  multitq:
    enabled: true
  newsqa:
    enabled: true
  # Download ExaQT and FAITH manually first
```

2. **Increase samples**
```yaml
sampling:
  samples_per_dataset: 100
```

3. **Add more models**
```yaml
llm_apis:
  openai:
    models:
      - "gpt-4o"
      - "gpt-4o-mini"
      - "gpt-3.5-turbo"
```

4. **Re-run pipeline**
```bash
python scripts/03_create_unified_dataset.py
python scripts/04_run_llm_evaluation.py  # Choose option 1
python scripts/05_judge_responses.py
python scripts/06_generate_statistics.py
```

### Try Different Prompts

Test how prompting affects performance:

1. **Edit** `config/prompts.json` - add custom prompt
2. **Run evaluation** with different prompts
3. **Compare results** in statistics

### Use Local Models

1. **Install vLLM**
```bash
pip install vllm
```

2. **Start vLLM server**
```bash
python -m vllm.entrypoints.openai.api_server \
    --model Qwen/Qwen2.5-7B-Instruct \
    --host 0.0.0.0 \
    --port 8000
```

3. **Enable in config**
```yaml
llm_apis:
  vllm:
    models:
      - "Qwen/Qwen2.5-7B-Instruct"
```

4. **Run evaluation**

## Troubleshooting

### Import Errors
```bash
# Make sure you're in the virtual environment
source venv/bin/activate  # or venv\Scripts\activate on Windows

# Reinstall requirements
pip install -r requirements.txt --upgrade
```

### API Key Errors
```bash
# Check .env file exists
ls .env

# Check API key is set
python -c "import os; from dotenv import load_dotenv; load_dotenv(); print(os.getenv('OPENAI_API_KEY'))"
```

### No Data Found
```bash
# Check data directory
ls -R data/

# Re-run download
python scripts/01_download_datasets.py
```

### Rate Limits
```bash
# Edit config/config.yaml
# Add delay between requests
rate_limit:
  delay: 1.0  # 1 second delay
```

## Tips

1. **Start small** - Use 10-20 samples for testing
2. **Test with one model** first
3. **Check API costs** - use cheaper models (gpt-4o-mini) for testing
4. **Save intermediate results** - scripts save outputs at each step
5. **Read error messages** - they usually tell you exactly what's wrong

## Getting Help

- Read the full [README.md](README.md)
- Check the [config/](config/) files for examples
- Look at output files to understand formats
- Open an issue if you find bugs

---

**You're ready to evaluate temporal QA! 🎉**
