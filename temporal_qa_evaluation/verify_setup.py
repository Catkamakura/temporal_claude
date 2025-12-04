"""
Setup verification script.

Run this script to verify that your environment is correctly configured.
"""

import sys
from pathlib import Path


def check_python_version():
    """Check Python version."""
    print("Checking Python version...")
    version = sys.version_info
    if version.major >= 3 and version.minor >= 9:
        print(f"  ✓ Python {version.major}.{version.minor}.{version.micro}")
        return True
    else:
        print(f"  ✗ Python {version.major}.{version.minor}.{version.micro} (requires 3.9+)")
        return False


def check_dependencies():
    """Check if required packages are installed."""
    print("\nChecking dependencies...")

    required_packages = [
        "yaml",
        "datasets",
        "pandas",
        "tqdm",
        "jsonlines",
        "matplotlib",
        "seaborn",
        "openai",
    ]

    missing = []
    for package in required_packages:
        try:
            __import__(package)
            print(f"  ✓ {package}")
        except ImportError:
            print(f"  ✗ {package} (not installed)")
            missing.append(package)

    return len(missing) == 0, missing


def check_env_file():
    """Check if .env file exists."""
    print("\nChecking environment configuration...")

    env_file = Path(".env")
    if env_file.exists():
        print("  ✓ .env file exists")

        # Try to load and check API keys
        try:
            from dotenv import load_dotenv
            import os

            load_dotenv()

            api_keys = {
                "OPENAI_API_KEY": os.getenv("OPENAI_API_KEY"),
                "GEMINI_API_KEY": os.getenv("GEMINI_API_KEY"),
                "KIMI_API_KEY": os.getenv("KIMI_API_KEY"),
            }

            has_any_key = False
            for key_name, key_value in api_keys.items():
                if key_value and key_value != f"your_{key_name.lower()}_here":
                    print(f"  ✓ {key_name} is set")
                    has_any_key = True
                else:
                    print(f"  ⚠ {key_name} is not set")

            if has_any_key:
                return True
            else:
                print("  ⚠ No API keys are configured")
                return False

        except ImportError:
            print("  ✗ python-dotenv not installed")
            return False

    else:
        print("  ✗ .env file not found")
        print("  → Copy .env.example to .env and add your API keys")
        return False


def check_config_files():
    """Check if configuration files exist."""
    print("\nChecking configuration files...")

    config_files = [
        "config/config.yaml",
        "config/prompts.json",
    ]

    all_exist = True
    for config_file in config_files:
        if Path(config_file).exists():
            print(f"  ✓ {config_file}")
        else:
            print(f"  ✗ {config_file} (missing)")
            all_exist = False

    return all_exist


def check_directory_structure():
    """Check if required directories exist."""
    print("\nChecking directory structure...")

    required_dirs = [
        "data/raw",
        "data/processed",
        "data/unified",
        "outputs/responses",
        "outputs/judgements",
        "outputs/statistics",
        "src/preprocessing",
        "scripts",
    ]

    all_exist = True
    for directory in required_dirs:
        dir_path = Path(directory)
        if dir_path.exists():
            print(f"  ✓ {directory}/")
        else:
            print(f"  ✗ {directory}/ (missing)")
            all_exist = False

    return all_exist


def check_source_files():
    """Check if main source files exist."""
    print("\nChecking source files...")

    source_files = [
        "src/preprocessing/base.py",
        "src/preprocessing/timeqa.py",
        "src/preprocessing/multitq.py",
        "src/preprocessing/newsqa.py",
        "src/preprocessing/exaqt.py",
        "src/preprocessing/faith.py",
        "src/sampling.py",
        "src/llm_processor.py",
        "src/judge.py",
        "src/statistics.py",
    ]

    all_exist = True
    for source_file in source_files:
        if Path(source_file).exists():
            print(f"  ✓ {source_file}")
        else:
            print(f"  ✗ {source_file} (missing)")
            all_exist = False

    return all_exist


def check_scripts():
    """Check if execution scripts exist."""
    print("\nChecking execution scripts...")

    scripts = [
        "scripts/01_download_datasets.py",
        "scripts/02_preprocess_datasets.py",
        "scripts/03_create_unified_dataset.py",
        "scripts/04_run_llm_evaluation.py",
        "scripts/05_judge_responses.py",
        "scripts/06_generate_statistics.py",
    ]

    all_exist = True
    for script in scripts:
        if Path(script).exists():
            print(f"  ✓ {script}")
        else:
            print(f"  ✗ {script} (missing)")
            all_exist = False

    return all_exist


def test_imports():
    """Test if main modules can be imported."""
    print("\nTesting module imports...")

    try:
        sys.path.insert(0, str(Path(__file__).parent))

        from src.preprocessing.base import BasePreprocessor
        print("  ✓ src.preprocessing.base")

        from src.sampling import DatasetSampler
        print("  ✓ src.sampling")

        from src.llm_processor import LLMProcessor
        print("  ✓ src.llm_processor")

        from src.judge import LLMJudge
        print("  ✓ src.judge")

        from src.statistics import StatisticsAnalyzer
        print("  ✓ src.statistics")

        return True

    except Exception as e:
        print(f"  ✗ Import failed: {e}")
        return False


def main():
    """Run all checks."""
    print("=" * 60)
    print("TEMPORAL QA EVALUATION - SETUP VERIFICATION")
    print("=" * 60)

    checks = [
        ("Python Version", check_python_version),
        ("Dependencies", lambda: check_dependencies()[0]),
        ("Environment File", check_env_file),
        ("Configuration Files", check_config_files),
        ("Directory Structure", check_directory_structure),
        ("Source Files", check_source_files),
        ("Execution Scripts", check_scripts),
        ("Module Imports", test_imports),
    ]

    results = {}
    for check_name, check_func in checks:
        try:
            results[check_name] = check_func()
        except Exception as e:
            print(f"\n  Error in {check_name}: {e}")
            results[check_name] = False

    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)

    passed = sum(1 for v in results.values() if v)
    total = len(results)

    for check_name, result in results.items():
        status = "✓" if result else "✗"
        print(f"{status} {check_name}")

    print()
    print(f"Passed: {passed}/{total}")

    if passed == total:
        print("\n🎉 All checks passed! You're ready to start evaluating.")
        print("\nNext steps:")
        print("  1. Run: python scripts/01_download_datasets.py")
        print("  2. See QUICKSTART.md for a quick guide")
        print("  3. See README.md for full documentation")
        return 0
    else:
        print("\n⚠ Some checks failed. Please fix the issues above.")
        print("\nCommon fixes:")
        print("  - Install dependencies: pip install -r requirements.txt")
        print("  - Create .env file: cp .env.example .env")
        print("  - Edit .env and add your API keys")
        return 1


if __name__ == "__main__":
    sys.exit(main())
