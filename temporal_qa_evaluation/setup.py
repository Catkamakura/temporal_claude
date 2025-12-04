from setuptools import setup, find_packages

setup(
    name="temporal-qa-evaluation",
    version="0.1.0",
    description="Evaluation framework for temporal QA datasets using closed-book LLM testing",
    author="Your Name",
    python_requires=">=3.9",
    packages=find_packages(),
    install_requires=[
        line.strip()
        for line in open("requirements.txt").readlines()
        if line.strip() and not line.startswith("#") and not line.startswith("python>=")
    ],
)
