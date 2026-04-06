"""
Package setup for iaf_opt.

    pip install -e .
"""

from setuptools import setup, find_packages

with open("README.md", encoding="utf-8") as fh:
    long_description = fh.read()

with open("requirements.txt", encoding="utf-8") as fh:
    install_requires = [
        line.strip()
        for line in fh
        if line.strip() and not line.startswith("#")
    ]

setup(
    name="iaf-opt",
    version="1.0.0",
    author="Arthur",
    description=(
        "IAF-OPT: Constrained-Optimisation Framework for Intervention Alignment "
        "in LLM-based Mental Health Systems"
    ),
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/jkinarthur/llm-mental-health-iaf",
    packages=find_packages(exclude=["tests*", "data*", "results*"]),
    python_requires=">=3.10",
    install_requires=install_requires,
    entry_points={
        "console_scripts": [
            "iaf-experiment=scripts.run_experiment:main",
            "iaf-ablation=scripts.run_ablation:run",
            "iaf-preprocess=data.preprocess:main",
            "iaf-build-index=data.build_resource_base:main",
        ],
    },
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    keywords=(
        "mental health, LLM, constrained optimisation, intervention alignment, "
        "safety, hallucination"
    ),
)
