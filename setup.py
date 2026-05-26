"""Editable-install hook for the D-MAKER reproduction package.

Usage:
    python -m pip install -e .

This is intentionally minimal.  The package is meant to be cloned and run as a
research artifact, not distributed via PyPI.  We use setup.py rather than
pyproject.toml only to avoid imposing a build-system choice on downstream
users; either would work.
"""

from pathlib import Path

from setuptools import find_packages, setup


HERE = Path(__file__).parent

README = (HERE / "README.md").read_text(encoding="utf-8")
REQUIREMENTS = [
    line.strip()
    for line in (HERE / "requirements.txt").read_text(encoding="utf-8").splitlines()
    if line.strip() and not line.startswith("#")
]


setup(
    name="dmaker_light",
    version="1.0.0",
    description=(
        "Reference implementation and full experimental reproduction package "
        "for the D-MAKER framework (Distributed Evidential Reasoning for "
        "Interpretable Collaborative Inference)."
    ),
    long_description=README,
    long_description_content_type="text/markdown",
    author="Haoran Zhang and the D-MAKER authors",
    url="https://github.com/MarkusHaoranZhang/dmaker_light",
    license="MIT",
    python_requires=">=3.9",
    packages=find_packages(include=["dmaker_light", "dmaker_light.*"]),
    install_requires=REQUIREMENTS,
    classifiers=[
        "Development Status :: 5 - Production/Stable",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    keywords=[
        "evidential reasoning",
        "Dempster-Shafer",
        "distributed inference",
        "belief rule base",
        "UAV swarm",
        "sensor fusion",
        "interpretability",
    ],
)