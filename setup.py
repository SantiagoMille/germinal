import os
from setuptools import setup, find_packages

"""
Minimal setup for local installation: pip install -e .
"""

_no_afm = os.environ.get("GERMINAL_NO_ARIAX_FORMERS", "").strip().lower() in {"1", "true", "yes"}

setup(
    name="germinal",
    version="0.0.1",
    packages=find_packages(include=["germinal*"]),
    install_requires=[] if _no_afm else ["ariax-formers>=1.1.1"],
)
