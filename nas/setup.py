"""Setup script for Neural Architecture Search (NAS) agent package.

Usage:
    # Install as editable package (development)
    pip install -e .

    # Build wheels
    python setup.py bdist_wheel

    # Upload to PyPI (after test upload with twine upload --repository pypitest dist/*)
"""

from setuptools import setup, find_packages

# Read long description from README
try:
    with open("README.md", "r", encoding="utf-8") as fh:
        long_description = fh.read()
except FileNotFoundError:
    long_description = """
Neural Architecture Search for SINDy Model Discovery

Automated exploration of SINDy autoencoder architectures with multiple search algorithms,
SQLite-based experiment tracking, and emergent architecture search capabilities.
"""

# Read requirements
try:
    with open("requirements.txt", "r") as f:
        install_requires = [line.strip() for line in f if line.strip() and not line.startswith("#")]
except FileNotFoundError:
    install_requires = []


setup(
    name="nas-sindy",
    version="0.2.0",
    author="SINDy Torch Team",
    author_email="",
    description="Neural Architecture Search for SINDy Model Discovery",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/vasu-projects/sindy_torch",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Scientific/Engineering :: Mathematics",
    ],
    python_requires=">=3.8",
    install_requires=[
        "torch>=2.0.0",
        "numpy>=1.24.0",
        "scipy>=1.10.0",
        "pyyaml>=6.0",
        "dataclasses-json>=0.5.7",
    ] + install_requires,
    extras_require={
        "dev": [
            "pytest>=7.0.0",
            "pytest-cov>=4.0.0",
            "black>=23.0.0",
            "flake8>=6.0.0",
            "mypy>=1.0.0",
        ],
        "visualization": [
            "matplotlib>=3.7.0",
            "seaborn>=0.12.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "nas-search=nas.cli.search:main",  # Future CLI entry point
            "nas-compare=nas.cli.compare:main",  # Future CLI entry point
        ],
    },
    include_package_data=True,
    zip_safe=False,
)
