#!/usr/bin/env python3
"""
Setup script for Forex Sentiment Analysis - LSTM Part
"""

from setuptools import setup, find_packages
import os

# Read README file
def read_readme():
    with open("README.md", "r", encoding="utf-8") as fh:
        return fh.read()

# Read requirements
def read_requirements():
    with open("requirements.txt", "r", encoding="utf-8") as fh:
        return [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="forex-sentiment-lstm",
    version="1.0.0",
    author="Forex Analysis Team",
    author_email="team@forexanalysis.com",
    description="LSTM-based Forex Sentiment Analysis System",
    long_description=read_readme(),
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/forex-sentiment-lstm",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Financial and Insurance Industry",
        "Topic :: Office/Business :: Financial :: Investment",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
    ],
    python_requires=">=3.8",
    install_requires=read_requirements(),
    extras_require={
        "dev": [
            "pytest>=6.0",
            "pytest-cov>=2.0",
            "black>=21.0",
            "flake8>=3.8",
            "mypy>=0.800",
        ],
    },
    entry_points={
        "console_scripts": [
            "forex-sentiment-demo=demo:main",
        ],
    },
    include_package_data=True,
    package_data={
        "": ["*.json", "*.txt", "*.md", "*.pth"],
    },
    keywords="forex sentiment analysis lstm finbert trading finance",
    project_urls={
        "Bug Reports": "https://github.com/yourusername/forex-sentiment-lstm/issues",
        "Source": "https://github.com/yourusername/forex-sentiment-lstm",
        "Documentation": "https://github.com/yourusername/forex-sentiment-lstm/wiki",
    },
)
