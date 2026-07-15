from setuptools import setup, find_packages

setup(
    name="oscar_predictor",
    version="1.0.0",
    author="Your Name",
    description="End-to-end ML pipeline for predicting Oscar-winning movies",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    python_requires=">=3.10",
)
