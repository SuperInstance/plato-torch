from setuptools import find_packages, setup

setup(
    name="plato-torch",
    version="0.6.0",
    description="PLATO self-training rooms — 25 AI training methods",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    python_requires=">=3.8",
    license="MIT",
)
