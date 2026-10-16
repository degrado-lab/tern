from setuptools import setup, find_packages

setup(
    name="designpipe",
    version="1.0.0",
    license="MIT",
    description=(
        "Tern: config-driven iterative protein design — LASErMPNN sequence design "
        "with Boltz-2 or ESMFold2 structure prediction, on SLURM or a single "
        "GPU node"
    ),
    long_description=open("README.md").read(),
    long_description_content_type="text/markdown",
    packages=find_packages(exclude=["tests*"]),
    python_requires=">=3.9",
    install_requires=[
        "biopython>=1.79",
        "numpy>=1.21",
        "pandas>=1.3",
        "pyyaml>=5.4",
    ],
    entry_points={
        "console_scripts": [
            "designpipe=pipeline.orchestrate:main",
        ]
    },
)
