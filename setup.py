from setuptools import setup, find_packages

setup(
    name="pygkernels",
    version="0.9.1",
    packages=find_packages(include=["pygkernels", "pygkernels.*"]),
    package_data={
        "pygkernels.cluster": ["r/*.r"],
        "pygkernels.data": [
            "community-graphs/gml_connected_subgraphs/stat.json",
            "community-graphs/gml_connected_subgraphs/*.gml",
            "community-graphs/gml_connected_subgraphs/*/*.gml",
        ],
    },
    url="",
    license="MIT",
    author="Vladimir Ivashkin",
    author_email="vladimir.ivashkin@phystech.edu",
    description="",
    python_requires=">=3.12",
    install_requires=[
        "joblib>=1.6.0",
        "matplotlib>=3.11.2",
        "networkx>=3.7",
        "numpy>=2.5.5",
        "pandas>=3.1.2",
        "scikit-learn>=1.10.0",
        "scipy>=1.18.1",
        "tqdm>=4.70.2",
        "torch>=2.16.0",
        "powerlaw>=1.5,<2",  # version 2 returns nan for two or three communities
    ],
)
