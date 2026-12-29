from setuptools import setup, find_packages

setup(
    name="genai-scaffold",
    version="0.4.0",
    packages=find_packages(exclude=("tests",)),
    package_data={"config": ["*.yaml"]},
    install_requires=["PyYAML==6.0.3"],
    python_requires=">=3.10",
    entry_points={"console_scripts": [
        "genai-complete=examples.basic_completion:main",
        "genai-chat=examples.chat_session:main",
        "genai-chain=examples.chain_prompts:main",
        "genai-readiness=examples.readiness:main",
        "genai-draft-check=examples.draft_check:main",
    ]},
)
