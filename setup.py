from setuptools import setup, find_packages

setup(
    name='enformer-pytorch',
    packages=find_packages(exclude=[]),
    include_package_data=True,
    version='0.9.0',
    license='MIT',
    description='Enformer - PyTorch with Lightning Support',
    author='Phil Wang',
    author_email='lucidrains@gmail.com',
    long_description_content_type='text/markdown',
    url='https://github.com/lucidrains/enformer-pytorch',
    keywords=[
        'artificial intelligence',
        'transformer',
        'gene-expression',
        'pytorch-lightning',
        'genomics',
    ],
    install_requires=[
        # Core deep learning
        'torch>=2.0',
        'pytorch-lightning>=2.0',

        # Transformers and utilities
        'transformers[torch]',
        'einops>=0.6',

        # Metrics and monitoring
        'torchmetrics>=1.0',

        # Data processing
        'numpy>=1.24',
        'polars>=0.19',
        'pyfaidx',

        # Configuration
        'pyyaml',
        'omegaconf>=2.3',

        # Fine-tuning utilities
        'discrete-key-value-bottleneck-pytorch>=0.0.8',
    ],
    extras_require={
        'dev': [
            'pytest>=7.0',
            'pytest-cov',
            'black',
            'isort',
            'flake8',
            'mypy',
        ],
        'wandb': [
            'wandb>=0.15',
        ],
    },
    python_requires='>=3.9',
    classifiers=[
        'Development Status :: 4 - Beta',
        'Intended Audience :: Developers',
        'Topic :: Scientific/Engineering :: Artificial Intelligence',
        'License :: OSI Approved :: MIT License',
        'Programming Language :: Python :: 3.9',
        'Programming Language :: Python :: 3.10',
        'Programming Language :: Python :: 3.11',
    ],
)
