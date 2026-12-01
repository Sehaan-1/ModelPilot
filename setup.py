"""
`modelpilot` - Model-Serving Orchestration and Repository Solution
"""

import os.path
# Always prefer setuptools over distutils
from setuptools import setup, find_packages


def read_text(filepath):
    with open(filepath, "r", encoding="utf-8") as f:
        return f.read()


here = os.path.dirname(__file__)
# Get the long description from the README file
long_description = read_text(os.path.join(here, 'README.md'))


def read_version_string(version_file):
    for line in read_text(version_file).splitlines():
        if line.startswith('__version__'):
            delim = '"' if '"' in line else "'"
            return line.split(delim)[1]
    else:
        raise RuntimeError("Unable to find version string.")


version = read_version_string("modelpilot/version.py")

def read_requirements(filepath):
    """Parse a pip requirements file into a list of requirement strings.

    Blank lines and full-line comments are skipped.
    """
    return [
        line.strip() for line in read_text(filepath).splitlines()
        if line.strip() and not line.strip().startswith('#')
    ]


requirements = read_requirements(os.path.join(here, 'requirements.txt'))

# Optional dependency sets for the inference side of the platform.
# The heavy engine clients are imported lazily/guardedly at runtime, so they
# are extras rather than core requirements:
#   pip install modelpilot[serving]  - full serving stack (serving Docker images)
#   pip install modelpilot[triton]   - Triton Inference Server engine client
#   pip install modelpilot[vllm]     - vLLM engine (GPU)
extras_require = {
    'serving': read_requirements(os.path.join(here, 'modelpilot', 'serving', 'requirements.txt')),
    'triton': read_requirements(os.path.join(here, 'modelpilot', 'engines', 'triton', 'requirements.txt')),
    # statistics collection service (Kafka consumer + Prometheus exporter)
    'statistics': read_requirements(os.path.join(here, 'modelpilot', 'statistics', 'requirements.txt')),
    # vLLM is installed on GPU machines only; version mirrors docker/compose-vllm-gpu.yaml
    'vllm': ['vllm==0.10.0'],
    # test suite dependencies (fastapi.testclient.TestClient needs an httpx client;
    # scikit-learn provides the sklearn/joblib fixtures used to train test models)
    'test': ['pytest', 'httpx2', 'scikit-learn'],
}

setup(
    name='modelpilot',
    version=version,
    description='modelpilot - Model-Serving Orchestration and Repository Solution',
    long_description=long_description,
    long_description_content_type='text/markdown',
    url='https://github.com/Sehaan-1/ModelPilot',
    project_urls={
        'Source': 'https://github.com/Sehaan-1/ModelPilot',
        'Releases': 'https://github.com/Sehaan-1/ModelPilot/releases',
        'Issues': 'https://github.com/Sehaan-1/ModelPilot/issues',
    },
    author='ModelPilot Contributors',
    license='Apache License 2.0',
    classifiers=[
        'Development Status :: 4 - Beta',
        'Intended Audience :: Developers',
        'Intended Audience :: Science/Research',
        'Operating System :: POSIX :: Linux',
        'Operating System :: MacOS :: MacOS X',
        'Operating System :: Microsoft',
        'Topic :: Scientific/Engineering :: Artificial Intelligence',
        'Topic :: Software Development',
        'Topic :: Software Development :: Version Control',
        'Topic :: System :: Logging',
        'Topic :: System :: Monitoring',
        'Programming Language :: Python :: 3.8',
        'Programming Language :: Python :: 3.9',
        'Programming Language :: Python :: 3.10',
        'Programming Language :: Python :: 3.11',
        'Programming Language :: Python :: 3.12',
        'License :: OSI Approved :: Apache Software License',
    ],
    python_requires='>=3.8',
    keywords='modelpilot mlops devops machine-learning deep-learning model-serving triton vllm',
    packages=find_packages(exclude=['contrib', 'docs', 'data', 'examples', 'tests']),
    install_requires=requirements,
    extras_require=extras_require,
    entry_points={
        'console_scripts': [
            'modelpilot = modelpilot.__main__:main',
        ],
    },
)
