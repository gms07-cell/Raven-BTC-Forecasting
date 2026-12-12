"""Install: python -m pip install .   Optional notebooks: pip install '.[notebooks]'"""
from setuptools import setup

setup(
    name="raven-market-collector",
    version="0.4.0",
    description="Receive-time BTCUSDT market-data capture and integrity checks",
    author="George Moody-Stuart",
    python_requires=">=3.11",
    py_modules=["collector", "data_quality", "collector_service", "research", "research_example",
                "historical_data", "historical_research",
                "extension_data", "extension_execution", "extension_research", "live_quality", "live_research",
                "forecast_extension", "calibration_extension"],
    install_requires=["pyarrow==23.0.1", "websockets==16.1.1"],
    extras_require={"notebooks": ["nbformat>=5,<6", "nbclient>=0.10,<1", "ipykernel>=6,<8",
                                  "nbconvert>=7,<8", "jupyterlab>=4,<5"],
                    "research": ["numpy>=2,<3"],
                    "calibration": ["scikit-learn==1.7.2", "scipy==1.16.3",
                                    "joblib==1.5.2", "threadpoolctl==3.6.0"]},
    entry_points={"console_scripts": [
        "raven-collect=collector:main",
        "raven-quality=data_quality:main",
        "raven-service=collector_service:main",
        "raven-research=research:main",
    ]},
)
