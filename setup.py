"""Builds the CUDA front end as emmy_whisper._logmel_cuda when a CUDA toolkit is present.

    pip install -e . --no-build-isolation      # needs torch already installed (pip install -r requirements.txt)
"""

from setuptools import find_packages, setup

ext_modules, cmdclass = [], {}
try:
    from torch.utils.cpp_extension import CUDA_HOME, BuildExtension, CUDAExtension

    if CUDA_HOME:
        ext_modules.append(CUDAExtension(
            name="emmy_whisper._logmel_cuda",
            sources=["csrc/logmel_ext.cpp", "csrc/logmel_kernel.cu", "csrc/logmel.cpp"],
            include_dirs=["csrc"],
            extra_compile_args={"cxx": ["-O3", "-std=c++17"], "nvcc": ["-O3", "-std=c++17"]},
        ))
        cmdclass["build_ext"] = BuildExtension
    else:
        print("CUDA_HOME not set: installing without the CUDA front end")
except ImportError:
    print("torch not installed: installing without the CUDA front end")

setup(
    name="emmy-whisper",
    version="0.1.0",
    description="Compile OpenAI Whisper with the Emmy ML compiler and check it against PyTorch",
    packages=find_packages(include=["emmy_whisper"]),
    python_requires=">=3.12",
    ext_modules=ext_modules,
    cmdclass=cmdclass,
)
