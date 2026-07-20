from setuptools import setup
from torch.utils.cpp_extension import CUDAExtension, BuildExtension, IS_HIP_EXTENSION
import os

ROOT = os.path.dirname(os.path.abspath(__file__))
BUILD_TARGET = os.environ.get("BUILD_TARGET", "auto")

if BUILD_TARGET == "auto":
    if IS_HIP_EXTENSION:
        IS_HIP = True
    else:
        IS_HIP = False
else:
    if BUILD_TARGET == "cuda":
        IS_HIP = False
    elif BUILD_TARGET == "rocm":
        IS_HIP = True

if not IS_HIP:
    cc_flag = []
else:
    archs = os.getenv("GPU_ARCHS", "native").split(";")
    cc_flag = [f"--offload-arch={arch}" for arch in archs]

    # --- Windows + ROCm workaround -------------------------------------------
    # hipcc.exe (ROCm 7.x on Windows) unconditionally appends -D__HIPCC_RTC__ to
    # the clang command line. That macro makes __clang_hip_runtime_wrapper.h skip
    # its `#include <cmath>` / `#include <complex>`, so std:: only ever receives
    # HIP's device signbit(float)/signbit(double). When torch later pulls in
    # MSVC's <complex>, its _Ctraits<long double>::_Signbit calls
    # std::signbit(long double) -> ambiguous -> every .hip TU fails to compile.
    # clang.exe itself is fine; only the hipcc wrapper injects the macro, and it
    # does so last, so -U__HIPCC_RTC__ cannot undo it. Call clang.exe directly.
    if os.name == "nt":
        import torch.utils.cpp_extension as _cpp_ext

        _llvm_bin = os.path.join(_cpp_ext.ROCM_HOME, "lib", "llvm", "bin")

        _clang = os.path.join(_llvm_bin, "clang.exe")
        if os.path.exists(_clang):
            _cpp_ext._get_hipcc_path = lambda: _clang
            cc_flag.append(f"--rocm-path={_cpp_ext.ROCM_HOME}")
        else:
            raise RuntimeError(f"expected clang.exe at {_clang}, not found")

        # Second Windows problem, unrelated to HIP: torch's own c10.dll does not
        # export c10::ValueError::ValueError(SourceLocation, std::string).
        # c10/util/Exception.h has
        #     class C10_API ValueError : public Error { using Error::Error; };
        # An inherited ctor is only implicitly defined when odr-used, and c10.dll
        # never uses this one, so it is never emitted nor exported. MSVC treats
        # every member of a dllimport class as imported and therefore emits an
        # unresolved __imp_ reference; clang instead defines such implicit members
        # locally, which is what we want. TORCH_CHECK_VALUE is used by torch's own
        # headers (python_arg_parser.h / pybind.h), so with cl.exe *no* torch C++
        # extension links on this install -- a two-line hello-world fails too.
        # ninja takes the host compiler from $CXX (default "cl"), so point it at
        # clang-cl.
        _clang_cl = os.path.join(_llvm_bin, "clang-cl.exe")
        if os.path.exists(_clang_cl):
            os.environ.setdefault("CXX", _clang_cl)
        else:
            raise RuntimeError(f"expected clang-cl.exe at {_clang_cl}, not found")
    # -------------------------------------------------------------------------

setup(
    name="o_voxel",
    packages=[
        'o_voxel',
        'o_voxel.convert',
        'o_voxel.io',
    ],
    ext_modules=[
        CUDAExtension(
            name="o_voxel._C",
            sources=[
                # Hashmap functions
                "src/hash/hash.cu",
                # Convert functions
                "src/convert/flexible_dual_grid.cpp",
                "src/convert/volumetic_attr.cpp",
                ## Serialization functions
                "src/serialize/api.cu",
                "src/serialize/hilbert.cu",
                "src/serialize/z_order.cu",
                # IO functions
                "src/io/svo.cpp",
                "src/io/filter_parent.cpp",
                "src/io/filter_neighbor.cpp",
                # Rasterization functions
                "src/rasterize/rasterize.cu",
                
                # main
                "src/ext.cpp",
            ],
            include_dirs=[
                os.path.join(ROOT, "third_party/eigen"),
            ],
            extra_compile_args={
                "cxx": ["-O3", "-std=c++17"],
                "nvcc": ["-O3","-std=c++17"] + cc_flag,
            }
        )
    ],
    cmdclass={
        'build_ext': BuildExtension
    }
)
