# Workaround for non Visual Studio generator for x86 build.
if((CMAKE_SYSTEM_NAME STREQUAL "Windows") AND BUILD_ARCH_32BIT AND NOT (CMAKE_GENERATOR MATCHES "Visual Studio"))
    string(APPEND CMAKE_CUDA_FLAGS " -m32")
endif()

enable_language(CUDA)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)

if (CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 11.0)
    set(AC_CUDA_ARCH_LIST
        50-real # GTX 750Ti
        52-real # Maxwell
        60-real # Tesla P100
        61-real # Pascal
        70-real # NVIDIA TITAN V
        75      # Turing
        CACHE STRING "CUDA architectures" FORCE
    )
elseif(CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 12.0)
    set(AC_CUDA_ARCH_LIST
        50-real # GTX 750Ti
        52-real # Maxwell
        60-real # Tesla P100
        61-real # Pascal
        70-real # NVIDIA TITAN V
        75-real # Turing
        80      # NVIDIA A100
        CACHE STRING "CUDA architectures" FORCE
    )
elseif(CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 13.0)
    set(AC_CUDA_ARCH_LIST
        50-real # GTX 750Ti
        52-real # Maxwell
        60-real # Tesla P100
        61-real # Pascal
        70-real # NVIDIA TITAN V
        75-real # Turing
        80-real # NVIDIA A100
        86-real # Ampere
        89      # Ada Lovelace
        CACHE STRING "CUDA architectures" FORCE
    )
else()
    set(AC_CUDA_ARCH_LIST
        75-real  # Turing
        80-real  # NVIDIA A100
        86-real  # Ampere
        89-real  # Ada Lovelace
        90-real  # NVIDIA H100
        100-real # NVIDIA B200
        103-real # NVIDIA B300
        120      # Blackwell
        CACHE STRING "CUDA architectures" FORCE
    )
endif()

set(CMAKE_CUDA_ARCHITECTURES ${AC_CUDA_ARCH_LIST})

if(NOT TARGET dep::cuda)
    find_package(CUDAToolkit REQUIRED)
    add_library(dep_cuda INTERFACE IMPORTED)
    target_link_libraries(dep_cuda INTERFACE CUDA::cudart_static)
    # cudart_static.lib declares /DEFAULTLIB:LIBCMT up to CUDA 13.2.86. With the DLL CRT this makes the LNK4098 warn and mix two CRTs.
    if((CMAKE_CXX_COMPILER_ID MATCHES "MSVC" OR CMAKE_CXX_SIMULATE_ID MATCHES "MSVC") AND NOT AC_ENABLE_STATIC_CRT)
        target_link_options(dep_cuda INTERFACE LINKER:/NODEFAULTLIB:LIBCMT)
    endif()
    # nvcc on Windows always uses cl.exe as the host compiler.
    if((CMAKE_SYSTEM_NAME STREQUAL "Windows") AND CMAKE_CUDA_COMPILER_ID MATCHES "NVIDIA")
        # CUDA 12.9 and newer with MSVC host requires the conforming preprocessor for CCCL headers.
        if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 12.9)
            target_compile_options(dep_cuda INTERFACE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:preprocessor>)
        endif()
        target_compile_options(dep_cuda INTERFACE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:__cplusplus>)
    endif()
    add_library(dep::cuda ALIAS dep_cuda)
endif()
