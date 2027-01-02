project(ac_core LANGUAGES CXX)

set(CORE_SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR})
set(CORE_BINARY_DIR ${CMAKE_CURRENT_BINARY_DIR})

# core version
find_package(Git QUIET)

if(GIT_FOUND)
    execute_process(
        COMMAND ${GIT_EXECUTABLE} describe --tags HEAD
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
        OUTPUT_VARIABLE AC_CORE_VERSION_STR
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET
    )
endif()

if(NOT AC_CORE_VERSION_STR)
    set(AC_CORE_VERSION_STR "${AC_VERSION_STR}")
endif()

# third-party
include(${DEPENDENCY_DIR}/stb.cmake)
if(AC_CORE_WITH_RUAPU)
    include(${DEPENDENCY_DIR}/ruapu.cmake)
endif()
if(AC_CORE_WITH_CPU_FEATURES)
    include(${DEPENDENCY_DIR}/cpu_features.cmake)
endif()
if(AC_CORE_WITH_FPNG)
    include(${DEPENDENCY_DIR}/fpng.cmake)
endif()
if(AC_CORE_WITH_EIGEN3)
    include(${DEPENDENCY_DIR}/eigen3.cmake)
endif()
if(AC_CORE_WITH_CUDA)
    include(${DEPENDENCY_DIR}/cuda.cmake)
endif()
if(AC_CORE_WITH_VULKAN)
    include(${DEPENDENCY_DIR}/vulkan.cmake)
    include(${DEPENDENCY_DIR}/glslang.cmake)
    include(${CMAKE_DIR}/GenGLSLShaderHeader.cmake)

    generate_glsl_shader_header(${CORE_SOURCE_DIR}/src/processor/vulkan/shaders/common.comp ${CORE_BINARY_DIR}/include/AC/Core/Processor/Vulkan/Shaders/common.hpp common)
    generate_glsl_shader_header(${CORE_SOURCE_DIR}/src/processor/vulkan/shaders/convert_float16_to_float32.comp ${CORE_BINARY_DIR}/include/AC/Core/Processor/Vulkan/Shaders/convert_float16_to_float32.hpp convert_float16_to_float32)
    generate_glsl_shader_header(${CORE_SOURCE_DIR}/src/processor/vulkan/shaders/convert_float32_to_float16.comp ${CORE_BINARY_DIR}/include/AC/Core/Processor/Vulkan/Shaders/convert_float32_to_float16.hpp convert_float32_to_float16)
    generate_glsl_shader_header(${CORE_SOURCE_DIR}/src/processor/vulkan/shaders/convert_float32_to_uint16.comp ${CORE_BINARY_DIR}/include/AC/Core/Processor/Vulkan/Shaders/convert_float32_to_uint16.hpp convert_float32_to_uint16)
    generate_glsl_shader_header(${CORE_SOURCE_DIR}/src/processor/vulkan/shaders/convert_float32_to_uint8.comp ${CORE_BINARY_DIR}/include/AC/Core/Processor/Vulkan/Shaders/convert_float32_to_uint8.hpp convert_float32_to_uint8)
    generate_glsl_shader_header(${CORE_SOURCE_DIR}/src/processor/vulkan/shaders/convert_uint16_to_float32.comp ${CORE_BINARY_DIR}/include/AC/Core/Processor/Vulkan/Shaders/convert_uint16_to_float32.hpp convert_uint16_to_float32)
    generate_glsl_shader_header(${CORE_SOURCE_DIR}/src/processor/vulkan/shaders/convert_uint8_to_float32.comp ${CORE_BINARY_DIR}/include/AC/Core/Processor/Vulkan/Shaders/convert_uint8_to_float32.hpp convert_uint8_to_float32)
    generate_glsl_shader_header(${CORE_SOURCE_DIR}/src/processor/vulkan/shaders/io_in_float16.comp ${CORE_BINARY_DIR}/include/AC/Core/Processor/Vulkan/Shaders/io_in_float16.hpp io_in_float16)
    generate_glsl_shader_header(${CORE_SOURCE_DIR}/src/processor/vulkan/shaders/io_in_float32.comp ${CORE_BINARY_DIR}/include/AC/Core/Processor/Vulkan/Shaders/io_in_float32.hpp io_in_float32)
    generate_glsl_shader_header(${CORE_SOURCE_DIR}/src/processor/vulkan/shaders/io_in_uint16.comp ${CORE_BINARY_DIR}/include/AC/Core/Processor/Vulkan/Shaders/io_in_uint16.hpp io_in_uint16)
    generate_glsl_shader_header(${CORE_SOURCE_DIR}/src/processor/vulkan/shaders/io_in_uint8.comp ${CORE_BINARY_DIR}/include/AC/Core/Processor/Vulkan/Shaders/io_in_uint8.hpp io_in_uint8)
    generate_glsl_shader_header(${CORE_SOURCE_DIR}/src/processor/vulkan/shaders/io_out_float16.comp ${CORE_BINARY_DIR}/include/AC/Core/Processor/Vulkan/Shaders/io_out_float16.hpp io_out_float16)
    generate_glsl_shader_header(${CORE_SOURCE_DIR}/src/processor/vulkan/shaders/io_out_float32.comp ${CORE_BINARY_DIR}/include/AC/Core/Processor/Vulkan/Shaders/io_out_float32.hpp io_out_float32)
    generate_glsl_shader_header(${CORE_SOURCE_DIR}/src/processor/vulkan/shaders/io_out_uint16.comp ${CORE_BINARY_DIR}/include/AC/Core/Processor/Vulkan/Shaders/io_out_uint16.hpp io_out_uint16)
    generate_glsl_shader_header(${CORE_SOURCE_DIR}/src/processor/vulkan/shaders/io_out_uint8.comp ${CORE_BINARY_DIR}/include/AC/Core/Processor/Vulkan/Shaders/io_out_uint8.hpp io_out_uint8)
    generate_glsl_shader_header(${CORE_SOURCE_DIR}/src/processor/vulkan/shaders/conv3x3_8to8_relu.comp ${CORE_BINARY_DIR}/include/AC/Core/Processor/Vulkan/Shaders/conv3x3_8to8_relu.hpp conv3x3_8to8_relu)
    generate_glsl_shader_header(${CORE_SOURCE_DIR}/src/processor/vulkan/shaders/conv3x3_8to8_prelu.comp ${CORE_BINARY_DIR}/include/AC/Core/Processor/Vulkan/Shaders/conv3x3_8to8_prelu.hpp conv3x3_8to8_prelu)
    generate_glsl_shader_header(${CORE_SOURCE_DIR}/src/processor/vulkan/shaders/conv3x3_8to8_identity_residual.comp ${CORE_BINARY_DIR}/include/AC/Core/Processor/Vulkan/Shaders/conv3x3_8to8_identity_residual.hpp conv3x3_8to8_identity_residual)
    generate_glsl_shader_header(${CORE_SOURCE_DIR}/src/processor/vulkan/shaders/conv3x3_8to8_identity_residual_conv1x1_8to8_prelu_add.comp ${CORE_BINARY_DIR}/include/AC/Core/Processor/Vulkan/Shaders/conv3x3_8to8_identity_residual_conv1x1_8to8_prelu_add.hpp conv3x3_8to8_identity_residual_conv1x1_8to8_prelu_add)
    generate_glsl_shader_header(${CORE_SOURCE_DIR}/src/processor/vulkan/shaders/conv3x3_8to8_prelu_conv1x1_8to8_add_prelu.comp ${CORE_BINARY_DIR}/include/AC/Core/Processor/Vulkan/Shaders/conv3x3_8to8_prelu_conv1x1_8to8_add_prelu.hpp conv3x3_8to8_prelu_conv1x1_8to8_add_prelu)
    generate_glsl_shader_header(${CORE_SOURCE_DIR}/src/processor/vulkan/shaders/conv3x3_16to16_relu.comp ${CORE_BINARY_DIR}/include/AC/Core/Processor/Vulkan/Shaders/conv3x3_16to16_relu.hpp conv3x3_16to16_relu)
    generate_glsl_shader_header(${CORE_SOURCE_DIR}/src/processor/vulkan/shaders/conv3x3_16to16_prelu.comp ${CORE_BINARY_DIR}/include/AC/Core/Processor/Vulkan/Shaders/conv3x3_16to16_prelu.hpp conv3x3_16to16_prelu)
    generate_glsl_shader_header(${CORE_SOURCE_DIR}/src/processor/vulkan/shaders/conv3x3_16to16_identity_add.comp ${CORE_BINARY_DIR}/include/AC/Core/Processor/Vulkan/Shaders/conv3x3_16to16_identity_add.hpp conv3x3_16to16_identity_add)
    generate_glsl_shader_header(${CORE_SOURCE_DIR}/src/processor/vulkan/shaders/conv3x3_16to16_prelu_conv1x1_16to16_add_prelu.comp ${CORE_BINARY_DIR}/include/AC/Core/Processor/Vulkan/Shaders/conv3x3_16to16_prelu_conv1x1_16to16_add_prelu.hpp conv3x3_16to16_prelu_conv1x1_16to16_add_prelu)
    generate_glsl_shader_header(${CORE_SOURCE_DIR}/src/processor/vulkan/shaders/conv3x3_32to32_relu.comp ${CORE_BINARY_DIR}/include/AC/Core/Processor/Vulkan/Shaders/conv3x3_32to32_relu.hpp conv3x3_32to32_relu)
    generate_glsl_shader_header(${CORE_SOURCE_DIR}/src/processor/vulkan/shaders/conv3x3_32to32_identity_add.comp ${CORE_BINARY_DIR}/include/AC/Core/Processor/Vulkan/Shaders/conv3x3_32to32_identity_add.hpp conv3x3_32to32_identity_add)
    generate_glsl_shader_header(${CORE_SOURCE_DIR}/src/processor/vulkan/shaders/conv3x3_1to8_relu.comp ${CORE_BINARY_DIR}/include/AC/Core/Processor/Vulkan/Shaders/conv3x3_1to8_relu.hpp conv3x3_1to8_relu)
    generate_glsl_shader_header(${CORE_SOURCE_DIR}/src/processor/vulkan/shaders/conv3x3_1to8_prelu.comp ${CORE_BINARY_DIR}/include/AC/Core/Processor/Vulkan/Shaders/conv3x3_1to8_prelu.hpp conv3x3_1to8_prelu)
    generate_glsl_shader_header(${CORE_SOURCE_DIR}/src/processor/vulkan/shaders/conv3x3_1to8_identity.comp ${CORE_BINARY_DIR}/include/AC/Core/Processor/Vulkan/Shaders/conv3x3_1to8_identity.hpp conv3x3_1to8_identity)
    generate_glsl_shader_header(${CORE_SOURCE_DIR}/src/processor/vulkan/shaders/conv3x3_1to16_identity.comp ${CORE_BINARY_DIR}/include/AC/Core/Processor/Vulkan/Shaders/conv3x3_1to16_identity.hpp conv3x3_1to16_identity)
    generate_glsl_shader_header(${CORE_SOURCE_DIR}/src/processor/vulkan/shaders/conv3x3_1to32_identity.comp ${CORE_BINARY_DIR}/include/AC/Core/Processor/Vulkan/Shaders/conv3x3_1to32_identity.hpp conv3x3_1to32_identity)
    generate_glsl_shader_header(${CORE_SOURCE_DIR}/src/processor/vulkan/shaders/conv5x5_1to8_identity.comp ${CORE_BINARY_DIR}/include/AC/Core/Processor/Vulkan/Shaders/conv5x5_1to8_identity.hpp conv5x5_1to8_identity)
    generate_glsl_shader_header(${CORE_SOURCE_DIR}/src/processor/vulkan/shaders/conv5x5_1to16_identity.comp ${CORE_BINARY_DIR}/include/AC/Core/Processor/Vulkan/Shaders/conv5x5_1to16_identity.hpp conv5x5_1to16_identity)
    generate_glsl_shader_header(${CORE_SOURCE_DIR}/src/processor/vulkan/shaders/conv3x3_8to8_relu_deconv2x2_8to1.comp ${CORE_BINARY_DIR}/include/AC/Core/Processor/Vulkan/Shaders/conv3x3_8to8_relu_deconv2x2_8to1.hpp conv3x3_8to8_relu_deconv2x2_8to1)
    generate_glsl_shader_header(${CORE_SOURCE_DIR}/src/processor/vulkan/shaders/conv3x3_8to4_identity_pixelshuffle_4to1_add.comp ${CORE_BINARY_DIR}/include/AC/Core/Processor/Vulkan/Shaders/conv3x3_8to4_identity_pixelshuffle_4to1_add.hpp conv3x3_8to4_identity_pixelshuffle_4to1_add)
    generate_glsl_shader_header(${CORE_SOURCE_DIR}/src/processor/vulkan/shaders/conv3x3_8to4_identity_pixelshuffle_4to1.comp ${CORE_BINARY_DIR}/include/AC/Core/Processor/Vulkan/Shaders/conv3x3_8to4_identity_pixelshuffle_4to1.hpp conv3x3_8to4_identity_pixelshuffle_4to1)
    generate_glsl_shader_header(${CORE_SOURCE_DIR}/src/processor/vulkan/shaders/conv3x3_16to4_identity_pixelshuffle_4to1.comp ${CORE_BINARY_DIR}/include/AC/Core/Processor/Vulkan/Shaders/conv3x3_16to4_identity_pixelshuffle_4to1.hpp conv3x3_16to4_identity_pixelshuffle_4to1)
    generate_glsl_shader_header(${CORE_SOURCE_DIR}/src/processor/vulkan/shaders/conv3x3_32to4_identity_pixelshuffle_4to1.comp ${CORE_BINARY_DIR}/include/AC/Core/Processor/Vulkan/Shaders/conv3x3_32to4_identity_pixelshuffle_4to1.hpp conv3x3_32to4_identity_pixelshuffle_4to1)
endif()
if(AC_CORE_WITH_DIRECTX11)
    include(${DEPENDENCY_DIR}/directx11.cmake)
    include(${CMAKE_DIR}/GenHLSLShaderHeader.cmake)

    generate_hlsl_shader_header(${CORE_SOURCE_DIR}/src/processor/directx/shaders/common.hlsl ${CORE_BINARY_DIR}/include/AC/Core/Processor/DirectX/Shaders/common.hpp common)
    generate_hlsl_shader_header(${CORE_SOURCE_DIR}/src/processor/directx/shaders/conv3x3_8to8_relu.hlsl ${CORE_BINARY_DIR}/include/AC/Core/Processor/DirectX/Shaders/conv3x3_8to8_relu.hpp conv3x3_8to8_relu)
    generate_hlsl_shader_header(${CORE_SOURCE_DIR}/src/processor/directx/shaders/conv3x3_8to8_prelu.hlsl ${CORE_BINARY_DIR}/include/AC/Core/Processor/DirectX/Shaders/conv3x3_8to8_prelu.hpp conv3x3_8to8_prelu)
    generate_hlsl_shader_header(${CORE_SOURCE_DIR}/src/processor/directx/shaders/conv3x3_8to8_identity_residual.hlsl ${CORE_BINARY_DIR}/include/AC/Core/Processor/DirectX/Shaders/conv3x3_8to8_identity_residual.hpp conv3x3_8to8_identity_residual)
    generate_hlsl_shader_header(${CORE_SOURCE_DIR}/src/processor/directx/shaders/conv3x3_8to8_identity_residual_conv1x1_8to8_prelu_add.hlsl ${CORE_BINARY_DIR}/include/AC/Core/Processor/DirectX/Shaders/conv3x3_8to8_identity_residual_conv1x1_8to8_prelu_add.hpp conv3x3_8to8_identity_residual_conv1x1_8to8_prelu_add)
    generate_hlsl_shader_header(${CORE_SOURCE_DIR}/src/processor/directx/shaders/conv3x3_8to8_prelu_conv1x1_8to8_add_prelu.hlsl ${CORE_BINARY_DIR}/include/AC/Core/Processor/DirectX/Shaders/conv3x3_8to8_prelu_conv1x1_8to8_add_prelu.hpp conv3x3_8to8_prelu_conv1x1_8to8_add_prelu)
    generate_hlsl_shader_header(${CORE_SOURCE_DIR}/src/processor/directx/shaders/conv3x3_16to16_relu.hlsl ${CORE_BINARY_DIR}/include/AC/Core/Processor/DirectX/Shaders/conv3x3_16to16_relu.hpp conv3x3_16to16_relu)
    generate_hlsl_shader_header(${CORE_SOURCE_DIR}/src/processor/directx/shaders/conv3x3_16to16_prelu.hlsl ${CORE_BINARY_DIR}/include/AC/Core/Processor/DirectX/Shaders/conv3x3_16to16_prelu.hpp conv3x3_16to16_prelu)
    generate_hlsl_shader_header(${CORE_SOURCE_DIR}/src/processor/directx/shaders/conv3x3_16to16_identity_add.hlsl ${CORE_BINARY_DIR}/include/AC/Core/Processor/DirectX/Shaders/conv3x3_16to16_identity_add.hpp conv3x3_16to16_identity_add)
    generate_hlsl_shader_header(${CORE_SOURCE_DIR}/src/processor/directx/shaders/conv3x3_16to16_prelu_conv1x1_16to16_add_prelu.hlsl ${CORE_BINARY_DIR}/include/AC/Core/Processor/DirectX/Shaders/conv3x3_16to16_prelu_conv1x1_16to16_add_prelu.hpp conv3x3_16to16_prelu_conv1x1_16to16_add_prelu)
    generate_hlsl_shader_header(${CORE_SOURCE_DIR}/src/processor/directx/shaders/conv3x3_32to32_relu.hlsl ${CORE_BINARY_DIR}/include/AC/Core/Processor/DirectX/Shaders/conv3x3_32to32_relu.hpp conv3x3_32to32_relu)
    generate_hlsl_shader_header(${CORE_SOURCE_DIR}/src/processor/directx/shaders/conv3x3_32to32_identity_add.hlsl ${CORE_BINARY_DIR}/include/AC/Core/Processor/DirectX/Shaders/conv3x3_32to32_identity_add.hpp conv3x3_32to32_identity_add)
    generate_hlsl_shader_header(${CORE_SOURCE_DIR}/src/processor/directx/shaders/conv3x3_1to8_relu.hlsl ${CORE_BINARY_DIR}/include/AC/Core/Processor/DirectX/Shaders/conv3x3_1to8_relu.hpp conv3x3_1to8_relu)
    generate_hlsl_shader_header(${CORE_SOURCE_DIR}/src/processor/directx/shaders/conv3x3_1to8_prelu.hlsl ${CORE_BINARY_DIR}/include/AC/Core/Processor/DirectX/Shaders/conv3x3_1to8_prelu.hpp conv3x3_1to8_prelu)
    generate_hlsl_shader_header(${CORE_SOURCE_DIR}/src/processor/directx/shaders/conv3x3_1to8_identity.hlsl ${CORE_BINARY_DIR}/include/AC/Core/Processor/DirectX/Shaders/conv3x3_1to8_identity.hpp conv3x3_1to8_identity)
    generate_hlsl_shader_header(${CORE_SOURCE_DIR}/src/processor/directx/shaders/conv3x3_1to16_identity.hlsl ${CORE_BINARY_DIR}/include/AC/Core/Processor/DirectX/Shaders/conv3x3_1to16_identity.hpp conv3x3_1to16_identity)
    generate_hlsl_shader_header(${CORE_SOURCE_DIR}/src/processor/directx/shaders/conv3x3_1to32_identity.hlsl ${CORE_BINARY_DIR}/include/AC/Core/Processor/DirectX/Shaders/conv3x3_1to32_identity.hpp conv3x3_1to32_identity)
    generate_hlsl_shader_header(${CORE_SOURCE_DIR}/src/processor/directx/shaders/conv5x5_1to8_identity.hlsl ${CORE_BINARY_DIR}/include/AC/Core/Processor/DirectX/Shaders/conv5x5_1to8_identity.hpp conv5x5_1to8_identity)
    generate_hlsl_shader_header(${CORE_SOURCE_DIR}/src/processor/directx/shaders/conv5x5_1to16_identity.hlsl ${CORE_BINARY_DIR}/include/AC/Core/Processor/DirectX/Shaders/conv5x5_1to16_identity.hpp conv5x5_1to16_identity)
    generate_hlsl_shader_header(${CORE_SOURCE_DIR}/src/processor/directx/shaders/conv3x3_8to8_relu_deconv2x2_8to1.hlsl ${CORE_BINARY_DIR}/include/AC/Core/Processor/DirectX/Shaders/conv3x3_8to8_relu_deconv2x2_8to1.hpp conv3x3_8to8_relu_deconv2x2_8to1)
    generate_hlsl_shader_header(${CORE_SOURCE_DIR}/src/processor/directx/shaders/conv3x3_8to4_identity_pixelshuffle_4to1_add.hlsl ${CORE_BINARY_DIR}/include/AC/Core/Processor/DirectX/Shaders/conv3x3_8to4_identity_pixelshuffle_4to1_add.hpp conv3x3_8to4_identity_pixelshuffle_4to1_add)
    generate_hlsl_shader_header(${CORE_SOURCE_DIR}/src/processor/directx/shaders/conv3x3_8to4_identity_pixelshuffle_4to1.hlsl ${CORE_BINARY_DIR}/include/AC/Core/Processor/DirectX/Shaders/conv3x3_8to4_identity_pixelshuffle_4to1.hpp conv3x3_8to4_identity_pixelshuffle_4to1)
    generate_hlsl_shader_header(${CORE_SOURCE_DIR}/src/processor/directx/shaders/conv3x3_16to4_identity_pixelshuffle_4to1.hlsl ${CORE_BINARY_DIR}/include/AC/Core/Processor/DirectX/Shaders/conv3x3_16to4_identity_pixelshuffle_4to1.hpp conv3x3_16to4_identity_pixelshuffle_4to1)
    generate_hlsl_shader_header(${CORE_SOURCE_DIR}/src/processor/directx/shaders/conv3x3_32to4_identity_pixelshuffle_4to1.hlsl ${CORE_BINARY_DIR}/include/AC/Core/Processor/DirectX/Shaders/conv3x3_32to4_identity_pixelshuffle_4to1.hpp conv3x3_32to4_identity_pixelshuffle_4to1)
endif()
if(AC_CORE_WITH_OPENCL)
    include(${DEPENDENCY_DIR}/opencl.cmake)
    include(${CMAKE_DIR}/GenOpenCLKernelHeader.cmake)

    generate_opencl_kernel_header(${CORE_SOURCE_DIR}/src/processor/opencl/kernels/CommonKernel.cl ${CORE_BINARY_DIR}/include/AC/Core/Processor/OpenCL/Kernels/CommonKernel.hpp Common)
    generate_opencl_kernel_header(${CORE_SOURCE_DIR}/src/processor/opencl/kernels/ACNetLegacyKernel.cl ${CORE_BINARY_DIR}/include/AC/Core/Processor/OpenCL/Kernels/ACNetLegacyKernel.hpp ACNetLegacy)
    generate_opencl_kernel_header(${CORE_SOURCE_DIR}/src/processor/opencl/kernels/ACNetKernel.cl ${CORE_BINARY_DIR}/include/AC/Core/Processor/OpenCL/Kernels/ACNetKernel.hpp ACNet)
    generate_opencl_kernel_header(${CORE_SOURCE_DIR}/src/processor/opencl/kernels/ARNetKernel.cl ${CORE_BINARY_DIR}/include/AC/Core/Processor/OpenCL/Kernels/ARNetKernel.hpp ARNet)
    generate_opencl_kernel_header(${CORE_SOURCE_DIR}/src/processor/opencl/kernels/ArtCNNF16Kernel.cl ${CORE_BINARY_DIR}/include/AC/Core/Processor/OpenCL/Kernels/ArtCNNF16Kernel.hpp ArtCNNF16)
    generate_opencl_kernel_header(${CORE_SOURCE_DIR}/src/processor/opencl/kernels/ArtCNNF32Kernel.cl ${CORE_BINARY_DIR}/include/AC/Core/Processor/OpenCL/Kernels/ArtCNNF32Kernel.hpp ArtCNNF32)
    generate_opencl_kernel_header(${CORE_SOURCE_DIR}/src/processor/opencl/kernels/FSRCNNXF8Kernel.cl ${CORE_BINARY_DIR}/include/AC/Core/Processor/OpenCL/Kernels/FSRCNNXF8Kernel.hpp FSRCNNXF8)
    generate_opencl_kernel_header(${CORE_SOURCE_DIR}/src/processor/opencl/kernels/FSRCNNXF16Kernel.cl ${CORE_BINARY_DIR}/include/AC/Core/Processor/OpenCL/Kernels/FSRCNNXF16Kernel.hpp FSRCNNXF16)
endif()

include(${CMAKE_DIR}/GenCPUProcessorBackend.cmake)

generate_cpu_processor_backend(Generic generic Generic.hpp ${CORE_BINARY_DIR}/src/processor/cpu/Generic.cpp)
if(AC_CORE_WITH_EIGEN3)
    generate_cpu_processor_backend(Eigen3 eigen3 Eigen3.hpp ${CORE_BINARY_DIR}/src/processor/cpu/Eigen3.cpp)
endif()
if(AC_CORE_WITH_SSE)
    generate_cpu_processor_backend(SSE sse X86/SSE.hpp ${CORE_BINARY_DIR}/src/processor/cpu/x86/SSE.cpp)
endif()
if(AC_CORE_WITH_AVX)
    generate_cpu_processor_backend(AVX avx X86/AVX.hpp ${CORE_BINARY_DIR}/src/processor/cpu/x86/AVX.cpp)
endif()
if(AC_CORE_WITH_FMA)
    generate_cpu_processor_backend(FMA fma X86/AVX.hpp ${CORE_BINARY_DIR}/src/processor/cpu/x86/FMA.cpp)
endif()
if(AC_CORE_WITH_AVX512)
    generate_cpu_processor_backend(AVX512 avx512 X86/AVX512.hpp ${CORE_BINARY_DIR}/src/processor/cpu/x86/AVX512.cpp)
endif()
if(AC_CORE_WITH_NEON)
    generate_cpu_processor_backend(NEON neon ARM/NEON.hpp ${CORE_BINARY_DIR}/src/processor/cpu/arm/NEON.cpp)
endif()
if(AC_CORE_WITH_RVV)
    generate_cpu_processor_backend(RVV rvv RISCV/RVV.hpp ${CORE_BINARY_DIR}/src/processor/cpu/riscv/RVV.cpp)
endif()
if(AC_CORE_WITH_LSX)
    generate_cpu_processor_backend(LSX lsx LoongArch/LSX.hpp ${CORE_BINARY_DIR}/src/processor/cpu/loongarch/LSX.cpp)
endif()
if(AC_CORE_WITH_LASX)
    generate_cpu_processor_backend(LASX lasx LoongArch/LASX.hpp ${CORE_BINARY_DIR}/src/processor/cpu/loongarch/LASX.cpp)
endif()
if(AC_CORE_WITH_MSA)
    generate_cpu_processor_backend(MSA msa MIPS/MSA.hpp ${CORE_BINARY_DIR}/src/processor/cpu/mips/MSA.cpp)
endif()
if(AC_CORE_WITH_ALTIVEC)
    generate_cpu_processor_backend(AltiVec altivec PowerPC/AltiVec.hpp ${CORE_BINARY_DIR}/src/processor/cpu/powerpc/AltiVec.cpp)
endif()
if(AC_CORE_WITH_VSX)
    generate_cpu_processor_backend(VSX vsx PowerPC/AltiVec.hpp ${CORE_BINARY_DIR}/src/processor/cpu/powerpc/VSX.cpp)
endif()
if(AC_CORE_WITH_WASM_SIMD128)
    generate_cpu_processor_backend(WASMSIMD128 wasm_simd128 WASM/SIMD128.hpp ${CORE_BINARY_DIR}/src/processor/cpu/wasm/SIMD128.cpp)
endif()
if(AC_CORE_WITH_WASM_RELAXED_SIMD)
    generate_cpu_processor_backend(WASMRelaxedSIMD wasm_relaxed_simd WASM/SIMD128.hpp ${CORE_BINARY_DIR}/src/processor/cpu/wasm/RelaxedSIMD.cpp)
endif()

include(${CMAKE_DIR}/GenImageResizeSIMD.cmake)

if(AC_CORE_WITH_SSE2)
    generate_image_resize_simd(SSE2 ${CORE_BINARY_DIR}/src/simd/ImageResizeSSE2.cpp)
endif()
if(AC_CORE_WITH_AVX)
    generate_image_resize_simd(AVX ${CORE_BINARY_DIR}/src/simd/ImageResizeAVX.cpp)
endif()
if(AC_CORE_WITH_AVX2)
    generate_image_resize_simd(AVX2 ${CORE_BINARY_DIR}/src/simd/ImageResizeAVX2.cpp)
endif()
if(AC_CORE_WITH_NEON)
    generate_image_resize_simd(NEON ${CORE_BINARY_DIR}/src/simd/ImageResizeNEON.cpp)
endif()
if(AC_CORE_WITH_WASM_SIMD128)
    generate_image_resize_simd(WASM ${CORE_BINARY_DIR}/src/simd/ImageResizeWASM.cpp)
endif()

if(AC_SHARED_LIB)
    add_library(ac SHARED)
else()
    add_library(ac STATIC)
endif()
add_library(AC::Core ALIAS ac)

target_sources(ac PRIVATE
    ${CORE_SOURCE_DIR}/src/Alloc.cpp
    ${CORE_SOURCE_DIR}/src/Image.cpp
    ${CORE_SOURCE_DIR}/src/ImageIO.cpp
    ${CORE_SOURCE_DIR}/src/ImageProcess.cpp
    ${CORE_SOURCE_DIR}/src/ImageResize.cpp
    ${CORE_SOURCE_DIR}/src/Model.cpp
    ${CORE_SOURCE_DIR}/src/SIMD.cpp
    ${CORE_SOURCE_DIR}/src/processor/Processor.cpp
    ${CORE_SOURCE_DIR}/src/processor/cpu/CPUProcessor.cpp
    $<$<BOOL:${AC_CORE_WITH_OPENCL}>:${CORE_SOURCE_DIR}/src/processor/opencl/OpenCLProcessor.cpp>
    $<$<BOOL:${AC_CORE_WITH_CUDA}>:${CORE_SOURCE_DIR}/src/processor/cuda/CUDAProcessor.cpp>
    $<$<BOOL:${AC_CORE_WITH_CUDA}>:${CORE_SOURCE_DIR}/src/processor/cuda/Kernel.cu>
    $<$<BOOL:${AC_CORE_WITH_VULKAN}>:${CORE_SOURCE_DIR}/src/processor/vulkan/VulkanProcessor.cpp>
    $<$<BOOL:${AC_CORE_WITH_DIRECTX11}>:${CORE_SOURCE_DIR}/src/processor/directx/DirectX11Processor.cpp>

    ${CORE_BINARY_DIR}/src/processor/cpu/Generic.cpp
    $<$<BOOL:${AC_CORE_WITH_EIGEN3}>:${CORE_BINARY_DIR}/src/processor/cpu/Eigen3.cpp>
    $<$<BOOL:${AC_CORE_WITH_SSE}>:${CORE_BINARY_DIR}/src/processor/cpu/x86/SSE.cpp>
    $<$<BOOL:${AC_CORE_WITH_AVX}>:${CORE_BINARY_DIR}/src/processor/cpu/x86/AVX.cpp>
    $<$<BOOL:${AC_CORE_WITH_FMA}>:${CORE_BINARY_DIR}/src/processor/cpu/x86/FMA.cpp>
    $<$<BOOL:${AC_CORE_WITH_AVX512}>:${CORE_BINARY_DIR}/src/processor/cpu/x86/AVX512.cpp>
    $<$<BOOL:${AC_CORE_WITH_NEON}>:${CORE_BINARY_DIR}/src/processor/cpu/arm/NEON.cpp>
    $<$<BOOL:${AC_CORE_WITH_RVV}>:${CORE_BINARY_DIR}/src/processor/cpu/riscv/RVV.cpp>
    $<$<BOOL:${AC_CORE_WITH_LSX}>:${CORE_BINARY_DIR}/src/processor/cpu/loongarch/LSX.cpp>
    $<$<BOOL:${AC_CORE_WITH_LASX}>:${CORE_BINARY_DIR}/src/processor/cpu/loongarch/LASX.cpp>
    $<$<BOOL:${AC_CORE_WITH_MSA}>:${CORE_BINARY_DIR}/src/processor/cpu/mips/MSA.cpp>
    $<$<BOOL:${AC_CORE_WITH_ALTIVEC}>:${CORE_BINARY_DIR}/src/processor/cpu/powerpc/AltiVec.cpp>
    $<$<BOOL:${AC_CORE_WITH_VSX}>:${CORE_BINARY_DIR}/src/processor/cpu/powerpc/VSX.cpp>
    $<$<BOOL:${AC_CORE_WITH_WASM_SIMD128}>:${CORE_BINARY_DIR}/src/processor/cpu/wasm/SIMD128.cpp>
    $<$<BOOL:${AC_CORE_WITH_WASM_RELAXED_SIMD}>:${CORE_BINARY_DIR}/src/processor/cpu/wasm/RelaxedSIMD.cpp>

    $<$<BOOL:${AC_CORE_WITH_SSE2}>:${CORE_BINARY_DIR}/src/simd/ImageResizeSSE2.cpp>
    $<$<BOOL:${AC_CORE_WITH_AVX}>:${CORE_BINARY_DIR}/src/simd/ImageResizeAVX.cpp>
    $<$<BOOL:${AC_CORE_WITH_AVX2}>:${CORE_BINARY_DIR}/src/simd/ImageResizeAVX2.cpp>
    $<$<BOOL:${AC_CORE_WITH_NEON}>:${CORE_BINARY_DIR}/src/simd/ImageResizeNEON.cpp>
    $<$<BOOL:${AC_CORE_WITH_WASM_SIMD128}>:${CORE_BINARY_DIR}/src/simd/ImageResizeWASM.cpp>
)

target_include_directories(ac PUBLIC
    $<BUILD_INTERFACE:${CORE_SOURCE_DIR}/include>
    $<BUILD_INTERFACE:${CORE_BINARY_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)

target_include_directories(ac PRIVATE $<BUILD_INTERFACE:${CORE_SOURCE_DIR}/internal>)

# We don't need setting any cpu arch flag for the real MSVC, setting it may actually degrade performance.
# But we must set cpu arch flag for a fake MSVC (e.g., ClangCL).
if(NOT CMAKE_CXX_COMPILER_ID MATCHES "MSVC" AND CMAKE_CXX_COMPILER_FRONTEND_VARIANT MATCHES "MSVC")
    if(AC_CORE_WITH_SSE AND BUILD_ARCH_32BIT)
        set_source_files_properties(${CORE_BINARY_DIR}/src/processor/cpu/x86/SSE.cpp PROPERTIES COMPILE_OPTIONS "/arch:SSE")
    endif()
    if(AC_CORE_WITH_SSE2 AND BUILD_ARCH_32BIT)
        set_source_files_properties(${CORE_BINARY_DIR}/src/simd/ImageResizeSSE2.cpp PROPERTIES COMPILE_OPTIONS "/arch:SSE2")
    endif()
    if(AC_CORE_WITH_AVX)
        set_source_files_properties(${CORE_BINARY_DIR}/src/processor/cpu/x86/AVX.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX")
        set_source_files_properties(${CORE_BINARY_DIR}/src/simd/ImageResizeAVX.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX")
    endif()
    if(AC_CORE_WITH_FMA)
        set_source_files_properties(${CORE_BINARY_DIR}/src/processor/cpu/x86/FMA.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
    endif()
    if(AC_CORE_WITH_AVX2)
        set_source_files_properties(${CORE_BINARY_DIR}/src/simd/ImageResizeAVX2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
    endif()
    if(AC_CORE_WITH_AVX512)
        set_source_files_properties(${CORE_BINARY_DIR}/src/processor/cpu/x86/AVX512.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
    endif()
    if(AC_CORE_WITH_NEON)
        set_source_files_properties(${CORE_BINARY_DIR}/src/processor/cpu/arm/NEON.cpp PROPERTIES COMPILE_OPTIONS "/arch:armv8.0")
        set_source_files_properties(${CORE_BINARY_DIR}/src/simd/ImageResizeNEON.cpp PROPERTIES COMPILE_OPTIONS "/arch:armv8.0")
    endif()
elseif(NOT CMAKE_CXX_COMPILER_ID MATCHES "MSVC")
    if(AC_CORE_WITH_SSE)
        set_source_files_properties(${CORE_BINARY_DIR}/src/processor/cpu/x86/SSE.cpp PROPERTIES COMPILE_OPTIONS "-msse")
    endif()
    if(AC_CORE_WITH_SSE2)
        set_source_files_properties(${CORE_BINARY_DIR}/src/simd/ImageResizeSSE2.cpp PROPERTIES COMPILE_OPTIONS "-msse2")
    endif()
    if(AC_CORE_WITH_AVX)
        set_source_files_properties(${CORE_BINARY_DIR}/src/processor/cpu/x86/AVX.cpp PROPERTIES COMPILE_OPTIONS "-mavx")
        set_source_files_properties(${CORE_BINARY_DIR}/src/simd/ImageResizeAVX.cpp PROPERTIES COMPILE_OPTIONS "-mavx")
    endif()
    if(AC_CORE_WITH_FMA)
        set_source_files_properties(${CORE_BINARY_DIR}/src/processor/cpu/x86/FMA.cpp PROPERTIES COMPILE_OPTIONS "-mavx;-mfma")
    endif()
    if(AC_CORE_WITH_AVX2)
        set_source_files_properties(${CORE_BINARY_DIR}/src/simd/ImageResizeAVX2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
    endif()
    if(AC_CORE_WITH_AVX512)
        set_source_files_properties(${CORE_BINARY_DIR}/src/processor/cpu/x86/AVX512.cpp PROPERTIES COMPILE_OPTIONS "-mavx512f;-mfma")
    endif()
    if(AC_CORE_WITH_NEON)
        set_source_files_properties(${CORE_BINARY_DIR}/src/processor/cpu/arm/NEON.cpp PROPERTIES COMPILE_OPTIONS "$<IF:$<BOOL:${BUILD_ARCH_32BIT}>,-mfpu=neon-vfpv4,-march=armv8-a>")
        set_source_files_properties(${CORE_BINARY_DIR}/src/simd/ImageResizeNEON.cpp PROPERTIES COMPILE_OPTIONS "$<IF:$<BOOL:${BUILD_ARCH_32BIT}>,-mfpu=neon-vfpv4,-march=armv8-a>")
    endif()
    if(AC_CORE_WITH_RVV)
        set_source_files_properties(${CORE_BINARY_DIR}/src/processor/cpu/riscv/RVV.cpp PROPERTIES COMPILE_OPTIONS "$<IF:$<BOOL:${BUILD_ARCH_32BIT}>,-march=rv32gcv,-march=rv64gcv>")
    endif()
    if(AC_CORE_WITH_LSX)
        set_source_files_properties(${CORE_BINARY_DIR}/src/processor/cpu/loongarch/LSX.cpp PROPERTIES COMPILE_OPTIONS "-mlsx")
    endif()
    if(AC_CORE_WITH_LASX)
        set_source_files_properties(${CORE_BINARY_DIR}/src/processor/cpu/loongarch/LASX.cpp PROPERTIES COMPILE_OPTIONS "-mlasx")
    endif()
    if(AC_CORE_WITH_MSA)
        set_source_files_properties(${CORE_BINARY_DIR}/src/processor/cpu/mips/MSA.cpp PROPERTIES COMPILE_OPTIONS "-mmsa;-mhard-float;-mfp64;-mnan=2008")
    endif()
    if(AC_CORE_WITH_ALTIVEC)
        set_source_files_properties(${CORE_BINARY_DIR}/src/processor/cpu/powerpc/AltiVec.cpp PROPERTIES COMPILE_OPTIONS "-maltivec")
    endif()
    if(AC_CORE_WITH_VSX)
        set_source_files_properties(${CORE_BINARY_DIR}/src/processor/cpu/powerpc/VSX.cpp PROPERTIES COMPILE_OPTIONS "-mvsx")
    endif()
    if(AC_CORE_WITH_WASM_SIMD128)
        set_source_files_properties(${CORE_BINARY_DIR}/src/processor/cpu/wasm/SIMD128.cpp PROPERTIES COMPILE_OPTIONS "-msimd128")
        set_source_files_properties(${CORE_BINARY_DIR}/src/simd/ImageResizeWASM.cpp PROPERTIES COMPILE_OPTIONS "-msimd128")
    endif()
    if(AC_CORE_WITH_WASM_RELAXED_SIMD)
        set_source_files_properties(${CORE_BINARY_DIR}/src/processor/cpu/wasm/RelaxedSIMD.cpp PROPERTIES COMPILE_OPTIONS "-msimd128;-mrelaxed-simd")
    endif()
endif()

# aligned malloc
include(CheckIncludeFileCXX)
include(CheckCXXSymbolExists)
check_include_file_cxx(malloc.h AC_CORE_HAVE_MALLOC_H)
if (AC_CORE_HAVE_MALLOC_H)
    check_cxx_symbol_exists(_aligned_malloc malloc.h AC_CORE_HAVE_WIN32_ALIGNED_MALLOC)
    check_cxx_symbol_exists(_aligned_free malloc.h AC_CORE_HAVE_WIN32_ALIGNED_FREE)
    check_cxx_symbol_exists(memalign malloc.h AC_CORE_HAVE_UNIX_MEMALIGN)
endif()
check_cxx_symbol_exists(std::aligned_alloc cstdlib AC_CORE_HAVE_STD_ALIGNED_ALLOC)
check_cxx_symbol_exists(posix_memalign stdlib.h AC_CORE_HAVE_POSIX_MEMALIGN)
#float16
include(CheckCXXSourceCompiles)
check_cxx_source_compiles("__fp16 toHalf(float v) { return static_cast<__fp16>(v); } float toFloat(__fp16 v) { return static_cast<float>(v); } int main() { __fp16 h = toHalf(1.0f); float f = toFloat(h); return 0; }" AC_CORE_HAVE_ARM_FP16)

if (NOT AC_CORE_HAVE_ARM_FP16)
    include(${DEPENDENCY_DIR}/half.cmake)
    set(AC_CORE_WITH_HALF ON)
endif()

target_link_libraries(ac PRIVATE
    ac_util_misc ac_util_threads ac_util_parallel
    dep::stb
    $<$<BOOL:${AC_CORE_WITH_RUAPU}>:dep::ruapu>
    $<$<BOOL:${AC_CORE_WITH_CPU_FEATURES}>:dep::cpu_features>
    $<$<BOOL:${AC_CORE_WITH_FPNG}>:dep::fpng>
    $<$<BOOL:${AC_CORE_WITH_HALF}>:dep::half>
    $<$<BOOL:${AC_CORE_WITH_EIGEN3}>:dep::eigen3>
    $<$<BOOL:${AC_CORE_WITH_OPENCL}>:dep::opencl>
    $<$<BOOL:${AC_CORE_WITH_CUDA}>:dep::cuda>
    $<$<BOOL:${AC_CORE_WITH_VULKAN}>:dep::vulkan dep::glslang>
    $<$<BOOL:${AC_CORE_WITH_DIRECTX11}>:dep::directx11>
)

set(AC_CORE_FEATURE_LIST
    generic
    $<$<BOOL:${AC_CORE_WITH_EIGEN3}>:eigen3>
    $<$<BOOL:${AC_CORE_WITH_SSE}>:sse>
    $<$<BOOL:${AC_CORE_WITH_SSE2}>:sse2>
    $<$<BOOL:${AC_CORE_WITH_AVX}>:avx>
    $<$<BOOL:${AC_CORE_WITH_FMA}>:fma>
    $<$<BOOL:${AC_CORE_WITH_AVX2}>:avx2>
    $<$<BOOL:${AC_CORE_WITH_AVX512}>:avx512>
    $<$<BOOL:${AC_CORE_WITH_NEON}>:neon>
    $<$<BOOL:${AC_CORE_WITH_RVV}>:rvv>
    $<$<BOOL:${AC_CORE_WITH_LSX}>:lsx>
    $<$<BOOL:${AC_CORE_WITH_LASX}>:lasx>
    $<$<BOOL:${AC_CORE_WITH_MSA}>:msa>
    $<$<BOOL:${AC_CORE_WITH_ALTIVEC}>:altivec>
    $<$<BOOL:${AC_CORE_WITH_VSX}>:vsx>
    $<$<BOOL:${AC_CORE_WITH_WASM_SIMD128}>:wasm_simd128>
    $<$<BOOL:${AC_CORE_WITH_WASM_RELAXED_SIMD}>:wasm_relaxed_simd>
    $<$<BOOL:${AC_CORE_WITH_OPENCL}>:opencl>
    $<$<BOOL:${AC_CORE_WITH_CUDA}>:cuda>
    $<$<BOOL:${AC_CORE_WITH_VULKAN}>:vulkan>
    $<$<BOOL:${AC_CORE_WITH_DIRECTX11}>:directx11>
)

target_compile_definitions(ac PUBLIC
    $<$<BOOL:${AC_CORE_WITH_EIGEN3}>:AC_CORE_WITH_EIGEN3>
    $<$<BOOL:${AC_CORE_WITH_SSE}>:AC_CORE_WITH_SSE>
    $<$<BOOL:${AC_CORE_WITH_SSE2}>:AC_CORE_WITH_SSE2>
    $<$<BOOL:${AC_CORE_WITH_AVX}>:AC_CORE_WITH_AVX>
    $<$<BOOL:${AC_CORE_WITH_FMA}>:AC_CORE_WITH_FMA>
    $<$<BOOL:${AC_CORE_WITH_AVX2}>:AC_CORE_WITH_AVX2>
    $<$<BOOL:${AC_CORE_WITH_AVX512}>:AC_CORE_WITH_AVX512>
    $<$<BOOL:${AC_CORE_WITH_NEON}>:AC_CORE_WITH_NEON>
    $<$<BOOL:${AC_CORE_WITH_RVV}>:AC_CORE_WITH_RVV>
    $<$<BOOL:${AC_CORE_WITH_LSX}>:AC_CORE_WITH_LSX>
    $<$<BOOL:${AC_CORE_WITH_LASX}>:AC_CORE_WITH_LASX>
    $<$<BOOL:${AC_CORE_WITH_MSA}>:AC_CORE_WITH_MSA>
    $<$<BOOL:${AC_CORE_WITH_ALTIVEC}>:AC_CORE_WITH_ALTIVEC>
    $<$<BOOL:${AC_CORE_WITH_VSX}>:AC_CORE_WITH_VSX>
    $<$<BOOL:${AC_CORE_WITH_WASM_SIMD128}>:AC_CORE_WITH_WASM_SIMD128>
    $<$<BOOL:${AC_CORE_WITH_WASM_RELAXED_SIMD}>:AC_CORE_WITH_WASM_RELAXED_SIMD>
    $<$<BOOL:${AC_CORE_WITH_OPENCL}>:AC_CORE_WITH_OPENCL>
    $<$<BOOL:${AC_CORE_WITH_CUDA}>:AC_CORE_WITH_CUDA>
    $<$<BOOL:${AC_CORE_WITH_VULKAN}>:AC_CORE_WITH_VULKAN>
    $<$<BOOL:${AC_CORE_WITH_DIRECTX11}>:AC_CORE_WITH_DIRECTX11>
    $<$<BOOL:${AC_CORE_ENABLE_FAST_MATH}>:AC_CORE_ENABLE_FAST_MATH>
    $<$<BOOL:${AC_CORE_DISABLE_IMAGE_IO}>:AC_CORE_DISABLE_IMAGE_IO>
    $<$<AND:$<BOOL:${AC_CORE_HAVE_WIN32_ALIGNED_MALLOC}>,$<BOOL:${AC_CORE_HAVE_WIN32_ALIGNED_FREE}>>:AC_CORE_HAVE_WIN32_ALIGNED_MALLOC>
    $<$<BOOL:${AC_CORE_HAVE_STD_ALIGNED_ALLOC}>:AC_CORE_HAVE_STD_ALIGNED_ALLOC>
    $<$<BOOL:${AC_CORE_HAVE_POSIX_MEMALIGN}>:AC_CORE_HAVE_POSIX_MEMALIGN>
    $<$<BOOL:${AC_CORE_HAVE_UNIX_MEMALIGN}>:AC_CORE_HAVE_UNIX_MEMALIGN>
    $<$<BOOL:${AC_CORE_HAVE_ARM_FP16}>:AC_CORE_HAVE_ARM_FP16>
    $<$<BOOL:${AC_CORE_WITH_HALF}>:AC_CORE_WITH_HALF>
    $<$<BOOL:${AC_CORE_WITH_FPNG}>:AC_CORE_WITH_FPNG>
    $<$<BOOL:${AC_CORE_WITH_RUAPU}>:AC_CORE_WITH_RUAPU>
    $<$<BOOL:${AC_CORE_WITH_CPU_FEATURES}>:AC_CORE_WITH_CPU_FEATURES>

    AC_CORE_MALLOC_ALIGN=$<IF:$<BOOL:${AC_CORE_WITH_AVX512}>,64,$<IF:$<BOOL:${AC_CORE_WITH_AVX}>,32,16>>
    AC_CORE_PARAM_ALIGN=$<IF:$<BOOL:${AC_CORE_WITH_AVX512}>,64,$<IF:$<BOOL:${AC_CORE_WITH_AVX}>,32,16>>
    AC_CORE_STRIDE_ALIGN=4

    AC_CORE_VERSION_STR="${AC_CORE_VERSION_STR}"
    AC_CORE_FEATURES="$<JOIN:${AC_CORE_FEATURE_LIST}, >"
)

if(AC_CORE_ENABLE_FAST_MATH)
    if(CMAKE_CXX_COMPILER_ID MATCHES "MSVC" OR CMAKE_CXX_COMPILER_FRONTEND_VARIANT MATCHES "MSVC")
        target_compile_options(ac PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/fp:fast>)
    else()
        target_compile_options(ac PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-ffast-math>)
    endif()
    if(CMAKE_CUDA_COMPILER_ID MATCHES "NVIDIA")
        target_compile_options(ac PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-use_fast_math>)
    endif()
endif()

if(EMSCRIPTEN OR WASI)
    if(EMSCRIPTEN)
        target_link_options(ac PUBLIC -sALLOW_MEMORY_GROWTH=1 -sINITIAL_MEMORY=64MB)
    endif()
    if (AC_CORE_WITH_HALF)
        target_compile_definitions(ac PRIVATE HALF_ENABLE_CPP11_CFENV=0)
    endif()
endif()

ac_check_disable_flags(ac)
ac_check_enable_static_crt(ac)
ac_check_disable_pic(ac)

set_target_properties(ac PROPERTIES
    EXPORT_NAME "Core"
    VERSION ${AC_VERSION_STR}
    SOVERSION ${AC_SOVERSION_STR}
)

include(GenerateExportHeader)
generate_export_header(ac
    BASE_NAME "AC_CORE"
    EXPORT_FILE_NAME ${CORE_BINARY_DIR}/include/ACCoreExport.hpp
)

install(
    TARGETS ac EXPORT AC
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)

install(DIRECTORY ${CORE_SOURCE_DIR}/include/ ${CORE_BINARY_DIR}/include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
