include(${CMAKE_DIR}/MinifierCLikeLanguage.cmake)

function(generate_opencl_kernel_header INPUT_FILE_PATH_VAR OUTPUT_FILE_PATH_VAR KERNEL_NAME_VAR)
    string(TOUPPER ${KERNEL_NAME_VAR} KERNEL_NAME_UPPER)

    file(WRITE "${CORE_BINARY_DIR}/filegen/include/AC/Core/OpenCL/Kernels/${KERNEL_NAME_VAR}Kernel.cl.hpp.in" [[
#ifndef AC_CORE_OPENCL_@KERNEL_NAME_UPPER@_KERNEL_HPP
#define AC_CORE_OPENCL_@KERNEL_NAME_UPPER@_KERNEL_HPP
namespace ac::core::opencl::kernel
{
    constexpr const char* @KERNEL_NAME_VAR@KernelString = R"(@OPENCL_KERNEL_CONTENT_MINIFIED@)";
}
#endif]])

    file(READ "${INPUT_FILE_PATH_VAR}" OPENCL_KERNEL_CONTENT)
    minifier_c_like_language(OPENCL_KERNEL_CONTENT OPENCL_KERNEL_CONTENT_MINIFIED)

    configure_file(
        ${CORE_BINARY_DIR}/filegen/include/AC/Core/OpenCL/Kernels/${KERNEL_NAME_VAR}Kernel.cl.hpp.in
        ${OUTPUT_FILE_PATH_VAR}
        @ONLY
    )
endfunction()
