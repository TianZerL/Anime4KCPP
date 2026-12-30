function(generate_metal_kernel_header INPUT_FILE_PATH_VAR OUTPUT_FILE_PATH_VAR)
    file(WRITE "${CORE_BINARY_DIR}/filegen/include/AC/Core/Metal/Kernel.metal.hpp.in" [[
#ifndef AC_CORE_METAL_KERNEL_HPP
#define AC_CORE_METAL_KERNEL_HPP
namespace ac::core::metal::kernel
{
    constexpr const char* KernelString = R"AC_METAL(@METAL_KERNEL_CONTENT@)AC_METAL";
}
#endif]])

    file(READ "${INPUT_FILE_PATH_VAR}" METAL_KERNEL_CONTENT)

    configure_file(
        ${CORE_BINARY_DIR}/filegen/include/AC/Core/Metal/Kernel.metal.hpp.in
        ${OUTPUT_FILE_PATH_VAR}
        @ONLY
    )
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${INPUT_FILE_PATH_VAR}")
endfunction()
