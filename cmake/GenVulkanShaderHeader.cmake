function(minifier_vulkan_shader SRC_VAR DST_VAR)
    string(REGEX REPLACE "//[^\n]*" "" TMP "${${SRC_VAR}}")
    string(REGEX REPLACE "/\\*([^*]|\\*+[^*/])*\\*+/" "" TMP "${TMP}")
    string(REGEX REPLACE "[ \t]+" " " TMP "${TMP}")
    string(REGEX REPLACE "\n[ \t]+" "\n" TMP "${TMP}")
    string(REGEX REPLACE "[ \t]+\n" "\n" TMP "${TMP}")
    string(REGEX REPLACE "\n+" "\n" TMP "${TMP}")
    string(REGEX REPLACE "\\(\n" "(" TMP "${TMP}")
    string(REGEX REPLACE "\n\\)" ")" TMP "${TMP}")
    string(REGEX REPLACE "\\)\n{" "){" TMP "${TMP}")
    string(REGEX REPLACE "[ \t]*,[ \t\r\n]+" "," TMP "${TMP}")
    string(REGEX REPLACE "[ \t]+\\+[ \t\r\n]+" "+" TMP "${TMP}")
    string(REGEX REPLACE "[ \t]+-[ \t\r\n]+" "-" TMP "${TMP}")
    string(REGEX REPLACE "[ \t]+=[ \t\r\n]+" "=" TMP "${TMP}")

    set(${DST_VAR} "${TMP}" PARENT_SCOPE)
endfunction()

function(generate_vulkan_shader_header INPUT_FILE_PATH_VAR OUTPUT_FILE_PATH_VAR SHADER_NAME_VAR)
    string(TOUPPER ${SHADER_NAME_VAR} SHADER_NAME_UPPER)

    file(WRITE "${CORE_BINARY_DIR}/filegen/include/AC/Core/Vulkan/${SHADER_NAME_VAR}.comp.hpp.in" [[
#ifndef AC_CORE_VULKAN_SHADER_@SHADER_NAME_UPPER@_COMP_HPP
#define AC_CORE_VULKAN_SHADER_@SHADER_NAME_UPPER@_COMP_HPP
namespace ac::core::vulkan::shader
{
    constexpr const char* @SHADER_NAME_VAR@ = R"(@VULKAN_SHADER_CONTENT_MINIFIED@)";
}
#endif]])

    set(VULKAN_SHADER_CONTENT "")
    foreach(INPUT_FILE IN LISTS INPUT_FILE_PATH_VAR)
        file(READ "${INPUT_FILE}" FILE_CONTENT)
        string(APPEND VULKAN_SHADER_CONTENT "${FILE_CONTENT}\n")
    endforeach()

    minifier_vulkan_shader(VULKAN_SHADER_CONTENT VULKAN_SHADER_CONTENT_MINIFIED)

    configure_file(
        ${CORE_BINARY_DIR}/filegen/include/AC/Core/Vulkan/${SHADER_NAME_VAR}.comp.hpp.in
        ${OUTPUT_FILE_PATH_VAR}
        @ONLY
    )
endfunction()
