include(${CMAKE_DIR}/MinifierCLikeLanguage.cmake)

function(generate_hlsl_shader_header INPUT_FILE_PATH_VAR OUTPUT_FILE_PATH_VAR SHADER_NAME_VAR)
    string(TOUPPER ${SHADER_NAME_VAR} SHADER_NAME_UPPER)

    file(WRITE "${CORE_BINARY_DIR}/filegen/include/AC/Core/Shaders/HLSL/${SHADER_NAME_VAR}.hlsl.hpp.in" [[
#ifndef AC_CORE_HLSL_SHADER_@SHADER_NAME_UPPER@_COMP_HPP
#define AC_CORE_HLSL_SHADER_@SHADER_NAME_UPPER@_COMP_HPP
namespace ac::core::shader::hlsl
{
    constexpr const char* @SHADER_NAME_VAR@ = R"(@HLSL_SHADER_CONTENT_MINIFIED@)";
}
#endif]])

    set(HLSL_SHADER_CONTENT "")
    foreach(INPUT_FILE IN LISTS INPUT_FILE_PATH_VAR)
        file(READ "${INPUT_FILE}" FILE_CONTENT)
        string(APPEND HLSL_SHADER_CONTENT "${FILE_CONTENT}\n")
    endforeach()

    minifier_c_like_language(HLSL_SHADER_CONTENT HLSL_SHADER_CONTENT_MINIFIED)

    configure_file(
        ${CORE_BINARY_DIR}/filegen/include/AC/Core/Shaders/HLSL/${SHADER_NAME_VAR}.hlsl.hpp.in
        ${OUTPUT_FILE_PATH_VAR}
        @ONLY
    )
endfunction()
