include(${CMAKE_DIR}/MinifierCLikeLanguage.cmake)

function(generate_glsl_shader_header INPUT_FILE_PATH_VAR OUTPUT_FILE_PATH_VAR SHADER_NAME_VAR)
    string(TOUPPER ${SHADER_NAME_VAR} SHADER_NAME_UPPER)

    file(WRITE "${CORE_BINARY_DIR}/filegen/include/AC/Core/Shaders/GLSL/${SHADER_NAME_VAR}.comp.hpp.in" [[
#ifndef AC_CORE_GLSL_SHADER_@SHADER_NAME_UPPER@_COMP_HPP
#define AC_CORE_GLSL_SHADER_@SHADER_NAME_UPPER@_COMP_HPP
namespace ac::core::shader::glsl
{
    constexpr const char* @SHADER_NAME_VAR@ = R"(@GLSL_SHADER_CONTENT_MINIFIED@)";
}
#endif]])

    set(GLSL_SHADER_CONTENT "")
    foreach(INPUT_FILE IN LISTS INPUT_FILE_PATH_VAR)
        file(READ "${INPUT_FILE}" FILE_CONTENT)
        string(APPEND GLSL_SHADER_CONTENT "${FILE_CONTENT}\n")
    endforeach()

    minifier_c_like_language(GLSL_SHADER_CONTENT GLSL_SHADER_CONTENT_MINIFIED)

    configure_file(
        ${CORE_BINARY_DIR}/filegen/include/AC/Core/Shaders/GLSL/${SHADER_NAME_VAR}.comp.hpp.in
        ${OUTPUT_FILE_PATH_VAR}
        @ONLY
    )
endfunction()
