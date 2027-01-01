if(NOT TARGET dep::vulkan)
    add_library(dep_vulkan_headers INTERFACE IMPORTED)
    find_package(VulkanHeaders QUIET)
    if(NOT VulkanHeaders_FOUND)
        message(STATUS "dep: vulkan headers not found, will be fetched online.")
        function(dep_vulkan_headers_fetch)
            set(CMAKE_POLICY_DEFAULT_CMP0077 NEW)
            set(VULKAN_HEADERS_ENABLE_TESTS OFF)
            set(VULKAN_HEADERS_ENABLE_INSTALL OFF)
            set(VULKAN_HEADERS_ENABLE_MODULE OFF)
            FetchContent_Declare(
                vulkan_headers
                GIT_REPOSITORY https://github.com/KhronosGroup/Vulkan-Headers.git
                GIT_TAG main
            )
            FetchContent_MakeAvailable(vulkan_headers)
        endfunction()
        dep_vulkan_headers_fetch()
    endif()
    target_link_libraries(dep_vulkan_headers INTERFACE Vulkan::Headers)
    target_compile_definitions(dep_vulkan_headers INTERFACE VK_NO_PROTOTYPES)

    add_library(dep_vma INTERFACE IMPORTED)
    find_package(VulkanMemoryAllocator QUIET)
    if(NOT VulkanMemoryAllocator_FOUND)
        message(STATUS "dep: vulkan vma not found, will be fetched online.")
        function(dep_vma_fetch)
            set(CMAKE_POLICY_DEFAULT_CMP0077 NEW)
            set(VMA_ENABLE_INSTALL OFF)
            set(VMA_BUILD_DOCUMENTATION OFF)
            set(VMA_BUILD_SAMPLES OFF)
            FetchContent_Declare(
                vma
                GIT_REPOSITORY https://github.com/GPUOpen-LibrariesAndSDKs/VulkanMemoryAllocator.git
                GIT_TAG master
            )
            FetchContent_MakeAvailable(vma)
        endfunction()
        dep_vma_fetch()
    endif()
    target_link_libraries(dep_vma INTERFACE GPUOpen::VulkanMemoryAllocator)
    target_compile_definitions(dep_vma INTERFACE
        VMA_STATIC_VULKAN_FUNCTIONS=0
        VMA_DYNAMIC_VULKAN_FUNCTIONS=1
    )

    add_library(dep_vulkan INTERFACE IMPORTED)
    target_link_libraries(dep_vulkan INTERFACE dep_vulkan_headers dep_vma)
    add_library(dep::vulkan ALIAS dep_vulkan)
endif()
