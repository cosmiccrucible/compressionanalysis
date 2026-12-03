cmake_minimum_required(VERSION 3.22)

project(ClapSmoke VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

include(FetchContent)

# Same JUCE pin as the wizard. To avoid a download configure with
#   -DFETCHCONTENT_SOURCE_DIR_JUCE=<existing JUCE checkout>
FetchContent_Declare(
    JUCE
    GIT_REPOSITORY https://github.com/juce-framework/JUCE.git
    GIT_TAG        8.0.4
    GIT_SHALLOW    TRUE
)

# CLAP headers (MIT, header-only). SOURCE_SUBDIR points at a folder without a
# CMakeLists.txt so only the download happens; we use <src>/include directly.
FetchContent_Declare(
    clap
    GIT_REPOSITORY https://github.com/free-audio/clap.git
    GIT_TAG        1.2.2
    GIT_SHALLOW    TRUE
    SOURCE_SUBDIR  no-cmake-here
)

FetchContent_MakeAvailable(JUCE clap)

juce_add_console_app(ClapSmoke
    PRODUCT_NAME "ClapSmoke"
)

target_sources(ClapSmoke PRIVATE
    main.cpp
    ../../Source/ClapHost.cpp
)

target_include_directories(ClapSmoke PRIVATE
    ../../Source
    "${clap_SOURCE_DIR}/include"
)

target_compile_definitions(ClapSmoke PRIVATE
    JUCE_WEB_BROWSER=0
    JUCE_USE_CURL=0
    JUCE_MODAL_LOOPS_PERMITTED=1
    JUCE_APPLICATION_NAME_STRING="ClapSmoke"
    JUCE_APPLICATION_VERSION_STRING="0.1.0"
)

target_link_libraries(ClapSmoke
    PRIVATE
        juce::juce_gui_basics
        juce::juce_gui_extra
        juce::juce_audio_basics
    PUBLIC
        juce::juce_recommended_config_flags
        juce::juce_recommended_lto_flags
        juce::juce_recommended_warning_flags
)
