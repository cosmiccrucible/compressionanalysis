cmake_minimum_required(VERSION 3.22)

project(CompLensWizard VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

include(FetchContent)

# Pinned JUCE (same tag as namforge/vst). To avoid a download, configure with
#   -DFETCHCONTENT_SOURCE_DIR_JUCE=<path to an existing JUCE checkout>
FetchContent_Declare(
    JUCE
    GIT_REPOSITORY https://github.com/juce-framework/JUCE.git
    GIT_TAG        8.0.4
    GIT_SHALLOW    TRUE
)

# CLAP hosting (Source/ClapHost.*). Header-only CLAP SDK, fetched like JUCE. To avoid a download:
#   -DFETCHCONTENT_SOURCE_DIR_CLAP=<path to an existing clap checkout>
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/Source/ClapHost.cpp")
    set(_complens_clap_default ON)
else()
    set(_complens_clap_default OFF)
endif()
option(COMPLENS_WITH_CLAP "Host CLAP plugins (needs Source/ClapHost.cpp)" ${_complens_clap_default})

if(COMPLENS_WITH_CLAP)
    FetchContent_Declare(
        clap
        GIT_REPOSITORY https://github.com/free-audio/clap.git
        GIT_TAG        1.2.2
        GIT_SHALLOW    TRUE
        SOURCE_SUBDIR  no-cmake-here
    )
    FetchContent_MakeAvailable(JUCE clap)
else()
    FetchContent_MakeAvailable(JUCE)
endif()

# ASIO: the Steinberg SDK is not redistributable. Point this at an unpacked SDK
# (the folder that contains "common"). Never copy SDK files into this repo.
set(COMPLENS_ASIO_SDK_DIR "" CACHE PATH "Steinberg ASIO SDK folder (contains common/); empty = no ASIO")

juce_add_gui_app(CompLensWizard
    COMPANY_NAME  "CompLens"
    PRODUCT_NAME  "CompLensWizard"
    VERSION       0.1.0
)

target_sources(CompLensWizard PRIVATE
    Source/Main.cpp
    Source/DuplexTake.cpp
    Source/PluginHost.cpp
    Source/PluginRenderTake.cpp
    Source/PluginRoles.cpp
    Source/TakeRunner.cpp
    Source/EngineClient.cpp
    Source/Project.cpp
    Source/ProbeLibrary.cpp
    Source/SessionController.cpp
    Source/SessionAuto.cpp
    Source/Pages.cpp
    Source/PagesSetup.cpp
    Source/PagesPlan.cpp
    Source/PagesRun.cpp
    Source/MainComponent.cpp
    Source/SelfTest.cpp
    Source/SessionSelfTest.cpp
    Source/ScenarioSelfTest.cpp
    Source/Screenshots.cpp
    Source/Skin.cpp
)

target_include_directories(CompLensWizard PRIVATE Source)

# Shell skin: wood frame (colour jpg + alpha png) and the Crucible Display font (our own, tools/make_display_font.py), embedded as SkinData.
juce_add_binary_data(CompLensWizardSkin NAMESPACE SkinData SOURCES
    Resources/skin/frame_rgb.jpg
    Resources/skin/frame_alpha.png
    Resources/skin/CrucibleDisplay.ttf)

target_compile_definitions(CompLensWizard PRIVATE
    JUCE_WEB_BROWSER=0
    JUCE_USE_CURL=0
    JUCE_PLUGINHOST_VST3=1
    JUCE_PLUGINHOST_LV2=0
    JUCE_PLUGINHOST_AU=0
    JUCE_MODAL_LOOPS_PERMITTED=1
    JUCE_APPLICATION_NAME_STRING="CompLensWizard"
    JUCE_APPLICATION_VERSION_STRING="0.1.0"
)

if(MSVC)
    # JUCE 8.0.4 juce_VST3PluginFormat.cpp (compiled via juce_audio_processors.cpp) triggers
    # C4458 (third-party code). Scoped to that one JUCE translation unit; our sources stay at full warnings.
    set_source_files_properties("${juce_SOURCE_DIR}/modules/juce_audio_processors/juce_audio_processors.cpp"
                                PROPERTIES COMPILE_OPTIONS "/wd4458")
endif()

if(COMPLENS_ASIO_SDK_DIR)
    if(NOT EXISTS "${COMPLENS_ASIO_SDK_DIR}/common/iasiodrv.h")
        message(FATAL_ERROR "COMPLENS_ASIO_SDK_DIR='${COMPLENS_ASIO_SDK_DIR}' has no common/iasiodrv.h")
    endif()
    message(STATUS "CompLensWizard: ASIO enabled (${COMPLENS_ASIO_SDK_DIR})")
    target_include_directories(CompLensWizard PRIVATE "${COMPLENS_ASIO_SDK_DIR}/common")
    target_compile_definitions(CompLensWizard PRIVATE JUCE_ASIO=1)
else()
    message(STATUS "CompLensWizard: ASIO disabled (set COMPLENS_ASIO_SDK_DIR to enable)")
    target_compile_definitions(CompLensWizard PRIVATE JUCE_ASIO=0)
endif()

if(COMPLENS_WITH_CLAP)
    message(STATUS "CompLensWizard: CLAP hosting enabled (clap headers ${clap_SOURCE_DIR}/include)")
    target_sources(CompLensWizard PRIVATE Source/ClapHost.cpp)
    target_include_directories(CompLensWizard PRIVATE "${clap_SOURCE_DIR}/include")
    target_compile_definitions(CompLensWizard PRIVATE COMPLENS_WITH_CLAP=1)
    target_link_libraries(CompLensWizard PRIVATE juce::juce_gui_extra)
else()
    message(STATUS "CompLensWizard: CLAP hosting disabled")
    target_compile_definitions(CompLensWizard PRIVATE COMPLENS_WITH_CLAP=0)
endif()

target_link_libraries(CompLensWizard
    PRIVATE
        CompLensWizardSkin
        juce::juce_audio_utils
        juce::juce_audio_devices
        juce::juce_audio_formats
        juce::juce_audio_processors
    PUBLIC
        juce::juce_recommended_config_flags
        juce::juce_recommended_lto_flags
        juce::juce_recommended_warning_flags
)

# Probe library (phase-1 probes), generated next to the exe after every build. The engine step is
# idempotent, so rebuilds are cheap; it is skipped with a message if python is not found.
set(COMPLENS_PYTHON "D:/Coding/NAMHISEModule/.venv/Scripts/python.exe" CACHE FILEPATH "Python used to generate the probe library")
set(COMPLENS_LABDIR "${CMAKE_CURRENT_SOURCE_DIR}/../compressor-lab" CACHE PATH "compressor-lab folder (contains complens/)")
get_filename_component(_complens_lab "${COMPLENS_LABDIR}" ABSOLUTE)
if(EXISTS "${COMPLENS_PYTHON}")
    add_custom_command(TARGET CompLensWizard POST_BUILD
        COMMAND ${CMAKE_COMMAND}
                "-DPY=${COMPLENS_PYTHON}" "-DLAB=${_complens_lab}"
                "-DOUT=$<TARGET_FILE_DIR:CompLensWizard>/probes/48000" "-DSR=48000"
                -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/GenerateProbes.cmake"
        COMMENT "CompLens: probe library for 48000 Hz"
        VERBATIM)
else()
    message(STATUS "CompLensWizard: python not found at '${COMPLENS_PYTHON}', probe library step skipped (set COMPLENS_PYTHON)")
endif()
