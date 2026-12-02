cmake_minimum_required(VERSION 3.22)

project(SimpleDAW VERSION 3.2.0)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

include(FetchContent)

FetchContent_Declare(JUCE
    GIT_REPOSITORY https://github.com/juce-framework/JUCE.git
    GIT_TAG 8.0.4)

FetchContent_MakeAvailable(JUCE)

juce_add_gui_app(SimpleDAW
    PRODUCT_NAME "SimpleDAW"
    VERSION 3.2.0
    COMPANY_NAME "j5002")

juce_generate_juce_header(SimpleDAW)

target_sources(SimpleDAW PRIVATE SimpleDAW.cpp)

target_compile_definitions(SimpleDAW PRIVATE
    JUCE_WEB_BROWSER=0
    JUCE_USE_CURL=0
    JUCE_PLUGINHOST_VST3=1
    JUCE_APPLICATION_NAME_STRING="$<TARGET_PROPERTY:SimpleDAW,JUCE_PRODUCT_NAME>"
    JUCE_APPLICATION_VERSION_STRING="$<TARGET_PROPERTY:SimpleDAW,JUCE_VERSION>")

target_link_libraries(SimpleDAW PRIVATE
    juce::juce_audio_basics
    juce::juce_audio_devices
    juce::juce_audio_formats
    juce::juce_audio_processors
    juce::juce_audio_utils
    juce::juce_core
    juce::juce_data_structures
    juce::juce_dsp
    juce::juce_events
    juce::juce_graphics
    juce::juce_gui_basics
    juce::juce_gui_extra
    juce::juce_recommended_config_flags
    juce::juce_recommended_lto_flags
    juce::juce_recommended_warning_flags)
