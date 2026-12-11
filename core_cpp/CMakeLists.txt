cmake_minimum_required(VERSION 3.22)
project(core3d_worker LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(BUILD_TESTING "Build unit tests with GoogleTest" ON)

find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs features2d)
find_package(Eigen3 REQUIRED NO_MODULE)
find_package(nlohmann_json REQUIRED)
find_package(OpenMP REQUIRED)

add_library(core3d_lib STATIC
    src/validator.cpp
    src/tri_pass_grid.cpp
)

target_include_directories(core3d_lib PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${OpenCV_INCLUDE_DIRS}
)

target_link_libraries(core3d_lib PUBLIC
    ${OpenCV_LIBS}
    Eigen3::Eigen
    nlohmann_json::nlohmann_json
    OpenMP::OpenMP_CXX
)

target_compile_options(core3d_lib PRIVATE
    -O3
    -Wall
    -Wextra
)

add_executable(core3d_worker
    src/main.cpp
)

target_link_libraries(core3d_worker PRIVATE core3d_lib)
target_compile_options(core3d_worker PRIVATE -O3 -Wall -Wextra)

install(TARGETS core3d_worker RUNTIME DESTINATION bin)

if(BUILD_TESTING)
    enable_testing()
    find_package(GTest REQUIRED)

    add_executable(core3d_tests
        tests/test_validator.cpp
        tests/test_tripass.cpp
    )

    target_link_libraries(core3d_tests PRIVATE
        core3d_lib
        GTest::gtest
        GTest::gtest_main
    )

    target_compile_options(core3d_tests PRIVATE -O3 -Wall -Wextra)

    include(GoogleTest)
    gtest_discover_tests(core3d_tests)
endif()
