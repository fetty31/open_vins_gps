cmake_minimum_required(VERSION 3.3)

# Enable C++17 standard (Required for GTSAM 4.x+)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Find GTSAM
find_package(GTSAM REQUIRED)

# Find ROS 2 build system
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(tf2_geometry_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(cv_bridge REQUIRED)
find_package(image_transport REQUIRED)
find_package(ov_core REQUIRED)
find_package(ov_init REQUIRED)

# Describe ROS project
option(ENABLE_ROS "Enable or disable building with ROS (if it is found)" ON)
if (NOT ENABLE_ROS)
    message(FATAL_ERROR "Build with ROS1.cmake if you don't have ROS.")
endif ()
add_definitions(-DROS_AVAILABLE=2)

# cv_bridge compatibility check
include(CheckIncludeFileCXX)

set(CMAKE_REQUIRED_INCLUDES ${cv_bridge_INCLUDE_DIRS})

check_include_file_cxx(
    "cv_bridge/cv_bridge.hpp"
    CV_BRIDGE_HPP_AVAILABLE
)

if(CV_BRIDGE_HPP_AVAILABLE)
    add_definitions(-DUSE_CV_BRIDGE_HPP)
endif()

# Include header files
include_directories(
        src
        ${EIGEN3_INCLUDE_DIR}
        ${Boost_INCLUDE_DIRS}
        ${CERES_INCLUDE_DIRS}
        ${GTSAM_INCLUDE_DIR}
)

# Set link libraries used by all binaries
list(APPEND thirdparty_libraries
        ${Boost_LIBRARIES}
        ${CERES_LIBRARIES}
        ${OpenCV_LIBRARIES}
        gtsam
)
list(APPEND ament_libraries
        rclcpp
        tf2_ros
        tf2_geometry_msgs
        std_msgs
        geometry_msgs
        sensor_msgs
        nav_msgs
        cv_bridge
        image_transport
        ov_core
        ov_init
)

##################################################
# Make the shared library
##################################################

list(APPEND LIBRARY_SOURCES
        src/state/State.cpp
        src/state/StateHelper.cpp
        src/state/Propagator.cpp
        src/sim/Simulator.cpp
        src/backend/GTSAMBackendFixedLag.cpp
        src/core/VioManager.cpp
        src/core/VioManagerHelper.cpp
)
list(APPEND LIBRARY_SOURCES src/ros/ROS2Visualizer.cpp src/ros/ROSVisualizerHelper.cpp)
file(GLOB_RECURSE LIBRARY_HEADERS "src/*.h" "src/*.hpp")
add_library(ov_gtsam_backend_lib SHARED ${LIBRARY_SOURCES} ${LIBRARY_HEADERS})
ament_target_dependencies(ov_gtsam_backend_lib ${ament_libraries})
target_link_libraries(ov_gtsam_backend_lib ${thirdparty_libraries})
target_include_directories(ov_gtsam_backend_lib PUBLIC src/)
install(TARGETS ov_gtsam_backend_lib
        LIBRARY DESTINATION lib
        RUNTIME DESTINATION bin
        PUBLIC_HEADER DESTINATION include
)
install(DIRECTORY src/
        DESTINATION include
        FILES_MATCHING PATTERN "*.h" PATTERN "*.hpp"
)
ament_export_include_directories(include)
ament_export_libraries(ov_gtsam_backend_lib)

##################################################
# Make binary files
##################################################

add_executable(run_subscribe src/run_subscribe.cpp)
ament_target_dependencies(run_subscribe ${ament_libraries})
target_link_libraries(run_subscribe ov_gtsam_backend_lib ${thirdparty_libraries})
install(TARGETS run_subscribe DESTINATION lib/${PROJECT_NAME})

# Install launch and config directories
install(DIRECTORY launch/ DESTINATION share/${PROJECT_NAME}/launch/)
install(DIRECTORY ../config/ DESTINATION share/${PROJECT_NAME}/config/)

# Define package
ament_package()