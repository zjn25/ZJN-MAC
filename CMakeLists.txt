cmake_minimum_required(VERSION 3.0.2)
project(mac_registration)

if(POLICY CMP0057)
  cmake_policy(SET CMP0057 NEW)
endif()

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(catkin REQUIRED COMPONENTS
  roscpp
  sensor_msgs
  pcl_ros
  pcl_conversions
)
find_package(PCL REQUIRED)
find_package(igraph 0.10.6 EXACT)
if (NOT igraph_FOUND)
  message("igraph version is lower than 0.10.6, memory issues will happen!")
  find_package(igraph 0.9.9 EXACT)
endif()
find_package(OpenMP REQUIRED)
if(OPENMP_FOUND)
  message("OPENMP FOUND")
  set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} ${OpenMP_C_FLAGS}")
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${OpenMP_CXX_FLAGS}")
endif()

catkin_package(
  CATKIN_DEPENDS roscpp sensor_msgs pcl_ros pcl_conversions
)

include_directories(
  ${catkin_INCLUDE_DIRS}
  ${PCL_INCLUDE_DIRS}
)
link_directories(${PCL_LIBRARY_DIRS})
add_definitions(${PCL_DEFINITIONS})

set(MAC_CORE_SRCS
  desc_dec.cpp
  funcs.cpp
  PCR.cpp
  registration.cpp
  visualization.cpp
)

add_executable(MAC main.cpp ${MAC_CORE_SRCS} Eva.h)
add_executable(MAC_SLAM slam.cpp ${MAC_CORE_SRCS} Eva.h)

if (igraph_VERSION VERSION_LESS "0.10.6")
  target_compile_definitions(MAC PRIVATE IGRAPH_VERSION_OLD)
  target_compile_definitions(MAC_SLAM PRIVATE IGRAPH_VERSION_OLD)
  message("igraph version is lower than 0.10.6, memory issues will happen!")
endif()

target_link_libraries(MAC ${PCL_LIBRARIES} igraph::igraph ${catkin_LIBRARIES})
target_link_libraries(MAC_SLAM ${PCL_LIBRARIES} igraph::igraph ${catkin_LIBRARIES})
