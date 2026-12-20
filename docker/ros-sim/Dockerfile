# ROS 2 Jazzy + MuJoCo, Gymnasium i pytest do węzła z symulacją SO-101 (tydzień 12)
FROM ros:jazzy-ros-base-noble
RUN apt-get update && apt-get install -y --no-install-recommends python3-pip \
    && rm -rf /var/lib/apt/lists/*
# numpy < 2: paczki ROS 2 Jazzy są zbudowane pod numpy 1.x
RUN pip3 install --no-cache-dir --break-system-packages "numpy<2" mujoco gymnasium pytest
