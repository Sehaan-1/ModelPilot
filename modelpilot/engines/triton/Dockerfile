FROM nvcr.io/nvidia/tritonserver:22.08-py3


ENV LC_ALL=C.UTF-8

# Install the checked-out ModelPilot package and its dependencies
COPY . /root/modelpilot
RUN python3 -m pip install --no-cache-dir /root/modelpilot

RUN python3 -m pip install --no-cache-dir -r /root/modelpilot/modelpilot/engines/triton/requirements.txt

# default serving port
EXPOSE 8001

# environment variable to load Task from MODELPILOT_TASK_ID, MODELPILOT_PORT

WORKDIR /root/modelpilot/
RUN sed -i 's/\r$//' modelpilot/engines/triton/entrypoint.sh && chmod +x modelpilot/engines/triton/entrypoint.sh
ENTRYPOINT ["modelpilot/engines/triton/entrypoint.sh"]
