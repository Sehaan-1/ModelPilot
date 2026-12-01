FROM python:3.11-bullseye


ENV LC_ALL=C.UTF-8

# Install the checked-out ModelPilot package and its dependencies
COPY . /root/modelpilot
RUN python3 -m pip install --no-cache-dir /root/modelpilot

RUN pip3 install --no-cache-dir -r /root/modelpilot/modelpilot/statistics/requirements.txt

# default serving port
EXPOSE 9999

# environment variable to load Task from MODELPILOT_TASK_ID, MODELPILOT_PORT

WORKDIR /root/modelpilot/
RUN sed -i 's/\r$//' modelpilot/statistics/entrypoint.sh && chmod +x modelpilot/statistics/entrypoint.sh
ENTRYPOINT ["modelpilot/statistics/entrypoint.sh"]
