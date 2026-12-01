FROM python:3.11-slim

ENV LC_ALL=C.UTF-8

COPY . /root/modelpilot
RUN python3 -m pip install --no-cache-dir /root/modelpilot
RUN pip3 install --no-cache-dir -r /root/modelpilot/modelpilot/backend/requirements.txt

EXPOSE 8008

WORKDIR /root/modelpilot/
RUN sed -i 's/\r$//' modelpilot/backend/entrypoint.sh && chmod +x modelpilot/backend/entrypoint.sh
ENTRYPOINT ["modelpilot/backend/entrypoint.sh"]
