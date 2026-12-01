import argparse
import os
import uvicorn


def run_server(
    host: str = "0.0.0.0",
    port: int = 8008,
    data_dir: str = None,
    log_level: str = "info",
) -> None:
    if data_dir:
        os.environ["MODELPILOT_DATA_DIR"] = str(data_dir)
    from modelpilot.backend.app import create_app

    app = create_app(data_dir=data_dir)
    uvicorn.run(app, host=host, port=int(port), log_level=log_level)


def main() -> None:
    parser = argparse.ArgumentParser(description="ModelPilot Control Plane & Model Registry Server")
    parser.add_argument("--host", type=str, default=os.environ.get("MODELPILOT_SERVER_HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("MODELPILOT_SERVER_PORT", "8008")))
    parser.add_argument("--data-dir", type=str, default=os.environ.get("MODELPILOT_DATA_DIR"))
    parser.add_argument("--log-level", type=str, default=os.environ.get("MODELPILOT_SERVER_LOG_LEVEL", "info"))
    args = parser.parse_args()
    run_server(host=args.host, port=args.port, data_dir=args.data_dir, log_level=args.log_level)


if __name__ == "__main__":
    main()
