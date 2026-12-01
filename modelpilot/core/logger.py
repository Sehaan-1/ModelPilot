from typing import Any, Optional


class Logger:
    """Task logger that writes text logs, scalars, tables, and plotly figures to ModelPilot backend."""

    def __init__(self, task_id: str, client: Any):
        self._task_id = task_id
        self._client = client

    def report_text(self, msg: str, print_console: bool = True, **kwargs) -> Optional[str]:
        text = str(msg)
        if print_console:
            print(text)
        try:
            self._client.add_task_event(self._task_id, "log", {"text": text})
        except Exception:
            pass
        return text

    def report_scalar(self, title: str, series: str, value: float, iteration: int = 0) -> None:
        try:
            self._client.add_task_event(
                self._task_id,
                "scalar",
                {"title": title, "series": series, "value": float(value), "iteration": int(iteration)},
            )
        except Exception:
            pass

    def report_table(
        self,
        title: str,
        series: str,
        iteration: int = 0,
        table_plot: Any = None,
        extra_layout: Optional[dict] = None,
    ) -> None:
        try:
            self._client.add_task_event(
                self._task_id,
                "table",
                {
                    "title": title,
                    "series": series,
                    "iteration": int(iteration),
                    "table_plot": table_plot,
                    "extra_layout": extra_layout or {},
                },
            )
        except Exception:
            pass

    def report_plotly(
        self,
        title: str,
        series: str,
        iteration: int = 0,
        figure: Optional[dict] = None,
    ) -> None:
        try:
            self._client.add_task_event(
                self._task_id,
                "plotly",
                {
                    "title": title,
                    "series": series,
                    "iteration": int(iteration),
                    "figure": figure or {},
                },
            )
        except Exception:
            pass

    def get_default_upload_destination(self) -> str:
        return ""
