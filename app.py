"""Entry point for Hugging Face Spaces (sdk: gradio) serving React UI + FastAPI ONNX API."""

import os

os.environ["GRADIO_SSR_MODE"] = "false"

try:
    import spaces
except ImportError:  # Local runs without Hugging Face ZeroGPU runtime
    class _DummySpaces:
        @staticmethod
        def GPU(fn):
            return fn

    spaces = _DummySpaces()

try:
    import gradio as gr
except ImportError:
    gr = None

import uvicorn
from fastapi.staticfiles import StaticFiles

from api.app import FRONTEND_DIST, app


@spaces.GPU
def _zero_gpu_ready(note: str = "ok") -> str:
    return f"BabySense AI ZeroGPU ready ({note})"


if gr is not None:
    with gr.Blocks(title="BabySense AI") as _gradio_app:
        gr.Markdown("## BabySense AI")
        _status_in = gr.Textbox(value="ok", label="Status")
        _status_out = gr.Textbox(label="Result")
        _check_btn = gr.Button("Verify")
        _check_btn.click(fn=_zero_gpu_ready, inputs=_status_in, outputs=_status_out)

    # Ensure /gradio is mounted ahead of the catch-all "/" React StaticFiles mount
    app.router.routes[:] = [r for r in app.router.routes if getattr(r, "name", None) != "frontend"]
    app = gr.mount_gradio_app(app, _gradio_app, path="/gradio", ssr_mode=False)
    if FRONTEND_DIST.is_dir():
        app.mount("/", StaticFiles(directory=str(FRONTEND_DIST), html=True), name="frontend")


if __name__ == "__main__":
    port = int(os.environ.get("GRADIO_SERVER_PORT") or os.environ.get("PORT") or "7860")
    uvicorn.run(app, host="0.0.0.0", port=port, proxy_headers=True, forwarded_allow_ips="*")
