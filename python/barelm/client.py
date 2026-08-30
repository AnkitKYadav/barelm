import ctypes
import os
from typing import Generator, Optional

CALLBACK_FUNC = ctypes.CFUNCTYPE(None, ctypes.c_char_p, ctypes.c_void_p)

class BareLM:
    def __init__(self, model_path: str, lib_path: Optional[str] = None):
        if lib_path is None:
            lib_name = "libbarelm.so" if os.name != "nt" else "barelm.dll"
            lib_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "build", lib_name))

        if not os.path.exists(lib_path):
            raise FileNotFoundError(f"Shared library not found at: {lib_path}")

        self.lib = ctypes.CDLL(lib_path)
        self._bind_symbols()

        self.ctx = self.lib.barelm_init(model_path.encode("utf-8"))
        if not self.ctx:
            raise RuntimeError(f"Failed to load model from path: {model_path}")

    def _bind_symbols(self):
        self.lib.barelm_init.argtypes = [ctypes.c_char_p]
        self.lib.barelm_init.restype = ctypes.c_void_p

        self.lib.barelm_free.argtypes = [ctypes.c_void_p]
        self.lib.barelm_free.restype = None

        self.lib.barelm_generate.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_int,
            CALLBACK_FUNC,
            ctypes.c_void_p
        ]
        self.lib.barelm_generate.restype = ctypes.c_int

    def generate_stream(self, prompt: str, temperature: float = 0.7, top_p: float = 0.9, 
                        repetition_penalty: float = 1.2, max_tokens: int = 256) -> Generator[str, None, None]:
        buffer = []

        def _callback(token_ptr, _):
            if token_ptr:
                buffer.append(token_ptr.decode("utf-8", errors="replace"))

        c_cb = CALLBACK_FUNC(_callback)
        self.lib.barelm_generate(
            self.ctx,
            prompt.encode("utf-8"),
            ctypes.c_float(temperature),
            ctypes.c_float(top_p),
            ctypes.c_float(repetition_penalty),
            ctypes.c_int(max_tokens),
            c_cb,
            None
        )

        for token in buffer:
            yield token

    def __del__(self):
        if hasattr(self, "ctx") and self.ctx:
            self.lib.barelm_free(self.ctx)