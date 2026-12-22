"""Starts the Kimodo bridge (kimodo/tools/kimodo_gen.py, vendored and unmodified) with one change made from outside:
how it talks to llama-server, the Llama 3 text encoder.

    <kimodo>\\.venv\\Scripts\\python.exe kimodo_serve.py --serve <port>      (same arguments as kimodo_gen.py)

The bridge fetches llama-server's answer with urllib, which sends "Connection: close", so llama-server closes the
socket right behind an answer of about 1 MB. On the development machine that answer then arrives cut off (the read
hangs for 20 s and ends in ConnectionResetError): 3 of 3 calls, against 0 of 6 with a connection that the client
closes itself. The same trouble as server.py's own large answers (see _send there). So the call is replaced by one
over http.client without "Connection: close"; everything else is the bridge's.
"""
import http.client
import io
import json
import os
import sys
import urllib.error

TOOLS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kimodo", "tools")
sys.path.insert(0, TOOLS)  # where the bridge's own modules are found when it is run directly

import gguf_text  # noqa: E402
import kimodo_gen  # noqa: E402


def _call(self, path, body=None, timeout=120):
    """LlamaServerEncoder._call with the same contract: the parsed JSON, or urllib's HTTPError for an error status."""
    conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
    try:
        if body is None:
            conn.request("GET", path)
        else:
            conn.request("POST", path, json.dumps(body).encode("utf-8"), {"Content-Type": "application/json"})
        res = conn.getresponse()
        raw = res.read()
        if res.status >= 400:
            raise urllib.error.HTTPError(f"http://127.0.0.1:{self.port}{path}", res.status, res.reason, res.headers, io.BytesIO(raw))
        return json.loads(raw)
    except http.client.HTTPException as e:  # the bridge waits for the server to come up by catching OSError
        raise OSError(str(e))
    finally:
        conn.close()


gguf_text.LlamaServerEncoder._call = _call

if __name__ == "__main__":
    kimodo_gen.main()
