"""Local HTTP front for AI motion generation (NVIDIA MotionBricks and Kimodo), used by the KKMotionBricks plugin.

It listens on 127.0.0.1:8768 (workers on 9562+ and 9572+), reads the skeleton from ../data, and sends no CORS
headers: only the plugin calls it, so web pages are not let in.

    <motionbricks>\\.venv\\Scripts\\python.exe server.py [--port 8768] [--motionbricks C:\\motiongen\\motionbricks]
                                                    [--backend cpu|directml|cuda]
                                                    [--kimodo C:\\motiongen\\kimodo] [--kimodo-backend cuda|directml|cpu]

Standard library only. The model runs in a separate worker process (bridge/mb_gen.py --serve) that is
started on the first request and exits by itself after 5 idle minutes, giving its VRAM and memory back;
this process stays small. Run it with the MotionBricks Python so both ends pickle the same way.

Backends (bridge/mb_gen.py reads AINAKAWARI_BACKEND): "cpu" (default) and "directml" run the model with
ONNX Runtime (bridge/mb_ort.py) and need the packages in bridge/ort-motionbricks.txt; "cuda" is MotionBricks'
own TensorRT engine (NVIDIA only, ~0.85 GB VRAM, minutes of engine building on first use). The model is small:
measured on a Ryzen 5 3600 / RTX 3060, a 30-frame gap takes 0.27 s on cpu and 0.22 s on cuda.

    GET  /status     what is installed, whether the workers are up, the frame limits
    POST /generate   {"context": [4 poses], "targets": [{"poses": [1-4 poses], "frames": 17-57, "num_poses_to_use": n}]}
                     pose = {"root": [x, y, z], "local_rot": [30 x 4]}  (SOMA space, see bridge/mb_gen.py)
    GET  /samples    the sample prompts Kimodo can use without the Llama 3 text encoder
    POST /kimodo     {"prompt": "A person ...", "num_frames": 2-300, "keys": [pose + {"frame": n}], "seed": -1,
                      "steps": 100, "cfg_weight": [2, 2], "post_processing": true}
    POST /cancel     stop the generation that is running, if any (its request then fails with "cancelled")
    POST /shutdown   stop this server and its model workers (the panel's "stop the server" button)

Kimodo (optional, server\\install.cmd -Kimodo) makes motion from an English prompt, through the keys given. It is
a second worker (bridge/kimodo/tools/kimodo_gen.py, started through bridge/kimodo_serve.py) with its own Python 3.10 and PyTorch; requests and
answers are plain lists and numbers, so they pickle the same on both Pythons. A prompt is turned into numbers by
Llama 3 (8 GB, server\\install.cmd -Llama); without it only prompts whose result is bundled or was saved
earlier work (bridge/kimodo/mmd_ainakawari/text_cache). With it, a prompt seen for the first time starts
llama-server (about 8 GB of memory, on the CPU) inside the worker; its result is saved, and the server has the
worker stop llama-server again right after that request, so the memory is held only while a new prompt is read.

Binds 127.0.0.1 only. The plugin posts the JSON as text/plain.
"""
import argparse
import json
import math
import os
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from multiprocessing.connection import Client

HERE = os.path.dirname(os.path.abspath(__file__))
BRIDGE = os.path.join(HERE, "bridge", "mb_gen.py")
KIMODO_HOME = os.path.join(HERE, "bridge", "kimodo")  # laid out as the bridge expects: tools/ and mmd_ainakawari/
KIMODO_BRIDGE = os.path.join(KIMODO_HOME, "tools", "kimodo_gen.py")
KIMODO_START = os.path.join(HERE, "bridge", "kimodo_serve.py")  # runs the bridge; see there for what it changes
KIMODO_BACKENDS = ("cuda", "directml", "cpu")
KIMODO_PORT = 9572  # + the backend's index (MMD-AINakawari itself uses 9553)
KIMODO_MAX_FRAMES = 300  # one prompt segment is 10 s at most (Kimodo's limitations.md)
KIMODO_MAX_KEYS = 64
TEXT_GGUF = "Llama-3-LLM2Vec-8B-Kimodo-TextEncoder-Q8_0.gguf"
SKELETON = os.path.join(os.path.dirname(HERE), "data", "somaskel30.json")  # the plugin embeds the same file
AUTHKEY = b"AINakawari.resident.v1"  # bridge/mb_gen.py
BACKENDS = ("cpu", "directml", "cuda")
WORKER_PORT = 9562  # + the backend's index, so a worker left over from another backend is never reused
MIN_FRAMES, MAX_FRAMES = 17, 57
JOINTS = 30
MAX_BODY = 4 * 1024 * 1024
SEND_CHUNK = 8192
CLOSE_WAIT = 5.0  # seconds to wait for the client to close after a large answer
START_TIMEOUT = 600  # cuda: the first start on a GPU builds the TensorRT engine (minutes)
TEXT_ATTEMPTS = 3  # a new prompt: how often to ask when llama-server's answer does not arrive whole
TEXT_DROPPED = ("ConnectionResetError", "ConnectionAbortedError", "IncompleteRead", "RemoteDisconnected")
VERSION = "0.6.0"


class Worker:
    """The MotionBricks process. One request at a time; (re)started when it is not answering."""

    name = "MotionBricks"
    script = BRIDGE

    def __init__(self, home, log_path, backend):
        self.home = home
        self.backend = backend
        self.port = self._port(backend)
        self.python = os.path.join(home, ".venv", "Scripts", "python.exe")
        self.log_path = log_path
        self.proc = None
        self.lock = threading.Lock()
        self.state = "stopped"  # stopped | starting | ready | busy
        self.active = None  # the connection a request is waiting on
        self.cancel_asked = False  # set by cancel(); the handler clears it before a request

    def _port(self, backend):
        return WORKER_PORT + BACKENDS.index(backend)

    def _env(self):
        return {}

    def missing(self):
        """What keeps this backend from running, as a message; None when everything is in place."""
        if not os.path.isfile(self.python):
            return f"MotionBricks is not installed at {self.home}"
        if not (os.path.isfile(BRIDGE) and os.path.isfile(SKELETON)):
            return "server/bridge/mb_gen.py or data/somaskel30.json is missing"
        site = os.path.join(self.home, ".venv", "Lib", "site-packages")
        if self.backend != "cuda" and not os.path.isdir(os.path.join(site, "onnxruntime")):
            return (f"ONNX Runtime is not installed in the MotionBricks environment (backend {self.backend}); "
                    "see server/README.md, or start the server with --backend cuda")
        if self.backend == "cuda" and not os.path.isdir(os.path.join(site, "tensorrt")):
            return ("TensorRT is not installed in the MotionBricks environment (backend cuda); "
                    "run server\\install.cmd -Cuda, or start the server without --backend cuda")
        return None

    def installed(self):
        return self.missing() is None

    def running(self):
        return self.proc is not None and self.proc.poll() is None

    def _connect(self):
        return Client(("127.0.0.1", self.port), authkey=AUTHKEY)

    def _start(self):
        log = open(self.log_path, "ab")
        env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8", CUDA_DEVICE_ORDER="PCI_BUS_ID",
                   AINAKAWARI_BACKEND=self.backend, **self._env())
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        self.proc = subprocess.Popen([self.python, self.script, "--serve", str(self.port)], cwd=self.home, env=env,
                                     stdout=log, stderr=subprocess.STDOUT, creationflags=flags)

    def _open(self):
        """A connection to the worker, starting it if needed."""
        try:
            return self._connect()
        except OSError:
            pass
        self.state = "starting"
        if not self.running():
            self._start()
        deadline = time.time() + START_TIMEOUT
        while time.time() < deadline:
            if not self.running():
                raise RuntimeError(f"{self.name} worker exited (code {self.proc.returncode}); see {self.log_path}")
            try:
                return self._connect()
            except OSError:
                time.sleep(0.5)
        raise RuntimeError(f"{self.name} worker did not become ready in time")

    def call(self, request):
        with self.lock:
            try:
                for _attempt in range(2):
                    conn = self._open()
                    self.state = "busy"
                    try:
                        conn.send(request)
                        self.active = conn
                        reply = conn.recv()
                    finally:
                        self.active = None
                        conn.close()
                    if reply.get("cancelled"):
                        raise RuntimeError("cancelled")
                    if reply.get("stale"):  # the bridge script changed on disk; the worker quit, start a fresh one
                        time.sleep(1.0)
                        continue
                    if not reply.get("ok"):
                        raise RuntimeError(reply.get("error", "generation failed"))
                    return reply["result"]
                raise RuntimeError(f"{self.name} worker keeps restarting")
            finally:
                self.state = "ready" if self.running() else "stopped"

    def cancel(self):
        """Ask the bridge to stop the generation it is working on (it looks between denoising steps). True if asked."""
        conn = self.active
        if conn is None:
            return False
        self.cancel_asked = True
        try:
            conn.send({"cancel": True})  # the other direction of the connection call() is reading from
            return True
        except (OSError, ValueError):  # the generation ended just now
            return False

    def status(self):
        if self.state in ("starting", "busy"):
            return self.state
        return "ready" if self.running() else "stopped"

    def shutdown(self):
        if not self.running():
            return
        try:
            conn = self._connect()
            conn.send({"shutdown": True})
            conn.close()
        except (OSError, EOFError):
            self.proc.terminate()


class KimodoWorker(Worker):
    """The Kimodo process (its own Python 3.10 with PyTorch). Same protocol as the MotionBricks one."""

    name = "Kimodo"
    script = KIMODO_START

    def _port(self, backend):
        return KIMODO_PORT + KIMODO_BACKENDS.index(backend)

    def _env(self):
        return {
            "HF_HUB_CACHE": os.path.join(self.home, "hf_cache"), "HF_HOME": os.path.join(self.home, "hf_home"),
            "HF_HUB_OFFLINE": "1", "LOCAL_CACHE": "true",
            "AINAKAWARI_LLAMA_SERVER": os.path.join(self.home, "llamacpp", "llama-server.exe"),
            "AINAKAWARI_TEXT_GGUF": os.path.join(self.home, "text_encoder", TEXT_GGUF),
            "AINAKAWARI_LOG_DIR": os.path.dirname(self.log_path),
            "AINAKAWARI_ORT_CACHE": os.path.join(self.home, "ort_cache"),
        }

    def has_llama(self):
        env = self._env()
        return os.path.isfile(env["AINAKAWARI_LLAMA_SERVER"]) and os.path.isfile(env["AINAKAWARI_TEXT_GGUF"])

    def release_text(self):
        """Have the worker stop llama-server (the text encoder), giving its memory back. Kimodo itself stays loaded."""
        with self.lock:
            try:
                conn = self._connect()
            except OSError:  # no worker, so no llama-server either (it is the worker's child)
                return
            try:
                conn.send({"release_text": True})
                conn.recv()
            except (OSError, EOFError):
                pass
            finally:
                conn.close()

    def missing(self):
        if not os.path.isfile(self.python):
            return f"Kimodo is not installed at {self.home}; run server\\install.cmd -Kimodo"
        if not os.path.isfile(KIMODO_BRIDGE):
            return "server/bridge/kimodo/tools/kimodo_gen.py is missing"
        if not os.path.isdir(os.path.join(self.home, "hf_cache")):
            return f"the Kimodo model is not in {self.home}\\hf_cache; run server\\install.cmd -Kimodo"
        site = os.path.join(self.home, ".venv", "Lib", "site-packages")
        if self.backend == "directml" and not os.path.isdir(os.path.join(site, "onnxruntime")):
            return "ONNX Runtime is not installed in the Kimodo environment (backend directml)"
        return None


def samples():
    """[{"group": name, "items": [{"label": ..., "prompt": ...}]}] from the bridge's prompt_samples.txt (Japanese names)."""
    if KIMODO_HOME not in sys.path:
        sys.path.insert(0, KIMODO_HOME)
    from mmd_ainakawari import samples as upstream  # standard library only
    return [{"group": upstream.group_name(name, "ja"),
             "items": [{"label": upstream.label_name(label, "ja"), "prompt": prompt} for label, prompt in items]}
            for name, items in upstream.load()]


def prompt_is_cached(prompt):
    """Whether Kimodo can use this prompt without Llama 3 (bundled with the bridge, or saved by an earlier run)."""
    if KIMODO_HOME not in sys.path:
        sys.path.insert(0, KIMODO_HOME)
    from mmd_ainakawari import text_keys  # standard library only
    return text_keys.find(prompt) is not None


def _number(v, lo, hi, what, integer=False):
    ok = isinstance(v, int) if integer else isinstance(v, (int, float))
    if not ok or isinstance(v, bool) or not math.isfinite(v) or not lo <= v <= hi:
        raise ValueError(f"{what} must be {'an integer' if integer else 'a number'} in {lo}..{hi}")
    return int(v) if integer else float(v)


def validate_kimodo(body):
    """Client JSON → the Kimodo bridge's request."""
    if not isinstance(body, dict):
        raise ValueError("body must be a JSON object")
    prompt = body.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 1000:
        raise ValueError("prompt must be 1-1000 characters")
    frames = _number(body.get("num_frames"), 2, KIMODO_MAX_FRAMES, "num_frames", integer=True)
    keys = body.get("keys", [])
    if not isinstance(keys, list) or len(keys) > KIMODO_MAX_KEYS:
        raise ValueError(f"keys must be at most {KIMODO_MAX_KEYS} poses")
    out, seen = [], set()
    for i, k in enumerate(keys):
        pose = _pose(k, f"keys[{i}]")
        frame = _number(k.get("frame"), 0, frames - 1, f"keys[{i}].frame", integer=True)
        if frame in seen:
            raise ValueError(f"keys[{i}].frame {frame} is given twice")
        seen.add(frame)
        out.append(dict(pose, frame=frame))
    cfg = body.get("cfg_weight", [2.0, 2.0])
    if not isinstance(cfg, list) or len(cfg) != 2:
        raise ValueError("cfg_weight must be [text, keys]")
    post = body.get("post_processing", True)
    if not isinstance(post, bool):
        raise ValueError("post_processing must be true or false")
    return {"prompt": prompt.strip(), "num_frames": frames, "keys": out,
            "seed": _number(body.get("seed", -1), -1, 2 ** 31 - 1, "seed", integer=True),
            "steps": _number(body.get("steps", 100), 10, 200, "steps", integer=True),
            "cfg_weight": [_number(cfg[0], 0.5, 10, "cfg_weight[0]"), _number(cfg[1], 0.5, 10, "cfg_weight[1]")],
            "post_processing": post}


def _pose(p, where):
    if not isinstance(p, dict):
        raise ValueError(f"{where}: pose must be an object")
    root, rot = p.get("root"), p.get("local_rot")
    if not isinstance(root, list) or len(root) != 3 or not isinstance(rot, list) or len(rot) != JOINTS * 4:
        raise ValueError(f"{where}: pose needs root [3] and local_rot [{JOINTS * 4}]")
    values = root + rot
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in values):
        raise ValueError(f"{where}: pose values must be finite numbers")
    return {"root": [float(v) for v in root], "local_rot": [float(v) for v in rot]}


def validate(body):
    """Client JSON → the bridge's request. Only numbers pass through; the skeleton path is ours."""
    if not isinstance(body, dict):
        raise ValueError("body must be a JSON object")
    context, targets = body.get("context"), body.get("targets")
    if not isinstance(context, list) or len(context) != 4:
        raise ValueError("context must be 4 poses")
    if not isinstance(targets, list) or not 1 <= len(targets) <= 16:
        raise ValueError("targets must be 1-16 entries")
    out = []
    for i, t in enumerate(targets):
        if not isinstance(t, dict):
            raise ValueError(f"targets[{i}] must be an object")
        poses, frames = t.get("poses"), t.get("frames")
        if not isinstance(poses, list) or not 1 <= len(poses) <= 4:
            raise ValueError(f"targets[{i}].poses must be 1-4 poses")
        if not isinstance(frames, int) or isinstance(frames, bool) or not MIN_FRAMES <= frames <= MAX_FRAMES:
            raise ValueError(f"targets[{i}].frames must be {MIN_FRAMES}-{MAX_FRAMES}")
        use = t.get("num_poses_to_use", len(poses))
        if not isinstance(use, int) or isinstance(use, bool) or not 1 <= use <= len(poses):
            raise ValueError(f"targets[{i}].num_poses_to_use must be 1-{len(poses)}")
        out.append({"poses": [_pose(p, f"targets[{i}]") for p in poses], "frames": frames, "num_poses_to_use": use})
    return {"skeleton": SKELETON, "context": [_pose(p, "context") for p in context], "targets": out}


def make_handler(worker, kimodo, dump=""):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def handle(self):
            try:
                super().handle()
            except ConnectionError:  # the client dropped the connection; nothing to report
                pass

        def log_message(self, fmt, *args):
            sys.stderr.write("%s %s\n" % (time.strftime("%H:%M:%S"), fmt % args))

        def _send(self, code, payload):
            data = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            # In pieces: on the development machine an answer over 64 KiB sent with one write reached the client
            # cut off in a few percent of the calls (a bare http.server does the same; 8 KiB pieces: 0 of 500).
            for i in range(0, len(data), SEND_CHUNK):
                self.wfile.write(data[i:i + SEND_CHUNK])
                self.wfile.flush()
            if len(data) > SEND_CHUNK:
                # ... and let the client close first: it knows the length, and our close right behind a large
                # answer is the other half of the same trouble.
                self.close_connection = True
                self.connection.settimeout(CLOSE_WAIT)
                try:
                    while self.connection.recv(4096):
                        pass
                except OSError:
                    pass

        def do_GET(self):
            path = self.path.split("?")[0]
            if path == "/samples":
                try:
                    return self._send(200, {"groups": samples()})
                except Exception as e:
                    return self._send(500, {"error": str(e)})
            if path != "/status":
                return self._send(404, {"error": "not found"})
            self._send(200, {"server": "kkmotionbricks", "version": VERSION, "installed": worker.installed(),
                             "backend": worker.backend, "worker": worker.status(), "fps": 30, "minFrames": MIN_FRAMES, "maxFrames": MAX_FRAMES,
                             "kimodo": {"installed": kimodo.installed(), "backend": kimodo.backend, "worker": kimodo.status(),
                                        "maxFrames": KIMODO_MAX_FRAMES, "freeText": kimodo.has_llama()}})

        def do_POST(self):
            path = self.path.split("?")[0]
            if path == "/cancel":
                try:
                    self.rfile.read(min(int(self.headers.get("Content-Length", "0")), 1024))
                except ValueError:
                    pass
                return self._send(200, {"cancelled": kimodo.cancel() or worker.cancel()})
            if path == "/shutdown":
                # Not for web pages: a browser sends Origin with a cross-site POST, the plugin never does.
                try:
                    self.rfile.read(min(int(self.headers.get("Content-Length", "0")), 1024))
                except ValueError:
                    pass
                if self.headers.get("Origin"):
                    return self._send(403, {"error": "not allowed from a web page"})
                kimodo.cancel() or worker.cancel()  # a running generation would hold main() in the workers' shutdown
                self._send(200, {"stopping": True})
                # serve_forever() returns, and main() then stops the workers; from another thread, as
                # shutdown() waits for the loop this handler's own request came through
                return threading.Thread(target=self.server.shutdown, daemon=True).start()
            if path not in ("/generate", "/kimodo"):
                return self._send(404, {"error": "not found"})
            target, check = (worker, validate) if path == "/generate" else (kimodo, validate_kimodo)
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                length = -1
            if not 0 < length <= MAX_BODY:
                self.close_connection = True
                return self._send(413 if length > MAX_BODY else 400, {"error": "bad Content-Length"})
            try:
                request = check(json.loads(self.rfile.read(length).decode("utf-8")))
            except (ValueError, UnicodeDecodeError) as e:
                return self._send(400, {"error": str(e)})
            missing = target.missing()
            if missing:
                return self._send(503, {"error": missing})
            new_prompt = target is kimodo and not prompt_is_cached(request["prompt"])
            if new_prompt and not kimodo.has_llama():
                # the bridge would fail after loading the model; say it before, in a form the plugin can show
                return self._send(400, {"error": "this prompt has no saved text encoding and the Llama 3 text encoder is not installed",
                                        "code": "prompt_not_cached"})
            target.cancel_asked = False
            try:
                for attempt in range(TEXT_ATTEMPTS if new_prompt else 1):
                    try:
                        result = target.call(request)
                        break
                    except RuntimeError as e:
                        # llama-server's answer (about 1 MB) reaches the bridge cut off now and then on the
                        # development machine, like this server's own large answers did. llama-server is still
                        # up, so asking again only costs the reading.
                        if attempt + 1 == TEXT_ATTEMPTS or not any(name in str(e) for name in TEXT_DROPPED):
                            raise
                        if target.cancel_asked:  # asked to stop while the bridge was waiting for that answer
                            raise RuntimeError("cancelled")
                        print(f"text encoder answer was cut off; asking again ({attempt + 2}/{TEXT_ATTEMPTS})", flush=True)
                if dump:  # for comparing what two clients sent and got
                    os.makedirs(dump, exist_ok=True)
                    with open(os.path.join(dump, time.strftime("%H%M%S") + path.replace("/", "-") + ".json"), "w", encoding="utf-8") as f:
                        json.dump({"request": request, "result": result}, f)
                self._send(200, result)
            except Exception as e:  # worker start-up or generation failure: report, keep serving
                self._send(500, {"error": str(e)})
            finally:
                if new_prompt:  # the bridge started llama-server for it; the result is saved now
                    kimodo.release_text()

    return Handler


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--port", type=int, default=8768)
    ap.add_argument("--motionbricks", default=os.environ.get("MOTIONGEN_MOTIONBRICKS", r"C:\motiongen\motionbricks"),
                    help="MotionBricks checkout with its .venv (default: %(default)s)")
    ap.add_argument("--backend", choices=BACKENDS, default=os.environ.get("MOTIONGEN_BACKEND", "cpu"),
                    help="cpu / directml: ONNX Runtime; cuda: TensorRT on an NVIDIA GPU (default: %(default)s)")
    ap.add_argument("--kimodo", default=os.environ.get("MOTIONGEN_KIMODO", ""),
                    help="Kimodo folder with its .venv (default: kimodo next to the MotionBricks folder)")
    ap.add_argument("--kimodo-backend", choices=KIMODO_BACKENDS, default=os.environ.get("MOTIONGEN_KIMODO_BACKEND", "cuda"),
                    help="cuda: PyTorch on an NVIDIA GPU; directml: ONNX Runtime; cpu: slow (default: %(default)s)")
    ap.add_argument("--dump", default="", help="folder to save every request and its result in, for debugging")
    args = ap.parse_args()
    home = os.path.abspath(args.motionbricks)
    worker = Worker(home, os.path.join(os.path.dirname(home), "kkmotionbricks-worker.log"), args.backend)
    kimodo_home = os.path.abspath(args.kimodo or os.path.join(os.path.dirname(home), "kimodo"))
    kimodo = KimodoWorker(kimodo_home, os.path.join(os.path.dirname(home), "kkmotionbricks-kimodo.log"), args.kimodo_backend)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(worker, kimodo, args.dump))
    print(f"KKMotionBricks server on http://127.0.0.1:{args.port}  (MotionBricks: {home}, backend: {args.backend})", flush=True)
    if worker.missing():
        print(f"warning: {worker.missing()}", flush=True)
    print(f"Kimodo: {kimodo.missing() or kimodo_home + ', backend: ' + args.kimodo_backend}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        worker.shutdown()
        kimodo.shutdown()


if __name__ == "__main__":
    main()
