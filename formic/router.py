"""Dispatcher in front of several Formic servers (one per GPU), OpenAI-compatible: every request of a conversation goes to the
same server, so that the server keeps reusing the conversation's prefix (each server holds one conversation state).

  python -m formic.router --backends http://127.0.0.1:8001,http://127.0.0.1:8002 [--host 127.0.0.1] [--port 8000]
                          [--api-key KEY] [--session-header X-Session-Id] [--stats-file router.jsonl]

Conversation identity: the session header when the client sends one (Harbor's Terminus 2: agent option session_id_headers),
otherwise a hash of the first two messages (system prompt + task). A new conversation goes to a server that is not busy,
preferring the one whose last conversation is the oldest; a server never serves two conversations at once (a request waits
for its server). The API key, when given, is checked here and passed on; responses (streams included) are relayed as they
come. GET /health: the state of every server and of the assignments.
"""
import argparse, hashlib, hmac, http.client, itertools, json, os, socket, sys, threading, time, urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HOP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailers", "transfer-encoding", "upgrade", "content-length", "host"}
KA_EVERY = 10.0     # seconds between keepalives sent to a streaming client that has nothing else to receive


def ka_chunk(model):
    """keepalive as a real (empty) chunk: some clients ignore SSE comments and give up after 120 s without data"""
    o = {"id": "chatcmpl-keepalive", "object": "chat.completion.chunk", "created": int(time.time()), "model": model,
         "choices": [{"index": 0, "delta": {}, "finish_reason": None}]}
    return b"data: " + json.dumps(o).encode("utf-8") + b"\n\n"


class Backend:
    def __init__(self, url):
        u = urllib.parse.urlparse(url); self.url = url; self.host = u.hostname; self.port = u.port or 80
        self.lock = threading.Lock()          # one request at a time on a server (its engine serves one generation at a time)
        self.owner = None; self.last = 0.0; self.busy = False; self.served = 0; self.errors = 0
        self.conn = None; self.conn_key = None     # the upstream connection of the running request, and its conversation


class Router:
    def __init__(self, urls):
        self.b = [Backend(u) for u in urls]; self.assign = {}; self.mu = threading.Lock()

    def pick(self, key):
        """the server of a conversation (sticky); a new one goes to an idle server whose last conversation is the oldest"""
        with self.mu:
            if key in self.assign:
                return self.assign[key]
            idle = [b for b in self.b if not b.busy] or self.b
            b = min(idle, key=lambda x: (x.owner is not None and x.last > time.time() - 5, x.last))
            if b.owner in self.assign and self.assign[b.owner] is b:
                del self.assign[b.owner]           # its previous conversation will be re-assigned if it comes back
            # last = now: a second new conversation arriving before this one has started (busy is set only once the
            # server is taken) goes to another idle server instead of queueing behind this one
            b.owner = key; b.last = time.time(); self.assign[key] = b
            return b


def conv_key(headers, body, session_header):
    s = headers.get(session_header) if session_header else None
    if s:
        return "s:" + s
    msgs = (body or {}).get("messages") or []
    head = json.dumps(msgs[:2], sort_keys=True, ensure_ascii=False, default=str)
    return "h:" + hashlib.sha256(head.encode("utf-8")).hexdigest()[:24]


def main(argv=None):
    ap = argparse.ArgumentParser(prog="formic.router", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backends", required=True, help="comma-separated base URLs of the Formic servers")
    ap.add_argument("--host", default="127.0.0.1"); ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--api-key", default=None, help="required key (default: FORMIC_API_KEY; none: no authentication)")
    ap.add_argument("--session-header", default="X-Session-Id"); ap.add_argument("--stats-file", default=None)
    ap.add_argument("--timeout", type=float, default=7200.0, help="seconds a server may take for one request")
    ap.add_argument("--log-requests", default=None, help="directory where every chat request body is saved (diagnosis)")
    a = ap.parse_args(argv)
    nreq = itertools.count(1)
    if a.log_requests:
        os.makedirs(a.log_requests, exist_ok=True)
    R = Router([u.strip().rstrip("/") for u in a.backends.split(",") if u.strip()])
    key = a.api_key or os.environ.get("FORMIC_API_KEY") or None; slock = threading.Lock()

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            sys.stderr.write("[router] " + fmt % args + "\n")

        def _json(self, code, obj):
            b = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code); self.send_header("Content-Type", "application/json; charset=utf-8"); self.send_header("Content-Length", str(len(b)))
            self.end_headers(); self.wfile.write(b)

        def _auth(self):
            if not key:
                return True
            h = self.headers.get("Authorization", "") or ""
            g = h[7:].strip() if h[:7].lower() == "bearer " else (self.headers.get("x-api-key") or "").strip()
            if g and hmac.compare_digest(g.encode(), key.encode()):
                return True
            self._json(401, dict(error=dict(message="invalid or missing API key", type="authentication_error", param=None, code="invalid_api_key")))
            return False

        def _relay(self, b, method, path, body):
            hdr = {k: v for k, v in self.headers.items() if k.lower() not in HOP}
            if body is not None:
                hdr["Content-Length"] = str(len(body))
            c = http.client.HTTPConnection(b.host, b.port, timeout=a.timeout)
            c.request(method, path, body=body, headers=hdr); r = c.getresponse()
            self.send_response(r.status)
            for k, v in r.getheaders():
                if k.lower() not in HOP:
                    self.send_header(k, v)
            n = r.getheader("Content-Length")
            if n is not None:
                self.send_header("Content-Length", n)
            else:
                self.send_header("Connection", "close"); self.close_connection = True
            self.end_headers()
            while True:
                chunk = r.read1(65536) if hasattr(r, "read1") else r.read(65536)
                if not chunk:
                    break
                self.wfile.write(chunk); self.wfile.flush()
            c.close()
            return r.status

        def _relay_stream(self, b, k, path, raw, model):
            """streaming request whose 200 + SSE headers are already sent: relay the events, SSE comments turned into
            keepalive chunks; an upstream error becomes an error event. The upstream connection is closed on any exit (a
            client that left cancels the generation at once)"""
            hdr = {kk: v for kk, v in self.headers.items() if kk.lower() not in HOP}
            hdr["Content-Length"] = str(len(raw))
            c = http.client.HTTPConnection(b.host, b.port, timeout=a.timeout)
            try:
                c.connect()
                with R.mu:
                    b.conn = c; b.conn_key = k
                c.request("POST", path, body=raw, headers=hdr); r = c.getresponse()
                if r.status != 200 or "event-stream" not in (r.getheader("Content-Type") or ""):
                    data = r.read()
                    try:
                        err = json.loads(data)
                    except ValueError:
                        err = dict(error=dict(message=data.decode("utf-8", "replace")[:2000], type="server_error", param=None, code=None))
                    self.wfile.write(b"data: " + json.dumps(err, ensure_ascii=False).encode("utf-8") + b"\n\ndata: [DONE]\n\n")
                    self.wfile.flush()
                    return r.status
                buf = b""
                while True:
                    chunk = r.read1(65536)
                    if not chunk:
                        break
                    buf += chunk; out = []
                    while b"\n\n" in buf:
                        ev, buf = buf.split(b"\n\n", 1)
                        out.append(ka_chunk(model) if ev.startswith(b":") else ev + b"\n\n")
                    if out:
                        self.wfile.write(b"".join(out)); self.wfile.flush()
                if buf:
                    self.wfile.write(buf); self.wfile.flush()
                return 200
            finally:
                with R.mu:
                    if b.conn is c:
                        b.conn = None; b.conn_key = None
                c.close()

        def do_GET(self):
            if not self._auth():
                return
            if self.path.rstrip("/") == "/health":
                st = []
                for b in R.b:
                    try:
                        c = http.client.HTTPConnection(b.host, b.port, timeout=10); c.request("GET", "/health", headers={"Authorization": self.headers.get("Authorization", "")})
                        h = json.loads(c.getresponse().read() or b"{}"); c.close()
                    except Exception as ex:
                        h = dict(error=str(ex))
                    st.append(dict(url=b.url, busy=b.busy, served=b.served, errors=b.errors, conversation=b.owner, health=h.get("status", h.get("error"))))
                return self._json(200, dict(status="ok", servers=st, conversations=len(R.assign)))
            try:
                self._relay(R.b[0], "GET", self.path, None)
            except Exception as ex:
                self._json(502, dict(error=dict(message=f"server unreachable: {ex}", type="server_error", param=None, code=None)))

        def do_POST(self):
            if not self._auth():
                return
            raw = self.rfile.read(int(self.headers.get("Content-Length", "0") or 0))
            try:
                body = json.loads(raw or b"{}")
            except ValueError:
                body = {}
            k = conv_key(self.headers, body, a.session_header); b = R.pick(k); t0 = time.time()
            n = next(nreq); stream = bool(body.get("stream")); model = str(body.get("model") or "formic-v2")
            if a.log_requests:
                try:
                    with open(os.path.join(a.log_requests, f"{time.strftime('%Y%m%d-%H%M%S')}_{n:04d}.json"), "wb") as f:
                        f.write(raw)
                except OSError as ex:
                    sys.stderr.write(f"[router] request not recorded: {ex}\n")
            # a new request of a conversation whose previous request is still running: its client gave up on it (one
            # conversation is one turn at a time), so it is cancelled now instead of holding the server
            with R.mu:
                old = b.conn if (b.busy and b.conn is not None and b.conn_key == k) else None
            if old is not None:
                sys.stderr.write(f"[router] previous request of {k} given up by the client: cancelled\n")
                try:
                    old.sock.shutdown(socket.SHUT_RDWR)
                except (OSError, AttributeError):
                    pass
            code = None
            if stream:
                # answer at once and keep the client fed while the request waits for its server
                self.send_response(200); self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache"); self.send_header("Connection", "close"); self.end_headers()
                self.close_connection = True
                try:
                    self.wfile.write(ka_chunk(model)); self.wfile.flush()
                    while not b.lock.acquire(timeout=KA_EVERY):
                        self.wfile.write(ka_chunk(model)); self.wfile.flush()
                except (OSError, ValueError):
                    code = 499                  # the client left while waiting
            else:
                b.lock.acquire()
            if code is None:
                try:
                    b.busy = True; b.last = time.time()
                    if stream:
                        code = self._relay_stream(b, k, self.path, raw, model)
                    else:
                        code = self._relay(b, "POST", self.path, raw)
                    b.served += 1
                except Exception as ex:
                    b.errors += 1; code = 502
                    try:
                        if stream:
                            e = dict(error=dict(message=f"server unreachable: {ex}", type="server_error", param=None, code=None))
                            self.wfile.write(b"data: " + json.dumps(e).encode("utf-8") + b"\n\ndata: [DONE]\n\n"); self.wfile.flush()
                        else:
                            self._json(502, dict(error=dict(message=f"server unreachable: {ex}", type="server_error", param=None, code=None)))
                    except Exception:
                        pass
                finally:
                    b.busy = False; b.last = time.time(); b.lock.release()
            if a.stats_file:
                with slock, open(a.stats_file, "a", encoding="utf-8") as f:
                    f.write(json.dumps(dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), server=b.url, conversation=k, status=code, seconds=round(time.time() - t0, 2))) + "\n")

    srv = ThreadingHTTPServer((a.host, a.port), H)
    print(f"formic router : http://{a.host}:{a.port}/v1 -> {', '.join(b.url for b in R.b)}", file=sys.stderr, flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
