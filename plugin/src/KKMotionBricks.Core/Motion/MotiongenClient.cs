using System;
using System.IO;
using System.Net;
using System.Text;
using Newtonsoft.Json.Linq;

namespace KKMotionBricks.Motion
{
    // Client for the local motion server (server/server.py): GET /status and
    // POST /generate with a text/plain JSON body. Blocking, so call it from a worker thread, never
    // from the main thread.
    // The address comes from this plugin's config, and a running generation can be aborted.
    internal static class MotiongenClient
    {
        public const string DefaultUrl = "http://127.0.0.1:8768";
        public const string GeneratePath = "/generate";
        public const string KimodoPath = "/kimodo";
        private const int StatusTimeoutMs = 3000;
        // covers the worker's first start on cpu / directml; a cuda engine build takes longer
        private const int GenerateTimeoutMs = 120000;
        // Kimodo reading a prompt for the first time starts Llama 3: 8 GB from disk, minutes on a 16 GB machine
        // (the bridge itself waits up to 600 s for it)
        private const int KimodoTimeoutMs = 900000;

        private static readonly object _lock = new object();
        private static HttpWebRequest _generating;
        private static bool _aborted;
        private const int GenerateAttempts = 3;

        /// <summary>The configured server address; only this machine is ever contacted.</summary>
        public static string BaseUrl
        {
            get
            {
                string url = (KKMotionBricksPlugin.ServerUrl.Value ?? "").Trim().TrimEnd('/');
                if (url.Length == 0) url = DefaultUrl;
                Uri uri;
                if (!Uri.TryCreate(url, UriKind.Absolute, out uri) || uri.Scheme != "http" || !uri.IsLoopback)
                    throw new MotionException("設定 Server/Url は、このパソコン自身の http アドレスにしてください(既定は " + DefaultUrl + ")");
                return url;
            }
        }

        public static JObject Status()
        {
            return Send("GET", "/status", null, StatusTimeoutMs, false);
        }

        /// <summary>The sample prompts Kimodo can use without its text encoder.</summary>
        public static JObject Samples()
        {
            return Send("GET", "/samples", null, StatusTimeoutMs, false);
        }

        public static JObject Generate(JObject request, string path)
        {
            string body = request.ToString(Newtonsoft.Json.Formatting.None);
            lock (_lock) _aborted = false;
            for (int attempt = 1; ; attempt++)
            {
                try
                {
                    return Send("POST", path, body, path == KimodoPath ? KimodoTimeoutMs : GenerateTimeoutMs, true);
                }
                catch (DroppedException ex)
                {
                    // On the development machine large answers arrive cut off now and then: the socket is reset,
                    // the body ends early without an error, or KK's Mono disposes the connection while reading.
                    // The server had answered 200 each time. A generation changes nothing on the server, so
                    // asking again is safe.
                    bool aborted;
                    lock (_lock) aborted = _aborted;
                    if (aborted) throw new MotionCanceledException();
                    if (attempt >= GenerateAttempts) throw;
                    KKMotionBricksPlugin.Log.LogWarning("The motion server's answer was cut off (" + ex.Detail + "); asking again");
                }
            }
        }

        /// <summary>
        /// Tell the server to stop the generation it is running. Dropping the connection alone
        /// leaves the model computing to the end, and the next request waiting behind it.
        /// </summary>
        public static void CancelOnServer()
        {
            Send("POST", "/cancel", "{}", StatusTimeoutMs, false);
        }

        /// <summary>Tell the server to stop itself and its model workers.</summary>
        public static void ShutdownServer()
        {
            Send("POST", "/shutdown", "{}", StatusTimeoutMs, false);
        }

        /// <summary>The connection broke while the answer was being received.</summary>
        private class DroppedException : MotionException
        {
            public readonly string Detail;
            public DroppedException(string detail) : base("中割りサーバーからの応答が途中で切れました(" + detail + ")。もう一度試してください") { Detail = detail; }
        }

        /// <summary>Drop the generation that is waiting for the server, if any. Any thread.</summary>
        public static void AbortGenerate()
        {
            HttpWebRequest req;
            lock (_lock)
            {
                req = _generating;
                _aborted = true;
            }
            if (req != null)
            {
                try { req.Abort(); }
                catch { }
            }
        }

        private static JObject Send(string method, string path, string body, int timeoutMs, bool abortable)
        {
            string url = BaseUrl;
            var req = (HttpWebRequest)WebRequest.Create(url + path);
            req.Method = method;
            req.Proxy = null;
            req.Timeout = timeoutMs;
            req.ReadWriteTimeout = timeoutMs;
            req.KeepAlive = false;
            if (abortable) lock (_lock) _generating = req;
            try
            {
                if (body != null)
                {
                    var bytes = Encoding.UTF8.GetBytes(body);
                    req.ContentType = "text/plain; charset=utf-8";
                    req.ContentLength = bytes.Length;
                    using (var s = req.GetRequestStream()) s.Write(bytes, 0, bytes.Length);
                }
                string text;
                using (var res = (HttpWebResponse)req.GetResponse()) text = Read(res);
                try
                {
                    return JObject.Parse(text);
                }
                catch (Newtonsoft.Json.JsonException) // a body that ended early without a declared length
                {
                    throw new DroppedException("JSON " + text.Length);
                }
            }
            catch (ObjectDisposedException) // KK's Mono, when the connection goes away under the read
            {
                throw new DroppedException("ObjectDisposed");
            }
            catch (WebException ex)
            {
                if (ex.Status == WebExceptionStatus.RequestCanceled) throw new MotionCanceledException();
                if (ex.Status == WebExceptionStatus.ReceiveFailure || ex.Status == WebExceptionStatus.ConnectionClosed || ex.Status == WebExceptionStatus.KeepAliveFailure)
                    throw new DroppedException(ex.Status.ToString());
                var res = ex.Response as HttpWebResponse;
                if (res == null)
                    throw new MotionServerDownException("中割りサーバーが起動していません(" + url + "、" + ex.Status + ")。パネルの「サーバーを起動する」を押すか、server\\start.cmdを実行して起動してください");
                string message = null, code = null;
                try
                {
                    using (res)
                    {
                        var answer = JObject.Parse(Read(res));
                        message = (string)answer["error"];
                        code = (string)answer["code"];
                    }
                }
                catch { }
                if (code == "prompt_not_cached")
                    throw new MotionException("この英文は使えません。英文を読み取るLlama3を入れていないので、「パターンから選ぶ」で選んでください");
                throw new MotionException("中割りサーバーのエラー: " + (message ?? "HTTP " + (int)res.StatusCode));
            }
            catch (IOException ex) // the body stopped halfway
            {
                throw new DroppedException(ex.Message);
            }
            finally
            {
                if (abortable) lock (_lock) _generating = null;
            }
        }

        private static string Read(HttpWebResponse res)
        {
            long declared = res.ContentLength;
            using (var stream = res.GetResponseStream())
            using (var buffer = new MemoryStream())
            {
                var chunk = new byte[16384];
                int n;
                while ((n = stream.Read(chunk, 0, chunk.Length)) > 0) buffer.Write(chunk, 0, n);
                // Mono ends a cut-off body like a complete one; the declared length tells them apart
                if (declared >= 0 && buffer.Length != declared) throw new DroppedException(buffer.Length + " / " + declared);
                return Encoding.UTF8.GetString(buffer.ToArray());
            }
        }
    }
}
