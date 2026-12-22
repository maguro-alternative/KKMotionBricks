using System;
using System.Collections.Generic;
using System.Threading;
using Newtonsoft.Json.Linq;
using Studio;
using UnityEngine;
using KKMotionBricks.Motion;

namespace KKMotionBricks
{
    // The in-Studio window (IMGUI): shows what would be generated for the selected character and
    // runs it. Everything here is on the main thread except the two calls to the server, which run
    // on pool threads and come back through MainThread.Enqueue.
    internal class Panel
    {
        private const int WindowId = 0x4B4D4272; // "KMBr"
        private const float StateInterval = 0.25f;
        private const float ServerInterval = 3f;

        public bool Visible;

        private Rect _rect = new Rect(120f, 120f, 380f, 0f); // right of Studio's left button column
        private MotionState _state = new MotionState();
        private string _stateError;
        private float _nextState, _nextServer;

        // server status, refreshed from a pool thread
        private bool _serverChecked, _serverOk, _serverBusy;
        // nothing answered at the address (as opposed to a server that answered with a problem)
        private bool _serverDown;
        private float _startAllowedAt;
        // the message line holds the note written when the server was started from the panel
        private bool _startNoteShown;
        private string _serverText = "確認中…";

        // options
        private bool _passThrough = true;
        private bool _wristLerp = true;

        // Kimodo (motion from an English prompt): what the server says about it, and its sample prompts
        private static readonly string[] ModeNames = { "キーの間を埋める", "パターンから作る(Kimodo)" };
        private static readonly string[] KimodoNames = { "キーの間を作る", "続きを足す" };
        private bool _kimodoInstalled, _kimodoFreeText;
        // With both ways installed, the panel asks which one to use before it shows that way's controls.
        // Asked once per Studio session; the choice itself is the saved Mode setting.
        private bool _modeChosen;
        // add motion after the playback cursor instead of filling a range, and for how long
        private bool _extend;
        private float _extendSeconds = 3f;
        private bool _weightsOpen;
        private List<SampleGroup> _samples;
        private bool _samplesOpen;
        private Vector2 _samplesScroll;

        private class SampleGroup
        {
            public string Name;
            public List<string[]> Items = new List<string[]>(); // { label, prompt }
        }

        // the running generation; null when idle
        private Run _run;
        private string _message = "";
        private bool _messageIsError;

        private class Run
        {
            public MotionJob Job;
            public bool Kimodo;
            public bool WristLerp;
            public int Thin;
            public volatile bool Canceled;
            public float StartedAt;   // Time.unscaledTime, for the seconds shown on the button
        }

        // ---------------------------------------------------------------- per frame

        public void Update()
        {
            if (!Visible) return;
            float now = Time.unscaledTime;
            if (now >= _nextState)
            {
                _nextState = now + StateInterval;
                RefreshState();
            }
            // no status request beside a generation: one answer at a time is all KK's old Mono is trusted with
            if (now >= _nextServer && !_serverBusy && _run == null)
            {
                _nextServer = now + ServerInterval;
                CheckServer();
            }
        }

        private void RefreshState()
        {
            try
            {
                _state = MotionService.State(StudioAccess.SelectedChar());
                _stateError = null;
            }
            catch (Exception ex)
            {
                _state = new MotionState();
                _stateError = ex.Message;
                if (!(ex is MotionException)) KKMotionBricksPlugin.Log.LogWarning("Panel state: " + ex);
            }
        }

        private void CheckServer()
        {
            _serverBusy = true;
            ThreadPool.QueueUserWorkItem(_ =>
            {
                bool ok = false, down = false, kimodo = false, freeText = false;
                List<SampleGroup> samples = null;
                string text;
                try
                {
                    var s = MotiongenClient.Status();
                    var k = s["kimodo"] as JObject;
                    if (k != null)
                    {
                        kimodo = k["installed"] != null && k["installed"].Type == JTokenType.Boolean && (bool)k["installed"];
                        freeText = k["freeText"] != null && k["freeText"].Type == JTokenType.Boolean && (bool)k["freeText"];
                    }
                    // once, on the same thread: one answer at a time is all KK's old Mono is trusted with
                    if (kimodo && _samples == null) samples = ReadSamples(MotiongenClient.Samples());
                    if (s["installed"] != null && s["installed"].Type == JTokenType.Boolean && !(bool)s["installed"])
                    {
                        text = "起動していますが、MotionBricks が入っていません";
                    }
                    else
                    {
                        ok = true;
                        text = "接続 OK";
                        if (s["backend"] != null) text += "(" + (string)s["backend"] + ")";
                    }
                }
                catch (MotionServerDownException)
                {
                    down = true;
                    text = "起動していません";
                }
                catch (Exception ex)
                {
                    text = ex is MotionException ? ex.Message : "確認できません: " + ex.Message;
                }
                MainThread.Enqueue(() =>
                {
                    _serverChecked = true;
                    _serverOk = ok;
                    _serverDown = down;
                    _serverText = text;
                    _serverBusy = false;
                    // The "started" note has done its job once the server answers, and would mislead if the
                    // server is found down again later (not while the one just started is still coming up).
                    if (_startNoteShown && (ok || Time.unscaledTime >= _startAllowedAt))
                    {
                        _startNoteShown = false;
                        _message = "";
                    }
                    _kimodoInstalled = kimodo;
                    _kimodoFreeText = freeText;
                    if (samples != null) _samples = samples;
                });
            });
        }

        private static List<SampleGroup> ReadSamples(JObject answer)
        {
            var groups = new List<SampleGroup>();
            var list = answer["groups"] as JArray;
            if (list == null) return groups;
            foreach (var g in list)
            {
                var group = new SampleGroup { Name = (string)g["group"] ?? "" };
                var items = g["items"] as JArray;
                if (items != null)
                    foreach (var i in items) group.Items.Add(new[] { (string)i["label"] ?? "", (string)i["prompt"] ?? "" });
                if (group.Items.Count > 0) groups.Add(group);
            }
            return groups;
        }

        private bool KimodoMode { get { return _kimodoInstalled && KKMotionBricksPlugin.Mode.Value == 1; } }

        // ---------------------------------------------------------------- actions

        [System.Runtime.InteropServices.DllImport("shell32.dll", CharSet = System.Runtime.InteropServices.CharSet.Unicode)]
        private static extern IntPtr ShellExecuteW(IntPtr hwnd, string verb, string file, string args, string dir, int show);

        private string _bundledStart;

        /// <summary>
        /// The start.cmd the panel runs: the configured one, else the one of a server folder beside the plugin's DLL
        /// (how a release is laid out). Empty when there is neither.
        /// </summary>
        private string StartCommand()
        {
            string set = (KKMotionBricksPlugin.ServerStartCommand.Value ?? "").Trim().Trim('"');
            if (set.Length > 0) return set;
            if (_bundledStart == null)
            {
                _bundledStart = "";
                try
                {
                    string dll = System.Reflection.Assembly.GetExecutingAssembly().Location;
                    if (!string.IsNullOrEmpty(dll))
                    {
                        string beside = System.IO.Path.Combine(System.IO.Path.Combine(System.IO.Path.GetDirectoryName(dll), "server"), "start.cmd");
                        if (System.IO.File.Exists(beside)) _bundledStart = beside;
                    }
                }
                catch (Exception ex) { KKMotionBricksPlugin.Log.LogWarning("looking for the bundled server: " + ex.Message); }
            }
            return _bundledStart;
        }

        /// <summary>Run start.cmd in its own (minimised) console window; the server outlives Studio.</summary>
        private void StartServer()
        {
            try
            {
                string path = StartCommand();
                if (!System.IO.Path.IsPathRooted(path) || !System.IO.File.Exists(path))
                    throw new MotionException("設定 Server/StartCommand のファイルが見つかりません: " + path);
                string ext = System.IO.Path.GetExtension(path).ToLowerInvariant();
                if (ext != ".cmd" && ext != ".bat")
                    throw new MotionException("設定 Server/StartCommand には server\\start.cmd の場所を書いてください");
                // Shown minimised and not activated (SW_SHOWMINNOACTIVE), so Studio keeps the foreground. Through
                // the shell, not "cmd /c start": that one fails for a folder with & or ^ in its name.
                int code = ShellExecuteW(IntPtr.Zero, "open", path, null, System.IO.Path.GetDirectoryName(path), 7).ToInt32();
                if (code <= 32) throw new MotionException("サーバーを起動できませんでした(ShellExecute " + code + "): " + path);
                _startAllowedAt = Time.unscaledTime + 15f;   // not twice while the first one is coming up
                _nextServer = Time.unscaledTime + 2f;
                Say("サーバーを起動しました(別のウィンドウで動きます)\n接続できないままのときは、start.cmdを自分で実行して表示を確かめてください", false);
                _startNoteShown = true;   // after Say, which clears it
            }
            catch (Exception ex) { Fail(ex); }
        }

        private bool _stopping;

        /// <summary>Ask the server to stop itself (and its model workers); its console window closes with it.</summary>
        private void StopServer()
        {
            _stopping = true;
            ThreadPool.QueueUserWorkItem(_ =>
            {
                Exception error = null;
                try { MotiongenClient.ShutdownServer(); }
                catch (MotionServerDownException) { }   // already gone
                catch (Exception ex) { error = ex; }
                MainThread.Enqueue(() =>
                {
                    _stopping = false;
                    _startAllowedAt = Time.unscaledTime + 3f;   // the port is still closing
                    _nextServer = Time.unscaledTime + 1f;
                    if (error != null) Fail(error);
                    else Say("サーバーを止めました", false);
                });
            });
        }

        private void Say(string message, bool error)
        {
            _startNoteShown = false;
            _message = message;
            _messageIsError = error;
        }

        private void Fail(Exception ex)
        {
            Say(ex.Message, !(ex is MotionCanceledException));
            if (!(ex is MotionException)) KKMotionBricksPlugin.Log.LogError(ex);
        }

        private void KeyNow()
        {
            try
            {
                float t = MotionService.Key(_state.Char);
                Say(t.ToString("0.###") + " 秒に今のポーズをTimelineに登録しました", false);
            }
            catch (Exception ex) { Fail(ex); }
            RefreshState();
        }

        private void Generate()
        {
            if (_run != null) return;
            Run run;
            try
            {
                bool kimodo = KimodoMode;
                var prepared = !kimodo ? MotionService.Prepare(_state.Char, _passThrough)
                    : _extend ? MotionService.PrepareKimodoExtend(_state.Char, KKMotionBricksPlugin.Prompt.Value, _extendSeconds)
                    : MotionService.PrepareKimodo(_state.Char, KKMotionBricksPlugin.Prompt.Value);
                run = new Run { Job = prepared, Kimodo = kimodo, WristLerp = _wristLerp, Thin = KKMotionBricksPlugin.ThinLevel.Value };
            }
            catch (Exception ex)
            {
                Fail(ex);
                return;
            }
            run.StartedAt = Time.unscaledTime;
            _run = run;
            Say("生成中…(サーバーの初回はモデルの読み込みで時間がかかります)", false);
            var job = run.Job;
            ThreadPool.QueueUserWorkItem(_ =>
            {
                var results = new List<JObject>();
                Exception error = null;
                try
                {
                    for (int i = 0; i < job.Requests && !run.Canceled; i++) results.Add(MotiongenClient.Generate(job.Request(i), job.Path(i)));
                }
                catch (Exception ex) { error = ex; }
                MainThread.Enqueue(() => Finish(run, results, error));
            });
        }

        private void Finish(Run run, List<JObject> results, Exception error)
        {
            if (_run == run) _run = null;
            try
            {
                if (run.Canceled) throw new MotionCanceledException();
                if (error != null) throw error;
                var r = MotionService.Commit(run.Job, results, run.WristLerp, run.Thin);
                string text = r.From.ToString("0.###") + "〜" + r.To.ToString("0.###") + " 秒" + (r.Gaps > 1 ? "の " + r.Gaps + " 区間" : "") + "に " + r.GeneratedFrames + " フレーム生成しました";
                // How far the motion ends from the key it was to arrive at. Normally nothing, so it is only said
                // when there is something to say.
                if (!r.FreeEnd && (r.EndHips * 100f >= 0.5f || r.EndAngle >= 0.5f))
                    text += "\n注意: 最後のキーとずれがあります(腰" + (r.EndHips * 100f).ToString("0.#") + "cm、関節" + r.EndAngle.ToString("0.#") + "°)";
                if (r.Thin != null)
                    text += "\nキーを間引きました: " + r.Thin.Before + " 個 → " + r.Thin.After + " 個";
                if (r.SkippedGaps > 0) text += "\n長さが合わない " + r.SkippedGaps + " 区間は、そのままにしました";
                if (r.RemovedKeys > 0) text += "\n範囲の中にあった古いキー " + r.RemovedKeys + " 個を置き換えました";
                foreach (string w in r.Warnings) text += "\n注意: " + w;
                Say(text, false);
            }
            catch (Exception ex) { Fail(ex); }
            RefreshState();
        }

        private void Cancel()
        {
            if (_run == null) return;
            _run.Canceled = true;
            MotiongenClient.AbortGenerate();
            ThreadPool.QueueUserWorkItem(_ =>
            {
                try { MotiongenClient.CancelOnServer(); }
                catch (Exception ex) { KKMotionBricksPlugin.Log.LogWarning("Could not stop the generation on the server: " + ex.Message); }
            });
            Say("中断しています…", false);
        }

        private void UndoLast()
        {
            try
            {
                Say("取り消しました: " + MotionService.UndoLast(), false);
            }
            catch (Exception ex) { Fail(ex); }
            RefreshState();
        }

        // ---------------------------------------------------------------- drawing

        // XUnity.AutoTranslator, when it is set to translate IMGUI, sends this window's text to its
        // translator and draws what comes back: Japanese labels with a number or a Latin word in them
        // came back reworded, the English prompt came back in Japanese, and a label laid out for one
        // text was drawn with another and cut off. Its README gives plugins this way out: switch it
        // off around the GUI calls with these two messages.
        private GameObject _translator;
        private bool _translatorSought;

        private void Translator(bool on)
        {
            if (!_translatorSought)
            {
                // looked up once, and not before the first draw: the translator may load after this plugin
                _translatorSought = true;
                _translator = GameObject.Find("___XUnityAutoTranslator");
            }
            if (_translator != null) _translator.SendMessage(on ? "EnableAutoTranslator" : "DisableAutoTranslator", SendMessageOptions.DontRequireReceiver);
        }

        public void OnGUI()
        {
            if (!Visible) return;
            if (Event.current.type == EventType.Layout) _rect.height = 0f; // let GUILayout size it to the content
            Translator(false);   // the title; the content is drawn later, in Draw
            try { _rect = GUILayout.Window(WindowId, _rect, Draw, "KKMotionBricks  AI 中割り"); }
            finally { Translator(true); }
            // keep clicks and the wheel on the window from reaching Studio's camera
            var mouse = new Vector2(Input.mousePosition.x, Screen.height - Input.mousePosition.y);
            if (_rect.Contains(mouse)) Input.ResetInputAxes();
        }

        private static void Label(string text, Color color)
        {
            var old = GUI.contentColor;
            GUI.contentColor = color;
            GUILayout.Label(text);
            GUI.contentColor = old;
        }

        /// <summary>The prompt for Kimodo: picked from the samples, typed only when the server can read free text.</summary>
        private void DrawPrompt()
        {
            string prompt = KKMotionBricksPlugin.Prompt.Value ?? "";
            // The pattern in use, by the name it has in the list; a typed prompt has none.
            string chosen = null;
            if (_samples != null)
                foreach (var group in _samples)
                    foreach (var item in group.Items)
                        if (chosen == null && item[1] == prompt) chosen = item[0].Length > 0 ? item[0] : item[1];
            GUILayout.Label("動きのパターンを選んでください");
            Label("今のパターン:" + (chosen ?? (_kimodoFreeText ? "(下の英文)" : prompt)), new Color(0.7f, 0.9f, 1f));
            if (_samples != null && _samples.Count > 0)
            {
                if (GUILayout.Button(_samplesOpen ? "パターンを閉じる ▲" : "パターンから選ぶ ▼")) _samplesOpen = !_samplesOpen;
                if (_samplesOpen)
                {
                    _samplesScroll = GUILayout.BeginScrollView(_samplesScroll, GUILayout.Height(220f));
                    foreach (var group in _samples)
                    {
                        GUILayout.Label("[" + group.Name + "]");
                        foreach (var item in group.Items)
                        {
                            if (!GUILayout.Button(item[0].Length > 0 ? item[0] : item[1])) continue;
                            KKMotionBricksPlugin.Prompt.Value = item[1];
                            _samplesOpen = false;
                        }
                    }
                    GUILayout.EndScrollView();
                }
            }
            if (_kimodoFreeText)   // only with the Llama 3 text encoder: any English sentence works as a pattern
            {
                GUILayout.Label("英文で動きを書くこともできます");
                string typed = GUILayout.TextField(prompt, 300);
                if (typed != prompt) KKMotionBricksPlugin.Prompt.Value = typed;
                // no half-width space: IMGUI wraps there ("Llama" / "3)" ended up on two lines)
                GUILayout.Label("初めての英文は反映に時間がかかります。またメモリは8GBほど余裕を持たせておくことをお勧めします");
            }

            DrawSeed();
            float text = Inbetween.KimodoWeight(KKMotionBricksPlugin.PromptWeight.Value), keys = Inbetween.KimodoWeight(KKMotionBricksPlugin.KeyWeight.Value);
            string now = "パターンの効き " + text.ToString("0.0") + "、キーの効き " + keys.ToString("0.0");
            if (GUILayout.Button(now + (_weightsOpen ? " ▲" : " ▼"))) _weightsOpen = !_weightsOpen;
            if (!_weightsOpen) return;
            // what the two numbers do (Kimodo's two guidance weights), before the sliders that set them
            GUILayout.Label("パターンの効き:大きいほど、パターンの動きを強く出します");
            // two labels: as one, the line broke just before the full stop
            GUILayout.Label("キーの効き:大きいほど、キーの間もキーのポーズに近づけます");
            GUILayout.Label("小さいほど、キーの間の動きをパターンに任せます");
            GUILayout.Label("どちらも0.5～10で、2.0がモデルの標準です");
            float newText = WeightSlider("パターン", text), newKeys = WeightSlider("キー", keys);
            if (GUILayout.Button("推奨(2.0と2.0)に戻す")) newText = newKeys = Inbetween.KimodoWeightDefault;
            if (newText != text) KKMotionBricksPlugin.PromptWeight.Value = newText;
            if (newKeys != keys) KKMotionBricksPlugin.KeyWeight.Value = newKeys;
            GUILayout.Label("パターンの動きが弱いときは、キーの効きを下げてください(パターンの効きを上げるより確実です)。キーのポーズは、どの値でも通ります");
        }

        /// <summary>
        /// Kimodo makes a different motion on every run unless the seed is kept. Ticking the box keeps the seed of
        /// the motion written last, so the same keys, prompt and settings give that motion again.
        /// </summary>
        private void DrawSeed()
        {
            int seed = KKMotionBricksPlugin.Seed.Value;
            bool keep = seed >= 0;
            string label = keep ? "同じ動きを繰り返す(乱数" + seed + "で固定中)"
                : Inbetween.LastSeed >= 0 ? "直前の動きに固定する(乱数" + Inbetween.LastSeed + ")"
                : "同じ動きを繰り返す(今は毎回違う動き)";
            bool want = GUILayout.Toggle(keep, label);
            if (want == keep) return;
            KKMotionBricksPlugin.Seed.Value = want ? (Inbetween.LastSeed >= 0 ? Inbetween.LastSeed : Inbetween.NewSeed()) : -1;
        }

        private static float WeightSlider(string name, float value)
        {
            GUILayout.BeginHorizontal();
            GUILayout.Label(name + ": " + value.ToString("0.0"), GUILayout.Width(110f));
            value = Inbetween.KimodoWeight(GUILayout.HorizontalSlider(value, Inbetween.KimodoWeightMin, Inbetween.KimodoWeightMax));
            GUILayout.EndHorizontal();
            return value;
        }

        private void Draw(int id)
        {
            Translator(false);
            try { DrawContent(); }
            finally { Translator(true); }
        }

        private void DrawContent()
        {
            var good = new Color(0.6f, 1f, 0.6f);
            var bad = new Color(1f, 0.6f, 0.5f);
            var s = _state;
            bool busy = _run != null;

            // The panel opens up in steps: the server first, then which way to generate, then that way's controls.
            // Step 1: the server. Nothing else is offered until it answers (a running generation keeps its controls).
            if (_serverChecked && _serverDown)
            {
                Label("中割りサーバーが起動していません", bad);
                if (StartCommand().Length == 0)
                {
                    GUILayout.Label("server\\start.cmdを実行して起動してください(設定Server/StartCommandにその場所を書いておくと、ここから起動できます)");
                }
                else
                {
                    GUILayout.Label("下の「サーバーを起動する」を押すか、server\\start.cmdを実行して起動してください");
                    GUI.enabled = Time.unscaledTime >= _startAllowedAt;
                    if (GUILayout.Button("サーバーを起動する", GUILayout.Height(30f))) StartServer();
                    GUI.enabled = true;
                }
            }
            else
            {
                GUILayout.BeginHorizontal();
                Label("サーバー: " + _serverText, !_serverChecked ? Color.white : _serverOk ? good : bad);
                // offered whenever a server answers, also one that was started by hand; not during a generation
                if (_serverChecked && !_serverDown)
                {
                    GUI.enabled = !busy && !_stopping;
                    if (GUILayout.Button("サーバーを止める", GUILayout.ExpandWidth(false))) StopServer();
                    GUI.enabled = true;
                }
                GUILayout.EndHorizontal();
            }
            if (!(_serverChecked && _serverOk) && !busy)
            {
                DrawFooter(bad);
                return;
            }

            // Step 2: which way. Asked only when there is a choice; afterwards the same two stay on top as a switch.
            if (_kimodoInstalled && !_modeChosen && !busy)
            {
                GUILayout.Space(4f);
                GUILayout.Label("どちらで動きを作りますか?");
                if (GUILayout.Button(ModeNames[0], GUILayout.Height(30f))) ChooseMode(0);
                GUILayout.Label("ポーズのキーを2つ以上打って、その間の動きを作ります");
                if (GUILayout.Button(ModeNames[1], GUILayout.Height(30f))) ChooseMode(1);
                GUILayout.Label("動きのパターンを選んで作ります。キーの間を作るか、再生位置の続きを足します");
                DrawFooter(bad);
                return;
            }
            if (_kimodoInstalled)
            {
                int mode = KKMotionBricksPlugin.Mode.Value == 1 ? 1 : 0;
                int chosen = GUILayout.Toolbar(mode, ModeNames);
                if (chosen != mode) KKMotionBricksPlugin.Mode.Value = chosen;
            }

            // Step 3: the chosen way's controls.
            string blocker = null; // why "generate" is unavailable
            if (_stateError != null) Label(_stateError, bad);
            else if (s.TimelineProblem != null) Label("Timeline: " + s.TimelineProblem, bad);
            else
            {
                GUILayout.Label("Timeline: 再生位置 " + s.PlaybackTime.ToString("0.###") + " 秒 / 長さ " + s.Duration.ToString("0.###") + " 秒" + (s.IsPlaying ? "(再生中)" : ""));
                if (s.Char == null)
                {
                    Label("キャラクターを 1 人選んでください", bad);
                }
                else
                {
                    GUILayout.Label("キャラクター: " + s.CharName + "(動きのキー " + s.KeyCount + " か所)");
                    if (!s.BodyFk) Label(blocker = "体の FK が切れています。FK を入れて「体」にチェックを付けてください", bad);
                    if (KimodoMode && _extend)
                    {
                        Label("足す所: " + s.PlaybackTime.ToString("0.###") + " → " + (s.PlaybackTime + _extendSeconds).ToString("0.###") + " 秒(再生位置のポーズから)", s.BodyFk ? good : bad);
                    }
                    else if (s.HasRange && KimodoMode)
                    {
                        string range = "範囲: " + s.From.ToString("0.###") + " → " + s.To.ToString("0.###") + " 秒(" + s.KimodoFrames + " フレーム、"
                            + (s.RangeFromSelection ? "選択したキー " + (s.Gaps + 1) + " 個を通る" : "再生位置の前後のキー") + ")";
                        Label(range, s.CanKimodo ? good : bad);
                        if (!s.CanKimodo)
                            Label(blocker = "パターンから作れるのは1回に約" + (Inbetween.KimodoMaxFrames / Inbetween.Fps) + "秒、キー" + (Inbetween.KimodoMaxKeys - 2 * Inbetween.KimodoContext) + "個までです", bad);
                    }
                    else if (s.HasRange)
                    {
                        string size = s.Gaps == 1 ? s.Frames + " フレーム" : s.Gaps + " 区間のうち " + s.FillableGaps + " 区間、" + s.Frames + " フレーム";
                        string range = "範囲: " + s.From.ToString("0.###") + " → " + s.To.ToString("0.###") + " 秒(" + size + "、"
                            + (s.RangeFromSelection ? "選択したキー" : "再生位置の前後のキー") + ")";
                        Label(range, s.CanGenerate ? good : bad);
                        if (s.TooLong)
                            Label(blocker = "続けて生成できるのは " + Inbetween.MaxGaps + " 区間までです。選ぶキーを減らしてください", bad);
                        else if (!s.CanGenerate)
                            Label(blocker = "生成できる間隔は " + Inbetween.MinFrames + "〜" + Inbetween.MaxFrames + " フレーム(約 0.6〜1.9 秒)です", bad);
                        else if (s.FillableGaps < s.Gaps)
                            GUILayout.Label("長さが合わない " + (s.Gaps - s.FillableGaps) + " 区間は生成せず、そのままにします");
                    }
                    else
                    {
                        Label(blocker = "範囲がありません。Timeline でキーを 2 つ以上選ぶか、2 つのキーの間に再生位置を置いてください", bad);
                    }
                }
            }
            bool ready = _stateError == null && s.TimelineProblem == null && s.Char != null;

            GUILayout.Space(4f);
            if (KimodoMode)
            {
                _extend = GUILayout.Toolbar(_extend ? 1 : 0, KimodoNames) == 1;
                if (_extend)
                {
                    GUILayout.BeginHorizontal();
                    GUILayout.Label("長さ: " + _extendSeconds.ToString("0.0") + " 秒", GUILayout.Width(90f));
                    _extendSeconds = Mathf.Round(GUILayout.HorizontalSlider(_extendSeconds, 1f, 9f) * 2f) / 2f;
                    GUILayout.EndHorizontal();
                    GUILayout.Label("この間にあるキーは、作った動きで置き換えます");
                }
                DrawPrompt();
            }
            else
            {
                _passThrough = GUILayout.Toggle(_passThrough, " 後ろにキーがあれば、止まらずに動きをつなげる");
                _wristLerp = GUILayout.Toggle(_wristLerp, " 手首は 2 つのキーの間をなめらかに補間する");
            }
            GUILayout.Label("生成したキーの間引き:");
            int thin = Thinner.ClampLevel(KKMotionBricksPlugin.ThinLevel.Value);
            int picked = GUILayout.Toolbar(thin, Thinner.LevelNames);
            if (picked != thin) KKMotionBricksPlugin.ThinLevel.Value = picked;

            GUILayout.Space(4f);
            GUI.enabled = ready && !busy && s.BodyFk;
            if (GUILayout.Button("今のポーズをTimelineに登録する")) KeyNow();

            GUILayout.BeginHorizontal();
            bool extending = KimodoMode && _extend;
            GUI.enabled = ready && !busy && (extending ? s.BodyFk : blocker == null && s.HasRange && (KimodoMode ? s.CanKimodo : s.CanGenerate));
            if (!busy)
            {
                if (GUILayout.Button("生成", GUILayout.Height(30f))) Generate();
            }
            else
            {
                // While a generation runs, the button's place says so, with the seconds so far: the message line
                // further down is easy to miss. Drawn as a label in the button's style, not as a disabled button,
                // which would grey the text out. No half-width spaces, which IMGUI would wrap at.
                string running = _run.Canceled ? "中断しています…"
                    : "生成中…" + Mathf.FloorToInt(Time.unscaledTime - _run.StartedAt) + "秒";
                var content = GUI.contentColor;
                GUI.enabled = true;
                GUI.contentColor = new Color(1f, 0.9f, 0.4f);
                GUILayout.Label(running, GUI.skin.button, GUILayout.Height(30f));
                GUI.contentColor = content;
            }
            GUI.enabled = busy && !_run.Canceled;
            if (GUILayout.Button("中断", GUILayout.Height(30f), GUILayout.Width(80f))) Cancel();
            GUI.enabled = !busy && s.UndoWhat != null;
            if (GUILayout.Button("取り消し", GUILayout.Height(30f), GUILayout.Width(80f))) UndoLast();
            GUI.enabled = true;
            GUILayout.EndHorizontal();
            DrawFooter(bad);
        }

        private void ChooseMode(int mode)
        {
            KKMotionBricksPlugin.Mode.Value = mode;
            _modeChosen = true;
        }

        /// <summary>The last lines of every step: the latest message, the close button, and dragging by the window.</summary>
        private void DrawFooter(Color bad)
        {
            if (_message.Length > 0) Label(_message, _messageIsError ? bad : Color.white);
            GUILayout.Space(2f);
            if (GUILayout.Button("閉じる(" + KKMotionBricksPlugin.ToggleKey.Value + ")")) Visible = false;
            GUI.DragWindow();
        }
    }
}
