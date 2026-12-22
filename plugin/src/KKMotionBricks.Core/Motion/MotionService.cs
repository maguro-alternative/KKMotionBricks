using System;
using System.Collections;
using System.Collections.Generic;
using Newtonsoft.Json.Linq;
using Studio;
using UnityEngine;

namespace KKMotionBricks.Motion
{
    /// <summary>What the panel shows about the Timeline and the selected character.</summary>
    internal class MotionState
    {
        /// <summary>why Timeline cannot be used, or null</summary>
        public string TimelineProblem;
        public float Duration, PlaybackTime;
        public bool IsPlaying;
        /// <summary>what "undo" would take back, or null</summary>
        public string UndoWhat;

        public OCIChar Char;
        public string CharName;
        public bool BodyFk;
        public int KeyCount;

        /// <summary>what "generate" would fill: the gaps between the keys it goes through</summary>
        public bool HasRange;
        public bool RangeFromSelection;
        public float From, To;
        /// <summary>gaps in the range, and how many of them have a length the model can fill</summary>
        public int Gaps, FillableGaps;
        /// <summary>30 fps frames in the fillable gaps (in the only gap when there is just one)</summary>
        public int Frames;
        /// <summary>a run of fillable gaps longer than one request takes</summary>
        public bool TooLong;
        public bool CanGenerate;
        /// <summary>Kimodo: 30 fps frames from the first key of the range to the last, and whether one request holds them</summary>
        public int KimodoFrames;
        public bool CanKimodo;
    }

    /// <summary>One generation between Prepare (main thread) and Commit (main thread).</summary>
    internal class MotionJob
    {
        internal object Ch;
        internal Retargeter Rt;
        /// <summary>one per run of gaps that follow each other; each is one request to the server</summary>
        internal List<Plan> Plans = new List<Plan>();
        internal float From, To;
        internal int SkippedGaps;
        public int Requests { get { return Plans.Count; } }
        public JObject Request(int i) { return Plans[i].Request; }
        public string Path(int i) { return Plans[i].Path; }
        /// <summary>what undo calls it</summary>
        internal string What = "中割り";
    }

    internal class MotionResult
    {
        public float From, To;
        public int GeneratedFrames, Keys, RemovedKeys;
        /// <summary>gaps filled, and gaps left alone because their length is outside what the model fills</summary>
        public int Gaps, SkippedGaps;
        /// <summary>how far the model's frame at a key is from that key, at worst</summary>
        public float EndHips, EndAngle;
        public float Lifted;
        /// <summary>the motion was added after a pose, with nothing to arrive at</summary>
        public bool FreeEnd;
        /// <summary>Set when the generated keys were thinned.</summary>
        public ThinInfo Thin;
        public List<string> Warnings = new List<string>();
    }

    // Motion on the live Studio Timeline: key the current pose, fill the gap between two keys with
    // MotionBricks (the local motion server), undo. Keys go on Timeline's own tracks: one
    // guideObjectRot key per mapped FK bone and one guideObjectPos key on the character object per
    // 30 fps frame (Studio FK cannot move the hips). Main thread only; the call to the server
    // happens between Prepare and Commit, on a worker thread (see Panel).
    //
    // It serves the in-Studio panel, takes the keys to go through from Timeline's selection
    // (several gaps are generated as one chain), and clears old keys inside a gap before writing.
    internal static class MotionService
    {
        private const float Eps = 1e-4f;
        // activeFK indices whose bones Key() records: Neck, Body, RightHand, LeftHand.
        // Hair / Breast / Skirt are left to their physics.
        private static readonly int[] KeyGroups = { 1, 3, 4, 5 };

        // ---------------------------------------------------------------- character view

        private class Chara
        {
            public OCIChar C;
            public KkRig Rig;
            public Dictionary<string, OCIChar.BoneInfo> Bones = new Dictionary<string, OCIChar.BoneInfo>();
            public Dictionary<GuideObject, TimelineTrack> Rot, Pos;

            public Chara(OCIChar c)
            {
                C = c;
                Rig = KkRig.For(StudioAccess.SexOf(C));
                foreach (var b in C.listBones)
                {
                    if (b == null || b.boneInfo == null) continue;
                    string name = StudioAccess.BoneName(b);
                    int i;
                    if (Rig.Index.TryGetValue(name, out i) && Rig.IsFk[i]) Bones[name] = b;
                }
                Rot = TimelineAccess.Tracks(C, TimelineAccess.RotId);
                Pos = TimelineAccess.Tracks(C, TimelineAccess.PosId);
            }

            public GuideObject Root { get { return C.guideObject; } }

            public bool GroupActive(OCIChar.BoneInfo b)
            {
                return C.oiCharInfo.activeFK[StudioAccess.FkGroupIndex(b.boneGroup)];
            }

            public bool BodyFk { get { return C.oiCharInfo.enableFK && C.oiCharInfo.activeFK[3]; } }

            private static TimelineTrack Live(Dictionary<GuideObject, TimelineTrack> tracks, GuideObject go)
            {
                TimelineTrack t;
                return go != null && tracks.TryGetValue(go, out t) && t.Enabled && t.Keys.Count > 0 ? t : null;
            }

            /// <summary>The character at time t as the retargeter sees it: visible FK plus the object's own transform.</summary>
            public KkFrame Frame(float t)
            {
                var fk = new Dictionary<string, Vector3>();
                foreach (var kv in Bones)
                {
                    if (!GroupActive(kv.Value)) continue;
                    var track = Live(Rot, kv.Value.guideObject);
                    fk[kv.Key] = track != null ? ((Quaternion)TimelineAccess.Sample(track, t)).eulerAngles : kv.Value.boneInfo.changeAmount.rot;
                }
                var pos = Live(Pos, Root);
                var rot = Live(Rot, Root);
                return new KkFrame
                {
                    Fk = fk,
                    RootPos = pos != null ? (Vector3)TimelineAccess.Sample(pos, t) : Root.changeAmount.pos,
                    RootRot = rot != null ? ((Quaternion)TimelineAccess.Sample(rot, t)).eulerAngles : Root.changeAmount.rot,
                };
            }

            /// <summary>Times of the character's motion keys (FK bones and object position / rotation), ascending.</summary>
            public List<float> KeyTimes()
            {
                var tracks = new List<TimelineTrack>();
                foreach (var b in Bones.Values)
                {
                    var t = Live(Rot, b.guideObject);
                    if (t != null) tracks.Add(t);
                }
                var p = Live(Pos, Root);
                if (p != null) tracks.Add(p);
                var r = Live(Rot, Root);
                if (r != null) tracks.Add(r);
                var times = new List<float>();
                foreach (var t in tracks)
                    foreach (DictionaryEntry e in t.Keys) times.Add((float)e.Key);
                times.Sort();
                var unique = new List<float>();
                foreach (float t in times)
                    if (unique.Count == 0 || t - unique[unique.Count - 1] > Eps) unique.Add(t);
                return unique;
            }

            public TimelineTrack Track(Dictionary<GuideObject, TimelineTrack> tracks, string id, GuideObject go, Undo undo)
            {
                TimelineTrack t;
                if (!tracks.TryGetValue(go, out t))
                {
                    tracks[go] = t = TimelineAccess.Create(C, id, go);
                    undo.Created.Add(t);
                }
                undo.Remember(t);
                return t;
            }

            /// <summary>Key FK rotations and the object position at one time. Returns the number of keys set.</summary>
            public int Write(float time, Dictionary<string, Vector3> fk, Vector3 rootPos, Undo undo, List<string> skipped)
            {
                int keyed = 0;
                foreach (var kv in fk)
                {
                    OCIChar.BoneInfo b;
                    if (!Bones.TryGetValue(kv.Key, out b) || b.guideObject == null)
                    {
                        if (!skipped.Contains(kv.Key)) skipped.Add(kv.Key);
                        continue;
                    }
                    TimelineAccess.SetKey(Track(Rot, TimelineAccess.RotId, b.guideObject, undo), time, Quaternion.Euler(kv.Value));
                    keyed++;
                }
                TimelineAccess.SetKey(Track(Pos, TimelineAccess.PosId, Root, undo), time, rootPos);
                return keyed + 1;
            }

            /// <summary>Key one track (a bone's rotation, or the object position for a null bone) with its curve.</summary>
            public bool WriteKey(ThinKey key, Undo undo, List<string> skipped)
            {
                if (key.Bone == null)
                {
                    TimelineAccess.SetKey(Track(Pos, TimelineAccess.PosId, Root, undo), key.T, key.Value, key.Curve);
                    return true;
                }
                OCIChar.BoneInfo b;
                if (!Bones.TryGetValue(key.Bone, out b) || b.guideObject == null)
                {
                    if (!skipped.Contains(key.Bone)) skipped.Add(key.Bone);
                    return false;
                }
                TimelineAccess.SetKey(Track(Rot, TimelineAccess.RotId, b.guideObject, undo), key.T, key.Value, key.Curve);
                return true;
            }

            /// <summary>
            /// Delete what is keyed strictly between two times on the tracks a generation writes, so
            /// stale keys do not show through between the generated frames. Returns how many.
            /// </summary>
            public int ClearBetween(float t0, float t1, string[] bones, Undo undo)
            {
                int removed = 0;
                foreach (string name in bones)
                {
                    OCIChar.BoneInfo b;
                    TimelineTrack t;
                    if (!Bones.TryGetValue(name, out b) || b.guideObject == null || !Rot.TryGetValue(b.guideObject, out t)) continue;
                    undo.Remember(t);
                    removed += TimelineAccess.RemoveKeysBetween(t, t0, t1);
                }
                TimelineTrack pos;
                if (Pos.TryGetValue(Root, out pos))
                {
                    undo.Remember(pos);
                    removed += TimelineAccess.RemoveKeysBetween(pos, t0, t1);
                }
                return removed;
            }
        }

        // ---------------------------------------------------------------- undo (one step)

        private class Undo
        {
            private struct Saved { public float Time; public object Key; public object Value; public AnimationCurve Curve; }

            public string What;
            public float Duration;
            public List<TimelineTrack> Created = new List<TimelineTrack>();
            private readonly Dictionary<object, List<Saved>> _keys = new Dictionary<object, List<Saved>>();
            private readonly List<TimelineTrack> _tracks = new List<TimelineTrack>();

            public void Remember(TimelineTrack t)
            {
                if (_keys.ContainsKey(t.Interpolable)) return;
                var list = new List<Saved>();
                foreach (DictionaryEntry e in t.Keys) list.Add(new Saved { Time = (float)e.Key, Key = e.Value, Value = TimelineAccess.ValueOf(e.Value), Curve = TimelineAccess.CurveOf(e.Value) });
                _keys[t.Interpolable] = list;
                _tracks.Add(t);
            }

            public int Restore()
            {
                int restored = 0;
                foreach (var t in _tracks)
                {
                    if (!TimelineAccess.IsRegistered(t)) continue; // the scene changed since
                    if (Created.Contains(t))
                    {
                        TimelineAccess.Remove(t);
                    }
                    else
                    {
                        t.Keys.Clear();
                        foreach (var s in _keys[t.Interpolable])
                        {
                            TimelineAccess.SetValue(s.Key, s.Value);
                            TimelineAccess.SetCurve(s.Key, s.Curve);   // thinning replaces the curve object, it never edits one
                            t.Keys.Add(s.Time, s.Key);
                        }
                    }
                    restored++;
                }
                TimelineAccess.SetDuration(Duration);
                return restored;
            }
        }

        private static Undo _undo;

        private static Undo Begin(string what)
        {
            return new Undo { What = what, Duration = TimelineAccess.Duration };
        }

        // ---------------------------------------------------------------- helpers

        private static float Round(float t)
        {
            return Mathf.Max(0f, Mathf.Round(t * 1e4f) / 1e4f);
        }

        private static string S(float seconds)
        {
            return seconds.ToString("0.###");
        }

        private static void RequireBodyFk(Chara ch)
        {
            if (!ch.BodyFk)
                throw new MotionException("このキャラクターは体の FK が切れています。中割りは FK のキーを使うので、FK を入れて「体」にチェックを付けてください");
        }

        /// <summary>The keys a generation goes through, in time order.</summary>
        private class Range
        {
            public List<float> Times = new List<float>();
            public bool FromSelection;
            /// <summary>motion is keyed after the last of them</summary>
            public bool HasLater;

            public int Gaps { get { return Times.Count - 1; } }
            public int FramesOf(int gap) { return Inbetween.FrameCount(Times[gap], Times[gap + 1]); }
            public bool Fillable(int gap)
            {
                int f = FramesOf(gap);
                return f >= Inbetween.MinFrames && f <= Inbetween.MaxFrames;
            }

            /// <summary>Runs of fillable gaps that follow each other, as [first key index, last key index].</summary>
            public List<int[]> Runs()
            {
                var runs = new List<int[]>();
                int g = 0;
                while (g < Gaps)
                {
                    if (!Fillable(g)) { g++; continue; }
                    int end = g;
                    while (end + 1 < Gaps && Fillable(end + 1)) end++;
                    runs.Add(new[] { g, end + 1 });
                    g = end + 1;
                }
                return runs;
            }
        }

        /// <summary>
        /// What to generate: through the keys selected in Timeline when two or more times are selected
        /// (each selected time is a pose to pass, whatever lies between two of them is replaced),
        /// otherwise between the pair of motion keys around the playback cursor. Null without one.
        /// </summary>
        private static Range RangeFor(Chara ch, List<float> times)
        {
            var range = new Range();
            var selected = TimelineAccess.SelectedKeyTimes(ch.C);
            if (selected.Count >= 2)
            {
                range.FromSelection = true;
                foreach (float t in selected)
                {
                    float r = Round(t);
                    if (range.Times.Count == 0 || r - range.Times[range.Times.Count - 1] > Eps) range.Times.Add(r);
                }
            }
            else
            {
                float at = TimelineAccess.PlaybackTime;
                int i = times.Count - 1;
                while (i >= 0 && times[i] > at + Eps) i--;
                if (i >= 0 && i + 1 < times.Count)
                {
                    range.Times.Add(times[i]);
                    range.Times.Add(times[i + 1]);
                }
            }
            if (range.Times.Count < 2) return null;
            float last = range.Times[range.Times.Count - 1];
            foreach (float t in times) range.HasLater |= t > last + Eps;
            return range;
        }

        // ---------------------------------------------------------------- operations

        public static MotionState State(OCIChar c)
        {
            var s = new MotionState();
            s.TimelineProblem = TimelineAccess.Problem;
            if (s.TimelineProblem != null) return s;
            s.Duration = TimelineAccess.Duration;
            s.PlaybackTime = TimelineAccess.PlaybackTime;
            s.IsPlaying = TimelineAccess.IsPlaying;
            s.UndoWhat = _undo != null ? _undo.What : null;
            if (c == null) return s;

            var ch = new Chara(c);
            s.Char = c;
            s.CharName = StudioAccess.NameOf(c);
            s.BodyFk = ch.BodyFk;
            var times = ch.KeyTimes();
            s.KeyCount = times.Count;
            var range = RangeFor(ch, times);
            if (range != null)
            {
                s.HasRange = true;
                s.RangeFromSelection = range.FromSelection;
                s.From = range.Times[0];
                s.To = range.Times[range.Times.Count - 1];
                s.Gaps = range.Gaps;
                for (int g = 0; g < range.Gaps; g++)
                {
                    if (!range.Fillable(g)) continue;
                    s.FillableGaps++;
                    s.Frames += range.FramesOf(g);
                }
                if (range.Gaps == 1) s.Frames = range.FramesOf(0);
                foreach (var run in range.Runs()) s.TooLong |= run[1] - run[0] > Inbetween.MaxGaps;
                s.CanGenerate = s.FillableGaps > 0 && !s.TooLong;
                s.KimodoFrames = Inbetween.FrameCount(s.From, s.To);
                s.CanKimodo = range.Times.Count <= Inbetween.KimodoMaxKeys - 2 * Inbetween.KimodoContext
                    && Inbetween.KimodoFrames(s.From, s.To, range.HasLater) <= Inbetween.KimodoMaxFrames;
            }
            return s;
        }

        /// <summary>Record the pose the character has now as keys at the playback cursor. Returns the time.</summary>
        public static float Key(OCIChar c)
        {
            var ch = new Chara(c);
            RequireBodyFk(ch);
            float t = Round(TimelineAccess.PlaybackTime);
            var fk = new Dictionary<string, Vector3>();
            foreach (var kv in ch.Bones)
            {
                int group = StudioAccess.FkGroupIndex(kv.Value.boneGroup);
                if (Array.IndexOf(KeyGroups, group) < 0 || !ch.C.oiCharInfo.activeFK[group]) continue;
                fk[kv.Key] = kv.Value.boneInfo.changeAmount.rot;
            }
            var undo = Begin("キー打ち " + S(t) + " 秒");
            ch.Write(t, fk, ch.Root.changeAmount.pos, undo, new List<string>());
            TimelineAccess.ExtendDuration(t);
            _undo = undo;
            TimelineAccess.RefreshUi();
            return t;
        }

        /// <summary>Read the keys and build the requests for the server. Nothing is changed yet.</summary>
        public static MotionJob Prepare(OCIChar c, bool passThrough)
        {
            var ch = new Chara(c);
            RequireBodyFk(ch);
            var range = RangeFor(ch, ch.KeyTimes());
            if (range == null)
                throw new MotionException("中割りする範囲がありません。Timeline でキーを 2 つ以上選ぶか、2 つのキーの間に再生位置を置いてください");
            var runs = range.Runs();
            if (runs.Count == 0)
            {
                string found = range.Gaps == 1 ? "キーの間隔が " + range.FramesOf(0) + " フレーム(30fps)です。" : "選んだキーの間隔に、生成できる長さのものがありません。";
                throw new MotionException(found + "生成できるのは " + Inbetween.MinFrames + "〜" + Inbetween.MaxFrames + " フレーム(約 0.6〜1.9 秒)です");
            }
            var rt = new Retargeter(ch.Rig, ch.Root.changeAmount.scale.y);
            var job = new MotionJob { Ch = ch, Rt = rt, From = range.Times[0], To = range.Times[range.Times.Count - 1] };
            int filled = 0;
            foreach (var run in runs)
            {
                int gaps = run[1] - run[0];
                if (gaps > Inbetween.MaxGaps)
                    throw new MotionException("続けて生成できるのは " + Inbetween.MaxGaps + " 区間までです(" + gaps + " 区間が続いています)。選ぶキーを減らして、分けて生成してください");
                var times = range.Times.GetRange(run[0], gaps + 1).ToArray();
                // something moves after this run when a later run or a skipped gap follows it, or motion is keyed after the range
                bool motionAfter = run[1] < range.Times.Count - 1 || range.HasLater;
                job.Plans.Add(Inbetween.BuildRequest(rt, ch.Frame, times, passThrough, motionAfter));
                filled += gaps;
            }
            job.SkippedGaps = range.Gaps - filled;
            return job;
        }

        /// <summary>
        /// The same for Kimodo: one request for the whole range, with motion that follows the prompt
        /// and passes through the keys. The gaps may have any length.
        /// </summary>
        public static MotionJob PrepareKimodo(OCIChar c, string prompt)
        {
            prompt = (prompt ?? "").Trim();
            if (prompt.Length == 0) throw new MotionException("パターンが選ばれていません。「パターンから選ぶ」で選んでください");
            var ch = new Chara(c);
            RequireBodyFk(ch);
            var range = RangeFor(ch, ch.KeyTimes());
            if (range == null)
                throw new MotionException("生成する範囲がありません。Timeline でキーを 2 つ以上選ぶか、2 つのキーの間に再生位置を置いてください");
            float from = range.Times[0], to = range.Times[range.Times.Count - 1];
            if (range.Times.Count > Inbetween.KimodoMaxKeys - 2 * Inbetween.KimodoContext)
                throw new MotionException("選んだキーが多すぎます(" + range.Times.Count + " 個)。" + (Inbetween.KimodoMaxKeys - 2 * Inbetween.KimodoContext) + " 個までにしてください");
            if (Inbetween.KimodoFrames(from, to, range.HasLater) > Inbetween.KimodoMaxFrames)
                throw new MotionException("範囲が長すぎます(" + Inbetween.FrameCount(from, to) + " フレーム)。パターンから作れるのは 1 回に約 " + (Inbetween.KimodoMaxFrames / Inbetween.Fps) + " 秒までです");
            var rt = new Retargeter(ch.Rig, ch.Root.changeAmount.scale.y);
            var job = new MotionJob { Ch = ch, Rt = rt, From = from, To = to, What = "パターンから生成" };
            job.Plans.Add(Inbetween.BuildKimodoRequest(rt, ch.Frame, range.Times.ToArray(), prompt, range.HasLater));
            return job;
        }

        /// <summary>
        /// Kimodo, added on: motion that follows the prompt for the given number of seconds, starting
        /// from what the Timeline shows at the playback cursor. Whatever is keyed in that stretch is replaced.
        /// </summary>
        public static MotionJob PrepareKimodoExtend(OCIChar c, string prompt, float seconds)
        {
            prompt = (prompt ?? "").Trim();
            if (prompt.Length == 0) throw new MotionException("パターンが選ばれていません。「パターンから選ぶ」で選んでください");
            var ch = new Chara(c);
            RequireBodyFk(ch);
            float from = Round(TimelineAccess.PlaybackTime);
            int frames = Mathf.RoundToInt(seconds * Inbetween.Fps);
            float to = Round(from + frames / (float)Inbetween.Fps);
            if (frames < 2 || Inbetween.KimodoFrames(from, to, false) > Inbetween.KimodoMaxFrames)
                throw new MotionException("足せる長さは1回に約" + (Inbetween.KimodoMaxFrames / Inbetween.Fps - 1) + "秒までです");
            var rt = new Retargeter(ch.Rig, ch.Root.changeAmount.scale.y);
            var job = new MotionJob { Ch = ch, Rt = rt, From = from, To = to, What = "続きを足す" };
            job.Plans.Add(Inbetween.BuildKimodoRequest(rt, ch.Frame, new[] { from, to }, prompt, false, true));
            return job;
        }

        /// <summary>Write the server's answers to a prepared job (one per request, in order) into the Timeline.</summary>
        public static MotionResult Commit(MotionJob job, List<JObject> results, bool wristLerp, int thinLevel)
        {
            var ch = (Chara)job.Ch;
            if (results.Count != job.Plans.Count) throw new Exception("got " + results.Count + " results for " + job.Plans.Count + " requests");
            // the scene may have changed while the model ran
            if (!StudioAccess.InScene(ch.C)) throw new MotionException("生成中にシーンが変わったため、何も書き込みませんでした");
            // tracks may have been added or removed meanwhile: look them up again
            ch.Rot = TimelineAccess.Tracks(ch.C, TimelineAccess.RotId);
            ch.Pos = TimelineAccess.Tracks(ch.C, TimelineAccess.PosId);

            // Everything is read from the Timeline as it is now, before any of it is written.
            var r = new MotionResult { From = job.From, To = job.To, SkippedGaps = job.SkippedGaps };
            var frames = new List<GeneratedFrame>();
            var thinned = new List<ThinKey>();
            thinLevel = Thinner.ClampLevel(thinLevel);
            if (thinLevel > 0) r.Thin = new ThinInfo();
            var thinClock = new System.Diagnostics.Stopwatch();
            for (int i = 0; i < job.Plans.Count; i++)
            {
                var plan = job.Plans[i];
                var applied = Inbetween.ApplyResult(job.Rt, plan, results[i], ch.Frame, wristLerp);
                if (plan.Path == MotiongenClient.KimodoPath) Inbetween.LastSeed = (int)plan.Request["seed"];
                // The keys keep their values; tracks that had no key there get one with the value
                // they showed, so nothing outside the gaps changes.
                var atKeys = new List<GeneratedFrame>();
                foreach (float t in plan.Times)
                {
                    var f = ch.Frame(t);
                    var fk = new Dictionary<string, Vector3>();
                    foreach (string name in job.Rt.WrittenBones)
                    {
                        Vector3 e;
                        fk[name] = f.Fk.TryGetValue(name, out e) ? e : ch.Rig.RestEuler[ch.Rig.Need(name)];
                    }
                    atKeys.Add(new GeneratedFrame { T = t, Fk = fk, RootPos = f.RootPos });
                }
                if (applied.End != null)
                {
                    atKeys[atKeys.Count - 1] = applied.End;   // nothing was keyed to arrive at: the motion's own last frame
                    r.FreeEnd = true;
                }
                if (r.Thin == null)
                {
                    frames.AddRange(atKeys);
                    frames.AddRange(applied.Frames);
                }
                else
                {
                    // applied.Frames holds the gaps one after another, each without its two end keys
                    int at = 0;
                    for (int g = 0; g < plan.Gaps; g++)
                    {
                        int n = plan.Frames[g];
                        var gap = new List<GeneratedFrame> { atKeys[g] };
                        gap.AddRange(applied.Frames.GetRange(at, n - 1));
                        gap.Add(atKeys[g + 1]);
                        at += n - 1;
                        var times = new float[n + 1];
                        var fks = new Dictionary<string, Vector3>[n + 1];
                        var roots = new Vector3[n + 1];
                        for (int k = 0; k <= n; k++)
                        {
                            times[k] = Round(gap[k].T);
                            fks[k] = gap[k].Fk;
                            roots[k] = gap[k].RootPos;
                        }
                        thinClock.Start();
                        thinned.AddRange(Thinner.Run(job.Rt, times, fks, roots, thinLevel, r.Thin));
                        thinClock.Stop();
                    }
                }
                r.GeneratedFrames += applied.Frames.Count + (applied.End != null ? 1 : 0);
                r.Gaps += plan.Gaps;
                r.EndHips = Mathf.Max(r.EndHips, applied.EndHips);
                r.EndAngle = Mathf.Max(r.EndAngle, applied.EndAngle);
                r.Lifted = Mathf.Max(r.Lifted, applied.Lifted);
            }

            if (r.Thin != null)
                KKMotionBricksPlugin.Log.LogInfo("Thinned " + r.Thin.Before + " keys to " + r.Thin.After + " in " + thinClock.ElapsedMilliseconds + " ms (level " + thinLevel
                    + ", drift " + (r.Thin.WorldMax * 1000f).ToString("0.0") + " mm)");
            var undo = Begin(job.What + " " + S(job.From) + "〜" + S(job.To) + " 秒");
            var skipped = new List<string>();
            foreach (var plan in job.Plans)
                for (int g = 0; g < plan.Gaps; g++)
                    r.RemovedKeys += ch.ClearBetween(plan.Times[g], plan.Times[g + 1], job.Rt.WrittenBones, undo);
            foreach (var f in frames) r.Keys += ch.Write(Round(f.T), f.Fk, f.RootPos, undo, skipped);
            foreach (var k in thinned)
                if (ch.WriteKey(k, undo, skipped)) r.Keys++;
            TimelineAccess.ExtendDuration(job.To);
            _undo = undo;
            TimelineAccess.PruneSelection();
            TimelineAccess.RefreshUi();
            if (!TimelineAccess.IsPlaying) TimelineAccess.Seek(TimelineAccess.PlaybackTime); // show the new keys

            if (skipped.Count > 0) r.Warnings.Add("このキャラクターに無い FK ボーン: " + string.Join(", ", skipped.ToArray()));
            if (!ch.C.oiCharInfo.activeFK[1]) r.Warnings.Add("FK の「首」が切れているので、生成した首と頭の動きは表示されません");
            return r;
        }

        /// <summary>Take back the last Key or Commit. Returns what it was.</summary>
        public static string UndoLast()
        {
            var undo = _undo;
            if (undo == null) throw new MotionException("取り消せる操作がありません(取り消せるのは直前の 1 回だけです)");
            _undo = null;
            undo.Restore();
            TimelineAccess.PruneSelection();
            TimelineAccess.RefreshUi();
            if (!TimelineAccess.IsPlaying) TimelineAccess.Seek(TimelineAccess.PlaybackTime);
            return undo.What;
        }
    }
}
