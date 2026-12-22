using System;
using System.Collections.Generic;
using Newtonsoft.Json.Linq;
using UnityEngine;

// One request fills a chain of gaps through several keys (as MMD-AINakawari's nakawari.py does).
namespace KKMotionBricks.Motion
{
    /// <summary>The character at a time: what is not generated comes from here.</summary>
    internal delegate KkFrame FrameSampler(float t);

    /// <summary>How the canonical frame relates to the scene (SOMA coordinates).</summary>
    internal class Canon
    {
        public Vector3 RefPos;
        public float RefYaw;
        public float Lift;
    }

    /// <summary>One request: a chain of gaps through Times[0] .. Times[n], generated in one go.</summary>
    internal class Plan
    {
        /// <summary>key times, n + 1 of them</summary>
        public float[] Times;
        /// <summary>30 fps frames in each of the n gaps</summary>
        public int[] Frames;
        public int TotalFrames;
        public Canon Canon;
        /// <summary>the keys in the canonical frame</summary>
        public SomaPose[] Keys;
        public bool PassThrough;
        public JObject Request;
        /// <summary>where the request goes: MotiongenClient.GeneratePath or KimodoPath</summary>
        public string Path = MotiongenClient.GeneratePath;
        /// <summary>frames the answer holds, and which of them is Times[0] (Kimodo is also given frames outside the range)</summary>
        public int ResultFrames, Offset;
        /// <summary>interpolate the wrists between the keys when the user asks for it (off for Kimodo: a prompt may move them)</summary>
        public bool AllowWristLerp = true;
        /// <summary>the last of Times is not a key to arrive at: the motion ends wherever the model takes it</summary>
        public bool FreeEnd;

        public float T0 { get { return Times[0]; } }
        public float T1 { get { return Times[Times.Length - 1]; } }
        public int Gaps { get { return Frames.Length; } }
    }

    internal class GeneratedFrame
    {
        public float T;
        public Dictionary<string, Vector3> Fk;
        public Vector3 RootPos;
    }

    internal class Applied
    {
        /// <summary>frames strictly between the keys</summary>
        public List<GeneratedFrame> Frames = new List<GeneratedFrame>();
        /// <summary>how far the model's frame at a key is from that key, at worst</summary>
        public float EndHips, EndAngle;
        /// <summary>largest amount the hips were raised to keep the feet above the floor (m)</summary>
        public float Lifted;
        /// <summary>the frame at the last time, for a plan with a free end</summary>
        public GeneratedFrame End;
    }

    // In-betweening a chain of gaps between Timeline keys with MotionBricks. The model works at 30 fps in a canonical
    // frame where the first key stands at the XZ origin facing +Z with the lowest foot of any key
    // on the floor. With several gaps the server feeds the last 4 frames of one gap to the next as
    // its context, so the motion carries through the keys in between. Main thread only (Unity math).
    internal static class Inbetween
    {
        public const int Fps = 30;
        public const int MinFrames = 17;
        public const int MaxFrames = 57;
        private const float ToeGround = 0.02f;
        private const int GroundSpread = 4;
        private const int Context = 4;
        /// <summary>the server takes at most this many gaps in one request</summary>
        public const int MaxGaps = 16;
        /// <summary>Kimodo: frames in one request, and poses taken from outside the range at each end to carry the motion across</summary>
        public const int KimodoMaxFrames = 300;
        public const int KimodoContext = 3;
        public const int KimodoMaxKeys = 64;

        private static readonly int[] Toes = { Soma.Joint("LeftToeBase"), Soma.Joint("RightToeBase") };
        private static readonly int[] Ankles = { Soma.Joint("LeftFoot"), Soma.Joint("RightFoot") };
        private static readonly int[] Wrists = { Soma.Joint("LeftHand"), Soma.Joint("RightHand") };
        private static readonly float AnkleAboveToe = Soma.Neutral[Ankles[0]].y - Soma.Neutral[Toes[0]].y;

        public static int FrameCount(float t0, float t1)
        {
            return Mathf.RoundToInt((t1 - t0) * Fps);
        }

        private static float YawOf(Quaternion q)
        {
            var f = q * new Vector3(0f, 0f, 1f);
            return Mathf.Atan2(f.x, f.z);
        }

        private static Quaternion Yaw(float radians)
        {
            return Quaternion.AngleAxis(radians * Mathf.Rad2Deg, Vector3.up);
        }

        /// <summary>Height of the sole above the model's toe-base level (0.02 = standing on the floor).</summary>
        private static float SoleHeight(SomaPose pose)
        {
            Quaternion[] G;
            Vector3[] P;
            Retargeter.SomaFk(pose, out G, out P);
            float h = float.MaxValue;
            foreach (int j in Toes) h = Mathf.Min(h, P[j].y);
            foreach (int j in Ankles) h = Mathf.Min(h, P[j].y - AnkleAboveToe);
            return h;
        }

        private static SomaPose Turned(SomaPose p, Quaternion r, Vector3 hips)
        {
            var local = (Quaternion[])p.Local.Clone();
            local[0] = r * p.Local[0];
            return new SomaPose { Hips = hips, Local = local };
        }

        private static SomaPose ToCanon(SomaPose p, Canon c)
        {
            var r = Yaw(-c.RefYaw);
            var hips = r * (p.Hips - c.RefPos);
            hips.y += c.Lift;
            return Turned(p, r, hips);
        }

        private static SomaPose FromCanon(SomaPose p, Canon c)
        {
            var r = Yaw(c.RefYaw);
            var hips = p.Hips;
            hips.y -= c.Lift;
            return Turned(p, r, r * hips + c.RefPos);
        }

        private static JObject Wire(SomaPose p)
        {
            var o = new JObject();
            o["root"] = new JArray((double)p.Hips.x, (double)p.Hips.y, (double)p.Hips.z);
            var rot = new JArray();
            foreach (var q in p.Local)
            {
                rot.Add((double)q.x);
                rot.Add((double)q.y);
                rot.Add((double)q.z);
                rot.Add((double)q.w);
            }
            o["local_rot"] = rot;
            return o;
        }

        /// <summary>The key a on its way to b, a fraction t along (hips on a line, rotations on arcs).</summary>
        private static SomaPose StepToward(SomaPose a, SomaPose b, float t)
        {
            var local = new Quaternion[a.Local.Length];
            for (int j = 0; j < local.Length; j++) local[j] = Quaternion.Slerp(a.Local[j], b.Local[j], t);
            return new SomaPose { Hips = Vector3.Lerp(a.Hips, b.Hips, t), Local = local };
        }

        /// <summary>
        /// Build the MotionBricks request for the gaps between times[0] .. times[n]. The context is the
        /// 4 frames ending at times[0]. With passThrough each key is given together with the pose one
        /// frame further on, so the model moves through it instead of settling on it: toward the next
        /// key for the keys inside the chain, and what the Timeline shows after the last key when
        /// motionAfter says something is keyed there.
        /// </summary>
        public static Plan BuildRequest(Retargeter rt, FrameSampler sample, float[] times, bool passThrough, bool motionAfter)
        {
            int n = times.Length - 1;
            if (n < 1 || n > MaxGaps) throw new Exception("a chain is 1-" + MaxGaps + " gaps (got " + n + ")");
            var frames = new int[n];
            int total = 0;
            for (int g = 0; g < n; g++)
            {
                frames[g] = FrameCount(times[g], times[g + 1]);
                if (frames[g] < MinFrames || frames[g] > MaxFrames)
                    throw new Exception("the keys are " + frames[g] + " frames apart at 30 fps; MotionBricks fills " + MinFrames + "-" + MaxFrames + " frames (about 0.6-1.9 s)");
                total += frames[g];
            }
            var soma = new SomaPose[n + 1];
            float lowest = float.MaxValue;
            for (int k = 0; k <= n; k++)
            {
                soma[k] = rt.KkToSoma(sample(times[k]));
                lowest = Mathf.Min(lowest, SoleHeight(soma[k]));
            }
            var canon = new Canon { RefPos = new Vector3(soma[0].Hips.x, 0f, soma[0].Hips.z), RefYaw = YawOf(soma[0].Local[0]), Lift = ToeGround - lowest };
            var keys = new SomaPose[n + 1];
            for (int k = 0; k <= n; k++) keys[k] = ToCanon(soma[k], canon);

            var context = new JArray();
            for (int i = 0; i < Context; i++)
            {
                if (i == Context - 1) context.Add(Wire(keys[0]));
                else context.Add(Wire(ToCanon(rt.KkToSoma(sample(Mathf.Max(0f, times[0] - (Context - 1 - i) / (float)Fps))), canon)));
            }
            var targets = new JArray();
            for (int k = 1; k <= n; k++)
            {
                var poses = new JArray();
                poses.Add(Wire(keys[k]));
                if (passThrough && k < n) poses.Add(Wire(StepToward(keys[k], keys[k + 1], 1f / frames[k])));
                else if (passThrough && motionAfter) poses.Add(Wire(ToCanon(rt.KkToSoma(sample(times[n] + 1f / Fps)), canon)));
                var target = new JObject();
                target["poses"] = poses;
                target["frames"] = frames[k - 1];
                target["num_poses_to_use"] = poses.Count;
                targets.Add(target);
            }
            var request = new JObject();
            request["context"] = context;
            request["targets"] = targets;
            return new Plan { Times = times, Frames = frames, TotalFrames = total, Canon = canon, Keys = keys, PassThrough = passThrough, Request = request, ResultFrames = total + 1 };
        }

        /// <summary>Frames Kimodo is asked for when the range times[0] .. times[n] is generated (context included).</summary>
        public static int KimodoFrames(float first, float last, bool motionAfter)
        {
            return Mathf.Min(KimodoContext, FrameCount(0f, first)) + FrameCount(first, last) + 1 + (motionAfter ? KimodoContext : 0);
        }

        /// <summary>
        /// Build the Kimodo request for the range times[0] .. times[n]: motion that follows the prompt
        /// and passes through the pose at each of the times. After MMD-AINakawari's pipeline.prepare:
        /// the poses the Timeline shows just outside the range are given as keys too (before it always,
        /// after it when motionAfter says something is keyed there), so the motion joins what is around
        /// it; those frames are generated and thrown away.
        /// </summary>
        public static Plan BuildKimodoRequest(Retargeter rt, FrameSampler sample, float[] times, string prompt, bool motionAfter)
        {
            return BuildKimodoRequest(rt, sample, times, prompt, motionAfter, false);
        }

        /// <summary>
        /// With freeEnd the last time is only where the motion stops: no pose is given there (or after
        /// it), so the motion continues from the first key as the prompt says.
        /// </summary>
        public static Plan BuildKimodoRequest(Retargeter rt, FrameSampler sample, float[] times, string prompt, bool motionAfter, bool freeEnd)
        {
            if (freeEnd) motionAfter = false;
            int n = times.Length - 1;
            if (n < 1) throw new Exception("a range needs two keys");
            var frames = new int[n];
            int total = 0;
            for (int g = 0; g < n; g++)
            {
                frames[g] = FrameCount(times[g], times[g + 1]);
                if (frames[g] < 1) throw new Exception("two keys are less than a frame apart at 30 fps");
                total += frames[g];
            }
            int before = Mathf.Min(KimodoContext, FrameCount(0f, times[0]));
            int after = motionAfter ? KimodoContext : 0;
            int count = before + total + 1 + after;
            var soma = new SomaPose[n + 1];
            float lowest = float.MaxValue;
            for (int k = 0; k <= n; k++)
            {
                soma[k] = rt.KkToSoma(sample(times[k]));
                if (!freeEnd || k < n) lowest = Mathf.Min(lowest, SoleHeight(soma[k]));
            }
            var canon = new Canon { RefPos = new Vector3(soma[0].Hips.x, 0f, soma[0].Hips.z), RefYaw = YawOf(soma[0].Local[0]), Lift = ToeGround - lowest };
            var keys = new SomaPose[n + 1];
            for (int k = 0; k <= n; k++) keys[k] = ToCanon(soma[k], canon);

            var wire = new JArray();
            for (int i = 0; i < before; i++)
                wire.Add(KimodoKey(ToCanon(rt.KkToSoma(sample(times[0] - (before - i) / (float)Fps)), canon), i));
            int at = before;
            for (int k = 0; k <= n; k++)
            {
                if (!freeEnd || k < n) wire.Add(KimodoKey(keys[k], at));
                if (k < n) at += frames[k];
            }
            for (int i = 1; i <= after; i++)
                wire.Add(KimodoKey(ToCanon(rt.KkToSoma(sample(times[n] + i / (float)Fps)), canon), at + i));
            var request = new JObject();
            request["prompt"] = prompt;
            request["num_frames"] = count;
            request["keys"] = wire;
            // Picked here and not by the server (-1), so that the motion just made can be repeated
            int seed = KKMotionBricksPlugin.Seed.Value;
            if (seed < 0) seed = NewSeed();
            request["seed"] = seed;
            request["cfg_weight"] = new JArray((double)KimodoWeight(KKMotionBricksPlugin.PromptWeight.Value), (double)KimodoWeight(KKMotionBricksPlugin.KeyWeight.Value));
            return new Plan
            {
                Times = times, Frames = frames, TotalFrames = total, Canon = canon, Keys = keys, Request = request,
                Path = MotiongenClient.KimodoPath, ResultFrames = count, Offset = before, AllowWristLerp = false, FreeEnd = freeEnd,
            };
        }

        public const float KimodoWeightMin = 0.5f, KimodoWeightMax = 10f, KimodoWeightDefault = 2f;

        /// <summary>A weight the server accepts, in steps of 0.5.</summary>
        /// <summary>The seed of the Kimodo motion written last, -1 before the first one.</summary>
        public static int LastSeed = -1;
        private static readonly System.Random SeedSource = new System.Random();

        public static int NewSeed()
        {
            lock (SeedSource) return SeedSource.Next(0, 1000000);   // six digits: enough variety, and readable in the panel
        }

        public static float KimodoWeight(float value)
        {
            if (float.IsNaN(value)) return KimodoWeightDefault;
            return Mathf.Clamp(Mathf.Round(value * 2f) / 2f, KimodoWeightMin, KimodoWeightMax);
        }

        private static JObject KimodoKey(SomaPose p, int frame)
        {
            var o = Wire(p);
            o["frame"] = frame;
            return o;
        }

        private static SomaPose[] ParseResult(JObject res, int frames)
        {
            int J = Soma.Count;
            int n = res["num_frames"] != null ? (int)res["num_frames"] : -1;
            if (n != frames) throw new Exception("motiongen returned " + n + " frames (expected " + frames + ")");
            var names = res["names"] as JArray;
            if (names == null || names.Count != J) throw new Exception("motiongen returned a different skeleton");
            for (int j = 0; j < J; j++)
                if ((string)names[j] != Soma.Names[j]) throw new Exception("motiongen returned a different joint order");
            var root = res["root"] as JArray;
            var rot = res["local_rot"] as JArray;
            if (root == null || rot == null || root.Count != n * 3 || rot.Count != n * J * 4) throw new Exception("motiongen returned a result of the wrong size");
            var poses = new SomaPose[n];
            for (int k = 0; k < n; k++)
            {
                var local = new Quaternion[J];
                for (int j = 0; j < J; j++)
                {
                    int o = (k * J + j) * 4;
                    local[j] = Retargeter.Norm(new Quaternion((float)rot[o], (float)rot[o + 1], (float)rot[o + 2], (float)rot[o + 3]));
                }
                poses[k] = new SomaPose { Hips = new Vector3((float)root[k * 3], (float)root[k * 3 + 1], (float)root[k * 3 + 2]), Local = local };
            }
            return poses;
        }

        /// <summary>
        /// Raise the hips of the frames between two keys (poses[start] and poses[start + count]) so no
        /// foot dips below the model's floor. The lift is widened and smoothed over GroundSpread frames
        /// and fades to nothing at both keys. Returns the peak.
        /// </summary>
        private static float KeepAboveGround(SomaPose[] poses, int start, int count, bool fadeAtEnd)
        {
            int n = count + 1;
            var lift = new float[n];
            bool any = false;
            for (int i = 0; i < n; i++)
            {
                lift[i] = Mathf.Max(0f, ToeGround - SoleHeight(poses[start + i]));
                any |= lift[i] > 0f;
            }
            if (!any) return 0f;
            int k = GroundSpread;
            var wide = new float[n];
            for (int i = 0; i < n; i++)
                for (int w = Math.Max(0, i - k); w <= Math.Min(n - 1, i + k); w++) wide[i] = Mathf.Max(wide[i], lift[w]);
            float peak = 0f;
            for (int i = 0; i < n; i++)
            {
                float sum = 0f;
                int samples = 0;
                for (int w = Math.Max(0, i - k); w <= Math.Min(n - 1, i + k); w++)
                {
                    sum += wide[w];
                    samples++;
                }
                float d = sum / samples * Mathf.Min(1f, (fadeAtEnd ? Mathf.Min(i, n - 1 - i) : i) / (float)k);
                poses[start + i].Hips.y += d;
                peak = Mathf.Max(peak, d);
            }
            return peak;
        }

        /// <summary>
        /// Turn the model's frames into Timeline values: every 30 fps frame strictly between two keys
        /// of the chain. With wristLerp the wrists are interpolated between the keys instead of taken
        /// from the model, which tends to over-rotate them.
        /// </summary>
        public static Applied ApplyResult(Retargeter rt, Plan plan, JObject res, FrameSampler sample, bool wristLerp)
        {
            var poses = ParseResult(res, plan.ResultFrames);
            var applied = new Applied();
            wristLerp &= plan.AllowWristLerp;
            int start = plan.Offset;
            for (int g = 0; g < plan.Gaps; g++)
            {
                int n = plan.Frames[g];
                SomaPose keyA = plan.Keys[g], keyB = plan.Keys[g + 1];
                if (wristLerp)
                {
                    foreach (int j in Wrists)
                        for (int k = 0; k <= n; k++) poses[start + k].Local[j] = Quaternion.Slerp(keyA.Local[j], keyB.Local[j], k / (float)n);
                }
                bool free = plan.FreeEnd && g == plan.Gaps - 1;
                // with a free end nothing waits at the last frame: the lift fades in from the first key only
                applied.Lifted = Mathf.Max(applied.Lifted, KeepAboveGround(poses, start, n, !free));
                var last = poses[start + n];
                if (!free)
                {
                    applied.EndHips = Mathf.Max(applied.EndHips, Vector3.Distance(last.Hips, keyB.Hips));
                    for (int j = 0; j < Soma.Count; j++) applied.EndAngle = Mathf.Max(applied.EndAngle, Quaternion.Angle(last.Local[j], keyB.Local[j]));
                }
                float t0 = plan.Times[g], t1 = plan.Times[g + 1];
                for (int k = 1; k <= n; k++)
                {
                    if (k == n && !free) break;
                    float t = t0 + (t1 - t0) * k / n;
                    var b = sample(t);
                    Vector3 rootPos;
                    var fk = rt.SomaToKk(FromCanon(poses[start + k], plan.Canon), b.Fk, b.RootRot, out rootPos);
                    var frame = new GeneratedFrame { T = t, Fk = fk, RootPos = rootPos };
                    if (k == n) applied.End = frame;
                    else applied.Frames.Add(frame);
                }
                start += n;
            }
            return applied;
        }
    }
}
