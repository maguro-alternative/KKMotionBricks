using System.Collections.Generic;
using UnityEngine;

namespace KKMotionBricks.Motion
{
    /// <summary>One key of a thinned track.</summary>
    internal class ThinKey
    {
        /// <summary>FK bone name; null = the character object's position</summary>
        public string Bone;
        public float T;
        /// <summary>Quaternion for a bone, Vector3 for the position</summary>
        public object Value;
        /// <summary>Curve from this key to the track's next one; null on the last key of the gap (its curve is not touched)</summary>
        public AnimationCurve Curve;
    }

    internal class ThinInfo
    {
        public int Before, After;
        /// <summary>largest drift of a hand, foot or the head against the per-frame motion, metres</summary>
        public float WorldMax;
    }

    // Thinning of generated keys: a generation writes a key on every frame, which is hard to edit by hand
    // afterwards. This drops the keys a Timeline curve can stand in for. After MMD-AINakawari's thin.py
    // (same three steps), for Timeline instead of VMD:
    //   - a Timeline key carries one AnimationCurve that maps the 0..1 position up to the next key, for
    //     a rotation (SlerpUnclamped) or for all three axes of a position at once (LerpUnclamped). The
    //     curve here has two keys, (0,0) and (1,1), and the fit chooses their two tangents.
    //   - every fit is checked with the very calls Timeline makes, so a kept curve is within tolerance
    //     whatever the fitting did.
    // 1. Frames where the whole body gets a key: go on while every track still fits one curve.
    // 2. Per track, keep only the keys that track needs out of those (a still bone keeps none).
    // 3. Check hands, feet and head with the whole skeleton: per-bone errors add up along the chain. Where
    //    they drift, keys go back onto the bones above them until it holds.
    // One gap (two user keys and the frames between them) at a time; the gap's ends are always kept.
    // Main thread only (Unity math).
    internal static class Thinner
    {
        public static readonly string[] LevelNames = { "しない", "細かく", "ふつう", "粗く", "とても粗く" };
        private static readonly float[] LevelScale = { 0f, 0.5f, 1f, 2f, 4f };
        public const int DefaultLevel = 2;

        private const float AngleTolerance = 0.5f;    // degrees, per bone
        private const float MoveTolerance = 0.004f;   // metres, the object's position
        // Metres, hands / feet / head with the whole skeleton. thin.py uses 5 mm, but MMD's feet hang on IK and
        // are left out of its check. Here the legs are FK: half a degree at the thigh is 7 mm at the toes, and
        // at 5 mm the check put back half as many keys again as the per-bone fit had left (434 -> 671 in a
        // 99-frame test, against 439 at 10 mm).
        private const float WorldTolerance = 0.010f;
        private const int Lookahead = 4;              // frames to try past a miss: a longer span sometimes fits again
        private const int MaxRounds = 6;              // rounds of putting keys back before a span returns to every frame

        private static readonly string[] Watch =
        {
            "cf_j_hand_L", "cf_j_hand_R", "cf_j_head", "cf_j_leg03_L", "cf_j_leg03_R", "cf_j_toes_L", "cf_j_toes_R",
        };

        /// <summary>Degrees between two rotations. Quaternion.Angle cannot tell anything under about 0.05° from zero.</summary>
        private static float Angle(Quaternion a, Quaternion b)
        {
            var r = Quaternion.Inverse(a) * b;
            return 2f * Mathf.Atan2(new Vector3(r.x, r.y, r.z).magnitude, Mathf.Abs(r.w)) * Mathf.Rad2Deg;
        }

        public static int ClampLevel(int level)
        {
            return Mathf.Clamp(level, 0, LevelNames.Length - 1);
        }

        private class Track
        {
            public string Bone;
            public Quaternion[] Q;
            public Vector3[] P;
            public float Tol;
            public HashSet<int> Req = new HashSet<int>();
            public List<int> Kept;
            private readonly Dictionary<int, AnimationCurve> _fits = new Dictionary<int, AnimationCurve>();
            private static readonly AnimationCurve None = new AnimationCurve();

            /// <summary>The curve that stands in for the frames strictly between i and j, or null.</summary>
            public AnimationCurve Fit(int i, int j)
            {
                AnimationCurve c;
                int key = i * 4096 + j;
                if (!_fits.TryGetValue(key, out c)) _fits[key] = c = (Q != null ? FitRotation(i, j) : FitPosition(i, j)) ?? None;
                return ReferenceEquals(c, None) ? null : c;
            }

            public Quaternion RotAt(int f, AnimationCurve c, int i, int j)
            {
                return Quaternion.SlerpUnclamped(Q[i], Q[j], c.Evaluate((f - i) / (float)(j - i)));
            }

            public Vector3 PosAt(int f, AnimationCurve c, int i, int j)
            {
                return Vector3.LerpUnclamped(P[i], P[j], c.Evaluate((f - i) / (float)(j - i)));
            }

            private bool Holds(AnimationCurve c, int i, int j)
            {
                for (int f = i + 1; f < j; f++)
                {
                    if (Q != null ? Angle(RotAt(f, c, i, j), Q[f]) > Tol : Vector3.Distance(PosAt(f, c, i, j), P[f]) > Tol) return false;
                }
                return true;
            }

            private AnimationCurve Try(float[] y, int i, int j)
            {
                var linear = AnimationCurve.Linear(0f, 0f, 1f, 1f);
                if (j - i < 2 || Holds(linear, i, j)) return linear;
                if (y == null) return null;
                var c = Hermite(y);
                return c != null && Holds(c, i, j) ? c : null;
            }

            private AnimationCurve FitRotation(int i, int j)
            {
                float[] y = null;
                var rel = Quaternion.Inverse(Q[i]) * Q[j];
                if (rel.w < 0f) rel = new Quaternion(-rel.x, -rel.y, -rel.z, -rel.w);
                var v = new Vector3(rel.x, rel.y, rel.z);
                float theta = 2f * Mathf.Atan2(v.magnitude, rel.w);
                if (j - i >= 2 && theta > 1e-4f)
                {
                    // how far each frame has turned about the axis of the whole turn, as a share of it
                    var axis = v.normalized;
                    y = new float[j - i - 1];
                    for (int f = i + 1; f < j; f++)
                    {
                        var r = Quaternion.Inverse(Q[i]) * Q[f];
                        if (r.w < 0f) r = new Quaternion(-r.x, -r.y, -r.z, -r.w);
                        y[f - i - 1] = 2f * Mathf.Atan2(Vector3.Dot(new Vector3(r.x, r.y, r.z), axis), r.w) / theta;
                    }
                }
                return Try(y, i, j);
            }

            private AnimationCurve FitPosition(int i, int j)
            {
                float[] y = null;
                var d = P[j] - P[i];
                if (j - i >= 2 && d.sqrMagnitude > 1e-12f)
                {
                    y = new float[j - i - 1];
                    for (int f = i + 1; f < j; f++) y[f - i - 1] = Vector3.Dot(P[f] - P[i], d) / d.sqrMagnitude;
                }
                return Try(y, i, j);
            }

            /// <summary>
            /// Least squares for the two tangents of the curve through (0,0) and (1,1) that passes the
            /// shares y at u = k/n, pulled slightly toward the straight line so few points still decide.
            /// </summary>
            private static AnimationCurve Hermite(float[] y)
            {
                int n = y.Length + 1;
                const double ridge = 1e-6;
                double aa = ridge, bb = ridge, ab = 0, ar = ridge, br = ridge;
                for (int k = 1; k < n; k++)
                {
                    double u = k / (double)n, u2 = u * u, u3 = u2 * u;
                    double a = u3 - 2 * u2 + u, b = u3 - u2, r = y[k - 1] - (-2 * u3 + 3 * u2);
                    aa += a * a;
                    bb += b * b;
                    ab += a * b;
                    ar += a * r;
                    br += b * r;
                }
                double det = aa * bb - ab * ab;
                if (det < 1e-18) return null;
                float m0 = (float)((bb * ar - ab * br) / det), m1 = (float)((aa * br - ab * ar) / det);
                if (float.IsNaN(m0) || float.IsNaN(m1) || Mathf.Abs(m0) > 50f || Mathf.Abs(m1) > 50f) return null;
                return new AnimationCurve(new Keyframe(0f, 0f, 0f, m0), new Keyframe(1f, 1f, m1, 0f));
            }

            /// <summary>The thinned track's value at frame f: kept[k] &lt;= f &lt;= kept[k + 1].</summary>
            public void Segment(int f, out int i, out int j)
            {
                int lo = 0, hi = Kept.Count - 1;
                while (hi - lo > 1)
                {
                    int mid = (lo + hi) / 2;
                    if (Kept[mid] <= f) lo = mid;
                    else hi = mid;
                }
                i = Kept[lo];
                j = Kept[hi];
            }

            /// <summary>Keep the frames this track needs: candidates are the aligned and the put-back frames.</summary>
            public void Thin(List<int> aligned, int n)
            {
                var set = new HashSet<int>(aligned);
                set.UnionWith(Req);
                set.Add(0);
                set.Add(n);
                var cand = new List<int>(set);
                cand.Sort();
                var kept = new List<int> { cand[0] };
                int i = 0;
                while (i < cand.Count - 1)
                {
                    int best = i + 1, misses = 0;
                    bool fitted = false;
                    for (int j = i + 1; j < cand.Count; j++)
                    {
                        if (cand[j] - cand[i] > 1)
                        {
                            if (Fit(cand[i], cand[j]) == null)
                            {
                                if (++misses > Lookahead) break;
                            }
                            else
                            {
                                best = j;
                                fitted = true;
                                misses = 0;
                            }
                        }
                        if (cand[j] == n || Req.Contains(cand[j])) break;
                    }
                    // not even the next candidate fits (a put-back frame between two aligned ones): keep every frame up to it
                    if (!fitted)
                        for (int f = cand[i] + 1; f < cand[best]; f++) kept.Add(f);
                    kept.Add(cand[best]);
                    i = best;
                }
                Kept = kept;
            }
        }

        /// <summary>Frames where the whole body gets a key, 0 and n included.</summary>
        private static List<int> Align(List<Track> tracks, int n)
        {
            var result = new List<int> { 0 };
            int i = 0;
            while (i < n)
            {
                int best = i + 1, misses = 0;
                for (int j = i + 2; j <= n && misses <= Lookahead; j++)
                {
                    bool all = true;
                    foreach (var tr in tracks)
                        if (tr.Fit(i, j) == null) { all = false; break; }
                    if (all)
                    {
                        best = j;
                        misses = 0;
                    }
                    else misses++;
                }
                result.Add(best);
                i = best;
            }
            return result;
        }

        private static bool Same(List<int> a, List<int> b)
        {
            if (a.Count != b.Count) return false;
            for (int i = 0; i < a.Count; i++)
                if (a[i] != b[i]) return false;
            return true;
        }

        /// <summary>
        /// Thin one gap. times / fk / rootPos hold every frame of it, both end keys included (n + 1
        /// entries); fk[f] has the same bones in every frame. Returns the keys to write, the ends included.
        /// </summary>
        public static List<ThinKey> Run(Retargeter rt, float[] times, Dictionary<string, Vector3>[] fk, Vector3[] rootPos, int level, ThinInfo info)
        {
            float scale = LevelScale[ClampLevel(level)];
            int n = times.Length - 1;
            var rig = rt.Rig;
            var tracks = new List<Track>();
            var byBone = new Dictionary<string, Track>();
            foreach (string bone in fk[0].Keys)
            {
                var tr = new Track { Bone = bone, Q = new Quaternion[n + 1], Tol = AngleTolerance * scale };
                for (int f = 0; f <= n; f++) tr.Q[f] = Quaternion.Euler(fk[f][bone]);
                tracks.Add(tr);
                byBone[bone] = tr;
            }
            var root = new Track { P = rootPos, Tol = MoveTolerance * scale / rt.Scale };
            tracks.Add(root);

            var aligned = Align(tracks, n);
            foreach (var tr in tracks) tr.Thin(aligned, n);

            // The whole skeleton, in the rig's own units; the object's position counts in the same units.
            var watch = new List<int>();
            var above = new List<List<Track>>();   // per watched bone: the tracks that move it
            foreach (string name in Watch)
            {
                int w;
                if (!rig.Index.TryGetValue(name, out w)) continue;
                var list = new List<Track> { root };
                for (int b = w; b >= 0; b = rig.Parent[b])
                {
                    Track tr;
                    if (byBone.TryGetValue(rig.Name[b], out tr)) list.Add(tr);
                }
                watch.Add(w);
                above.Add(list);
            }
            float worldTol = WorldTolerance * scale / (rt.Scale * rt.ObjectScale);
            var pos = new Vector3[rig.Count];
            var rot = new Quaternion[rig.Count];
            var dense = new Vector3[n + 1][];
            for (int f = 1; f < n; f++)
            {
                rig.ComputeWorld(fk[f], pos, rot);
                dense[f] = new Vector3[watch.Count];
                for (int k = 0; k < watch.Count; k++) dense[f][k] = pos[watch[k]];
            }

            float worst = 0f;
            for (int round = 1; watch.Count > 0; round++)
            {
                worst = 0f;
                var bad = new List<int[]>();
                var pose = new Dictionary<string, Vector3>();
                for (int f = 1; f < n; f++)
                {
                    int i, j;
                    pose.Clear();
                    foreach (var tr in tracks)
                    {
                        if (tr.Q == null) continue;
                        tr.Segment(f, out i, out j);
                        pose[tr.Bone] = f == i || f == j ? fk[f][tr.Bone] : Retargeter.Euler(tr.RotAt(f, tr.Fit(i, j), i, j));
                    }
                    root.Segment(f, out i, out j);
                    float moved = f == i || f == j ? 0f : Vector3.Distance(root.PosAt(f, root.Fit(i, j), i, j), rootPos[f]) / rt.ObjectScale;
                    rig.ComputeWorld(pose, pos, rot);
                    for (int k = 0; k < watch.Count; k++)
                    {
                        float d = Vector3.Distance(pos[watch[k]], dense[f][k]) + moved;
                        worst = Mathf.Max(worst, d);
                        if (d > worldTol) bad.Add(new[] { f, k });
                    }
                }
                if (bad.Count == 0) break;

                var before = new List<List<int>>();
                foreach (var tr in tracks) before.Add(tr.Kept);
                foreach (var b in bad)
                {
                    int f = b[0];
                    foreach (var tr in above[b[1]])
                    {
                        int p, q;
                        tr.Segment(f, out p, out q);
                        if (f == p || f == q || q - p < 2) continue;
                        // a track that is exact over this span cannot be what drifts (a bone that does not move)
                        var c = tr.Fit(p, q);
                        bool exact = true;
                        for (int x = p + 1; x < q && exact; x++)
                            exact = tr.Q != null ? Angle(tr.RotAt(x, c, p, q), tr.Q[x]) < 0.01f : Vector3.Distance(tr.PosAt(x, c, p, q), tr.P[x]) < 1e-5f;
                        if (exact) continue;
                        if (round > MaxRounds)
                        {
                            for (int x = p + 1; x < q; x++) tr.Req.Add(x);   // does not settle: back to every frame here
                            continue;
                        }
                        int a1 = 0, a2 = n;
                        foreach (int x in aligned)
                        {
                            if (x <= f) a1 = x;
                            if (x >= f) { a2 = x; break; }
                        }
                        if (p < a1 || q > a2)
                        {
                            // thinned further than the aligned frames: back to those first
                            if (a1 > p && a1 < q) tr.Req.Add(a1);
                            if (a2 > p && a2 < q) tr.Req.Add(a2);
                        }
                        else tr.Req.Add(f);
                    }
                }
                bool changed = false;
                for (int t = 0; t < tracks.Count; t++)
                {
                    tracks[t].Thin(aligned, n);
                    changed |= !Same(before[t], tracks[t].Kept);
                }
                if (!changed) break;   // nothing left to put back
            }

            var keys = new List<ThinKey>();
            foreach (var tr in tracks)
            {
                for (int k = 0; k < tr.Kept.Count; k++)
                {
                    int f = tr.Kept[k];
                    AnimationCurve curve = null;
                    if (k + 1 < tr.Kept.Count) curve = new AnimationCurve(tr.Fit(f, tr.Kept[k + 1]).keys);
                    keys.Add(new ThinKey { Bone = tr.Bone, T = times[f], Value = tr.Q != null ? (object)tr.Q[f] : tr.P[f], Curve = curve });
                }
            }
            info.Before += tracks.Count * (n + 1);
            info.After += keys.Count;
            info.WorldMax = Mathf.Max(info.WorldMax, worst * rt.Scale * rt.ObjectScale);
            return keys;
        }
    }
}
