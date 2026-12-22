using System;
using System.Collections.Generic;
using UnityEngine;

namespace KKMotionBricks.Motion
{
    /// <summary>One SOMA pose: hips position (metres) and 30 parent-relative rotations.</summary>
    internal class SomaPose
    {
        public Vector3 Hips;
        public Quaternion[] Local;
    }

    /// <summary>What positions a KK character in its scene: FK rotations plus the object's own transform.</summary>
    internal class KkFrame
    {
        /// <summary>FK bone → Unity Euler degrees; bones absent from the map rest</summary>
        public Dictionary<string, Vector3> Fk;
        public Vector3 RootPos;
        public Vector3 RootRot;
    }

    // KK FK pose ⇄ SOMA 30-joint pose. Rotations are matched as world-space deltas from the
    // rest pose, and SOMA differs from Unity by the sign of X only, so this adapter mirrors once
    // (positions flip x, quaternions flip y and z) and everything outside it is plain Unity.
    // Main thread only (Unity math).
    internal class Retargeter
    {
        private static readonly string[][] Mapping =
        {
            new[] { "Hips", "cf_j_waist01" }, new[] { "Spine1", "cf_j_spine01" }, new[] { "Chest", "cf_j_spine02" },
            new[] { "Neck1", "cf_j_neck" }, new[] { "Head", "cf_j_head" },
            new[] { "LeftShoulder", "cf_j_shoulder_L" }, new[] { "LeftArm", "cf_j_arm00_L" },
            new[] { "LeftForeArm", "cf_j_forearm01_L" }, new[] { "LeftHand", "cf_j_hand_L" },
            new[] { "RightShoulder", "cf_j_shoulder_R" }, new[] { "RightArm", "cf_j_arm00_R" },
            new[] { "RightForeArm", "cf_j_forearm01_R" }, new[] { "RightHand", "cf_j_hand_R" },
            new[] { "LeftLeg", "cf_j_thigh00_L" }, new[] { "LeftShin", "cf_j_leg01_L" },
            new[] { "LeftFoot", "cf_j_leg03_L" }, new[] { "LeftToeBase", "cf_j_toes_L" },
            new[] { "RightLeg", "cf_j_thigh00_R" }, new[] { "RightShin", "cf_j_leg01_R" },
            new[] { "RightFoot", "cf_j_leg03_R" }, new[] { "RightToeBase", "cf_j_toes_R" },
        };

        // Bone tip used to measure the rest direction: SOMA joint, SOMA child joint, KK child bone.
        // No clavicles: SOMA's point 20° backward, KK's straight sideways.
        private static readonly string[][] Direction =
        {
            new[] { "LeftArm", "LeftForeArm", "cf_j_forearm01_L" }, new[] { "LeftForeArm", "LeftHand", "cf_j_hand_L" },
            new[] { "LeftHand", "LeftHandMiddleEnd", "cf_j_middle01_L" },
            new[] { "RightArm", "RightForeArm", "cf_j_forearm01_R" }, new[] { "RightForeArm", "RightHand", "cf_j_hand_R" },
            new[] { "RightHand", "RightHandMiddleEnd", "cf_j_middle01_R" },
            new[] { "LeftLeg", "LeftShin", "cf_j_leg01_L" }, new[] { "LeftShin", "LeftFoot", "cf_j_leg03_L" },
            new[] { "LeftFoot", "LeftToeBase", "cf_j_toes_L" },
            new[] { "RightLeg", "RightShin", "cf_j_leg01_R" }, new[] { "RightShin", "RightFoot", "cf_j_leg03_R" },
            new[] { "RightFoot", "RightToeBase", "cf_j_toes_R" },
        };

        private const string Pelvis = "cf_j_waist01";
        private const string Hips = "cf_j_hips";
        private static readonly string[] LegRoots = { "cf_j_thigh00_L", "cf_j_thigh00_R" };

        public readonly KkRig Rig;
        public readonly float ObjectScale;
        /// <summary>metres of SOMA per Unity unit of this character</summary>
        public readonly float Scale;
        /// <summary>KK bones this retargeter writes (FK names)</summary>
        public readonly string[] WrittenBones;

        private readonly int[] _bone;
        private readonly Quaternion[] _c;
        private readonly Quaternion[] _restInv;
        private readonly Vector3 _legMidOffset;
        private readonly int _hipsIndex, _pelvisIndex, _legL, _legR;
        private readonly int _spine1, _spine2, _chest, _neck1, _neck2, _head;

        public Retargeter(KkRig rig, float objectScale)
        {
            Rig = rig;
            ObjectScale = objectScale;
            int J = Soma.Count;
            _hipsIndex = rig.Need(Hips);
            _pelvisIndex = rig.Need(Pelvis);
            if (rig.Parent[_pelvisIndex] != _hipsIndex) throw new Exception("retarget: " + Pelvis + " is not a child of " + Hips);
            _legL = rig.Need(LegRoots[0]);
            _legR = rig.Need(LegRoots[1]);

            _bone = new int[J];
            for (int j = 0; j < J; j++) _bone[j] = -1;
            var written = new List<string> { Hips };
            foreach (var pair in Mapping)
            {
                _bone[Soma.Joint(pair[0])] = rig.Need(pair[1]);
                if (pair[1] != Pelvis) written.Add(pair[1]);
            }
            WrittenBones = written.ToArray();

            _restInv = new Quaternion[rig.Count];
            for (int i = 0; i < rig.Count; i++) _restInv[i] = Quaternion.Inverse(rig.RestRotation[i]);

            _c = new Quaternion[J];
            for (int j = 0; j < J; j++) _c[j] = Quaternion.identity;
            foreach (var d in Direction)
            {
                int j = Soma.Joint(d[0]);
                var dSoma = Soma.Neutral[Soma.Joint(d[1])] - Soma.Neutral[j];
                var dKk = MirrorP(rig.RestPosition[rig.Need(d[2])] - rig.RestPosition[_bone[j]]);
                // feet are matched by heading only: both rigs rest with the sole flat
                if (d[0] == "LeftFoot" || d[0] == "RightFoot")
                {
                    dSoma.y = 0f;
                    dKk.y = 0f;
                }
                _c[j] = Quaternion.FromToRotation(dSoma.normalized, dKk.normalized);
            }

            float somaLeg = ChainLength(Soma.Neutral[Soma.Joint("LeftLeg")], Soma.Neutral[Soma.Joint("LeftShin")], Soma.Neutral[Soma.Joint("LeftFoot")]);
            float kkLeg = ChainLength(rig.RestPosition[_legL], rig.RestPosition[rig.Need("cf_j_leg01_L")], rig.RestPosition[rig.Need("cf_j_leg03_L")]);
            Scale = somaLeg / (kkLeg * objectScale);
            _legMidOffset = (Soma.Neutral[Soma.Joint("LeftLeg")] + Soma.Neutral[Soma.Joint("RightLeg")]) * 0.5f - Soma.Neutral[0];

            _spine1 = Soma.Joint("Spine1");
            _spine2 = Soma.Joint("Spine2");
            _chest = Soma.Joint("Chest");
            _neck1 = Soma.Joint("Neck1");
            _neck2 = Soma.Joint("Neck2");
            _head = Soma.Joint("Head");
        }

        private static float ChainLength(Vector3 a, Vector3 b, Vector3 c)
        {
            return Vector3.Distance(a, b) + Vector3.Distance(b, c);
        }

        private static Vector3 MirrorP(Vector3 v) { return new Vector3(-v.x, v.y, v.z); }
        private static Quaternion MirrorQ(Quaternion q) { return new Quaternion(q.x, -q.y, -q.z, q.w); }

        // Unity 5.6 (KK) has no Quaternion.normalized.
        public static Quaternion Norm(Quaternion q)
        {
            float m = Mathf.Sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
            return m < 1e-12f ? Quaternion.identity : new Quaternion(q.x / m, q.y / m, q.z / m, q.w / m);
        }

        /// <summary>Global rotations and joint positions of a SOMA pose.</summary>
        public static void SomaFk(SomaPose pose, out Quaternion[] G, out Vector3[] P)
        {
            int J = Soma.Count;
            G = new Quaternion[J];
            P = new Vector3[J];
            for (int j = 0; j < J; j++)
            {
                int p = Soma.Parents[j];
                if (p < 0)
                {
                    G[j] = Norm(pose.Local[j]);
                    P[j] = pose.Hips;
                }
                else
                {
                    G[j] = Norm(G[p] * pose.Local[j]);
                    P[j] = G[p] * (Soma.Neutral[j] - Soma.Neutral[p]) + P[p];
                }
            }
        }

        /// <summary>Midpoint of the leg roots in character-local space for the given FK pose.</summary>
        private Vector3 LegMid(Dictionary<string, Vector3> fk)
        {
            var pos = new Vector3[Rig.Count];
            var rot = new Quaternion[Rig.Count];
            Rig.ComputeWorld(fk, pos, rot);
            return (pos[_legL] + pos[_legR]) * 0.5f;
        }

        public SomaPose KkToSoma(KkFrame frame)
        {
            int J = Soma.Count;
            var pos = new Vector3[Rig.Count];
            var rot = new Quaternion[Rig.Count];
            Rig.ComputeWorld(frame.Fk, pos, rot);
            var root = Quaternion.Euler(frame.RootRot);
            var G = new Quaternion[J];
            var set = new bool[J];
            for (int j = 0; j < J; j++)
            {
                int b = _bone[j];
                if (b < 0) continue;
                G[j] = Norm(MirrorQ(root * rot[b] * _restInv[b]) * _c[j]);
                set[j] = true;
            }
            G[_spine2] = Quaternion.Slerp(G[_spine1], G[_chest], 0.5f);
            set[_spine2] = true;
            G[_neck2] = Quaternion.Slerp(G[_neck1], G[_head], 0.5f);
            set[_neck2] = true;
            // jaw, eyes and finger tips follow their parent
            for (int j = 0; j < J; j++)
                if (!set[j]) G[j] = G[Soma.Parents[j]];
            var local = new Quaternion[J];
            for (int j = 0; j < J; j++)
                local[j] = Soma.Parents[j] < 0 ? G[j] : Norm(Quaternion.Inverse(G[Soma.Parents[j]]) * G[j]);
            var legMid = root * ((pos[_legL] + pos[_legR]) * 0.5f * ObjectScale) + frame.RootPos;
            var hips = MirrorP(legMid) * Scale - G[0] * _legMidOffset;
            return new SomaPose { Hips = hips, Local = local };
        }

        /// <summary>
        /// SOMA pose → FK rotations for the mapped bones and the character object position that puts
        /// the hips where the pose says. baseFk / baseRootRot supply what this does not solve: the
        /// object rotation and the FK values of unmapped bones (cf_j_waist01, fingers, ...).
        /// </summary>
        public Dictionary<string, Vector3> SomaToKk(SomaPose pose, Dictionary<string, Vector3> baseFk, Vector3 baseRootRot, out Vector3 rootPos)
        {
            Quaternion[] G;
            Vector3[] P;
            SomaFk(pose, out G, out P);
            var root = Quaternion.Euler(baseRootRot);
            var rootInv = Quaternion.Inverse(root);
            // wanted world rotation (character-local) per KK bone index
            var target = new Dictionary<int, Quaternion>();
            for (int j = 0; j < Soma.Count; j++)
            {
                int b = _bone[j];
                if (b < 0) continue;
                var delta = MirrorQ(G[j] * Quaternion.Inverse(_c[j]));
                target[b] = rootInv * delta * Rig.RestRotation[b];
            }
            var fk = new Dictionary<string, Vector3>();
            var world = new Quaternion[Rig.Count];
            for (int i = 0; i < Rig.Count; i++)
            {
                var pq = Rig.Parent[i] < 0 ? Quaternion.identity : world[Rig.Parent[i]];
                Quaternion local;
                Quaternion wanted;
                if (i == _hipsIndex)
                {
                    // the pelvis keeps its own FK value; cf_j_hips turns so the pelvis lands on SOMA's Hips
                    var hipsWorld = target[_pelvisIndex] * Quaternion.Inverse(Rig.LocalOf(_pelvisIndex, baseFk));
                    local = Quaternion.Inverse(pq) * hipsWorld;
                    fk[Rig.Name[i]] = Euler(local);
                }
                else if (i != _pelvisIndex && target.TryGetValue(i, out wanted))
                {
                    local = Quaternion.Inverse(pq) * wanted;
                    fk[Rig.Name[i]] = Euler(local);
                }
                else
                {
                    local = Rig.LocalOf(i, baseFk);
                }
                world[i] = pq * local;
            }
            var merged = new Dictionary<string, Vector3>(baseFk);
            foreach (var kv in fk) merged[kv.Key] = kv.Value;
            var legMidTarget = MirrorP(pose.Hips + G[0] * _legMidOffset) / Scale;
            var offset = root * (LegMid(merged) * ObjectScale);
            rootPos = legMidTarget - offset;
            return fk;
        }

        /// <summary>Unity Euler degrees wrapped to (-180, 180], like the web app writes them.</summary>
        public static Vector3 Euler(Quaternion q)
        {
            var e = Norm(q).eulerAngles;
            return new Vector3(Wrap(e.x), Wrap(e.y), Wrap(e.z));
        }

        private static float Wrap(float deg)
        {
            if (float.IsNaN(deg) || float.IsInfinity(deg)) return 0f;
            float a = deg % 360f;
            if (a > 180f) a -= 360f;
            else if (a <= -180f) a += 360f;
            return a;
        }
    }
}
