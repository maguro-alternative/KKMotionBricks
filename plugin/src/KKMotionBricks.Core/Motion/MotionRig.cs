using System;
using System.Collections.Generic;
using System.IO;
using System.Reflection;
using System.Text;
using Newtonsoft.Json.Linq;
using UnityEngine;

namespace KKMotionBricks.Motion
{
    // The neutral KK rig: the game's own body bone prefab (chara/oo_base.unity3d, p_cf_body_bone), cut down to
    // the Studio FK bones and their ancestors, with its forward kinematics.
    // The retargeter works on this rig, not on the live character's
    // transforms, so body-shape sliders and the current pose do not change how a motion is read or written.
    // Nothing of the rig ships with the plugin: it is read from the game's files on first use (main thread).
    internal class KkRig
    {
        private const string Bundle = "chara/oo_base.unity3d";
        private const string Prefab = "p_cf_body_bone";
        private const string MaleOnly = "cm_J_dan";

        public readonly string[] Name;
        public readonly int[] Parent;
        public readonly bool[] IsFk;
        public readonly Vector3[] RestEuler;
        public readonly Dictionary<string, int> Index = new Dictionary<string, int>();
        public readonly Vector3[] RestPosition;
        public readonly Quaternion[] RestRotation;

        private readonly Vector3[] _localPos;
        private readonly Vector3[] _localScale;
        private readonly Quaternion[] _restLocal;

        private static readonly Dictionary<string, KkRig> Cache = new Dictionary<string, KkRig>();

        public static KkRig For(string sex)
        {
            lock (Cache)
            {
                KkRig rig;
                if (!Cache.TryGetValue(sex, out rig)) Cache[sex] = rig = new KkRig(sex);
                return rig;
            }
        }

        private KkRig(string sex)
        {
            // Not cloned: the prefab's transforms are only read. The reference this takes on the bundle is never
            // given back, which keeps the base body bundle loaded; Studio holds it for every character anyway.
            var prefab = CommonLib.LoadAsset<GameObject>(Bundle, Prefab);
            if (prefab == null) throw new Exception("skeleton: the game's " + Bundle + " has no " + Prefab);

            // Studio's FK bone table; the male-only bones are not FK bones of a female character.
            var fkNames = new Dictionary<string, bool>();
            foreach (var info in Singleton<global::Studio.Info>.Instance.dicBoneInfo.Values)
            {
                if (info == null || string.IsNullOrEmpty(info.bone)) continue;
                if (sex != "male" && info.bone.StartsWith(MaleOnly, StringComparison.Ordinal)) continue;
                fkNames[info.bone] = true;
            }
            if (fkNames.Count == 0) throw new Exception("skeleton: Studio's FK bone table is empty");

            // Depth-first in child order, so every bone comes after its parent.
            var nodes = new List<Transform>();
            var parents = new List<int>();
            Walk(prefab.transform, -1, nodes, parents);

            // Keep the FK bones and every ancestor, so local transforms still compose.
            var keep = new bool[nodes.Count];
            for (int i = 0; i < nodes.Count; i++)
            {
                if (!fkNames.ContainsKey(nodes[i].name)) continue;
                for (int cur = i; cur >= 0 && !keep[cur]; cur = parents[cur]) keep[cur] = true;
            }
            var newIndex = new int[nodes.Count];
            int n = 0;
            for (int i = 0; i < nodes.Count; i++) newIndex[i] = keep[i] ? n++ : -1;
            if (n == 0) throw new Exception("skeleton: " + Prefab + " has none of Studio's FK bones");

            Name = new string[n];
            Parent = new int[n];
            IsFk = new bool[n];
            RestEuler = new Vector3[n];
            _localPos = new Vector3[n];
            _localScale = new Vector3[n];
            _restLocal = new Quaternion[n];
            for (int i = 0; i < nodes.Count; i++)
            {
                int k = newIndex[i];
                if (k < 0) continue;
                var t = nodes[i];
                Name[k] = t.name;
                Parent[k] = parents[i] < 0 ? -1 : newIndex[parents[i]];
                Index[t.name] = k;
                IsFk[k] = fkNames.ContainsKey(t.name);
                _localPos[k] = t.localPosition;
                RestEuler[k] = t.localEulerAngles;
                _localScale[k] = t.localScale;
                _restLocal[k] = t.localRotation;
            }
            RestPosition = new Vector3[n];
            RestRotation = new Quaternion[n];
            ComputeWorld(new Dictionary<string, Vector3>(), RestPosition, RestRotation);
            int fkCount = 0;
            foreach (bool f in IsFk) if (f) fkCount++;
            KKMotionBricksPlugin.Log.LogInfo("Rig (" + sex + "): " + n + " bones, " + fkCount + " of them FK, read from " + Prefab + " (" + nodes.Count + " nodes)");
        }

        private static void Walk(Transform t, int parent, List<Transform> nodes, List<int> parents)
        {
            int self = nodes.Count;
            nodes.Add(t);
            parents.Add(parent);
            for (int i = 0; i < t.childCount; i++) Walk(t.GetChild(i), self, nodes, parents);
        }

        public int Count { get { return Name.Length; } }

        public int Need(string name)
        {
            int i;
            if (!Index.TryGetValue(name, out i)) throw new Exception("retarget: skeleton has no bone " + name);
            return i;
        }

        /// <summary>Local rotation of bone i for the FK pose: its FK value, else the rest value.</summary>
        public Quaternion LocalOf(int i, Dictionary<string, Vector3> fk)
        {
            Vector3 e;
            return fk.TryGetValue(Name[i], out e) ? Quaternion.Euler(e) : _restLocal[i];
        }

        /// <summary>World transforms in character-local space; bones absent from fk rest.</summary>
        public void ComputeWorld(Dictionary<string, Vector3> fk, Vector3[] position, Quaternion[] rotation)
        {
            int n = Name.Length;
            var scale = new Vector3[n];
            for (int i = 0; i < n; i++)
            {
                var local = LocalOf(i, fk);
                int p = Parent[i];
                if (p < 0)
                {
                    position[i] = _localPos[i];
                    rotation[i] = local;
                    scale[i] = _localScale[i];
                    continue;
                }
                position[i] = rotation[p] * Vector3.Scale(_localPos[i], scale[p]) + position[p];
                rotation[i] = rotation[p] * local;
                scale[i] = Vector3.Scale(scale[p], _localScale[i]);
            }
        }

    }

    // The SOMA 30-joint skeleton MotionBricks exchanges motion in (data/somaskel30.json, embedded).
    internal static class Soma
    {
        public static readonly string[] Names;
        public static readonly int[] Parents;
        public static readonly Vector3[] Neutral;
        public static readonly int Count;

        static Soma()
        {
            var file = MotionResources.Json("somaskel30.json");
            var names = (JArray)file["names"];
            Count = names.Count;
            Names = new string[Count];
            Parents = new int[Count];
            Neutral = new Vector3[Count];
            for (int j = 0; j < Count; j++)
            {
                Names[j] = (string)names[j];
                Parents[j] = (int)file["parents"][j];
                var p = file["neutral_joints"][j];
                Neutral[j] = new Vector3((float)p[0], (float)p[1], (float)p[2]);
            }
        }

        public static int Joint(string name)
        {
            int i = Array.IndexOf(Names, name);
            if (i < 0) throw new Exception("soma: unknown joint " + name);
            return i;
        }
    }

    internal static class MotionResources
    {
        public static JObject Json(string name)
        {
            using (var stream = Assembly.GetExecutingAssembly().GetManifestResourceStream("KKMotionBricks.Motion." + name))
            {
                if (stream == null) throw new Exception("this plugin build has no " + name + " (motion tools unavailable)");
                using (var reader = new StreamReader(stream, Encoding.UTF8)) return JObject.Parse(reader.ReadToEnd());
            }
        }
    }
}
