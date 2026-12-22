using System;
using System.Collections;
using System.Collections.Generic;
using System.Reflection;
using Studio;
using UnityEngine;

namespace KKMotionBricks.Motion
{
    /// <summary>One Timeline interpolable (a keyed property of one guide object).</summary>
    internal class TimelineTrack
    {
        public object Interpolable;
        /// <summary>SortedList&lt;float, Keyframe&gt;: enumerates in time order</summary>
        public IDictionary Keys;
        public bool Enabled;
    }

    // Reflection access to the Timeline plugin (Joan6694; KK 1.5.2 / KKS 1.4.2), which this plugin
    // does not reference. Only the stock guide-object tracks are touched: "guideObjectRot" (value =
    // Quaternion.Euler(changeAmount.rot)) and "guideObjectPos" (changeAmount.pos), owner "Timeline",
    // parameter = the GuideObject. Sampling repeats Timeline.Interpolate: the left key's curve maps
    // the 0..1 position between two keys, then SlerpUnclamped / LerpUnclamped; outside the keys the
    // nearest one holds. Keys go straight into Interpolable.keyframes; Timeline.AddKeyframe would
    // rebuild the whole key grid on every call. Main thread only.
    // Error messages are written for the panel.
    internal static class TimelineAccess
    {
        public const string Owner = "Timeline";
        public const string RotId = "guideObjectRot";
        public const string PosId = "guideObjectPos";
        private const float TimeEps = 1e-4f;

        private static bool _probed;
        private static string _problem;
        private static Type _timeline;
        private static FieldInfo _self, _interpolables, _tree, _models, _duration, _playbackTime;
        private static PropertyInfo _isPlaying;
        private static MethodInfo _seek, _addLeaf, _removeInterpolable, _updateView, _updateGrid;
        private static FieldInfo _modelOwner, _modelId, _modelParameter;
        private static FieldInfo _interpOci, _interpKeys, _interpEnabled;
        private static ConstructorInfo _interpCtor, _keyCtor;
        private static FieldInfo _keyValue, _keyCurve;
        // optional: only the panel's "use the selected keys" needs them
        private static MethodInfo _selectedKeyframes;
        private static FieldInfo _keyParent;

        private static void Probe()
        {
            if (_probed) return;
            _probed = true;
            try
            {
                Type interp = null, key = null, model = null;
                foreach (var asm in AppDomain.CurrentDomain.GetAssemblies())
                {
                    Type t;
                    try { t = asm.GetType("Timeline.Timeline", false); }
                    catch { continue; }
                    if (t == null) continue;
                    _timeline = t;
                    interp = asm.GetType("Timeline.Interpolable", false);
                    key = asm.GetType("Timeline.Keyframe", false);
                    model = asm.GetType("Timeline.InterpolableModel", false);
                    break;
                }
                if (_timeline == null) { _problem = "Timeline プラグインが入っていません"; return; }
                if (interp == null || key == null || model == null) { _problem = "この版の Timeline には対応していません(Interpolable / Keyframe が見つかりません)"; return; }

                var all = BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Instance | BindingFlags.Static;
                _self = _timeline.GetField("_self", all);
                _interpolables = _timeline.GetField("_interpolables", all);
                _tree = _timeline.GetField("_interpolablesTree", all);
                _models = _timeline.GetField("_interpolableModelsList", all);
                _duration = _timeline.GetField("_duration", all);
                _playbackTime = _timeline.GetField("_playbackTime", all);
                _isPlaying = _timeline.GetProperty("isPlaying", all);
                _seek = _timeline.GetMethod("Seek", all, null, new[] { typeof(float) }, null);
                _removeInterpolable = _timeline.GetMethod("RemoveInterpolable", all, null, new[] { interp }, null);
                _updateView = _timeline.GetMethod("UpdateInterpolablesView", all, null, Type.EmptyTypes, null);
                _updateGrid = _timeline.GetMethod("UpdateGrid", all, null, Type.EmptyTypes, null);
                if (_tree != null)
                {
                    foreach (var m in _tree.FieldType.GetMethods(all))
                        if (m.Name == "AddLeaf" && m.GetParameters().Length == 2) _addLeaf = m;
                }
                _modelOwner = model.GetField("owner", all);
                _modelId = model.GetField("id", all);
                _modelParameter = model.GetField("parameter", all);
                _interpOci = interp.GetField("oci", all);
                _interpKeys = interp.GetField("keyframes", all);
                _interpEnabled = interp.GetField("enabled", all);
                _interpCtor = interp.GetConstructor(new[] { typeof(ObjectCtrlInfo), typeof(object), model });
                _keyCtor = key.GetConstructor(new[] { typeof(object), interp, typeof(AnimationCurve) });
                _keyValue = key.GetField("value", all);
                _keyCurve = key.GetField("curve", all);
                _selectedKeyframes = _timeline.GetMethod("GetSelectedKeyframes", all, null, Type.EmptyTypes, null);
                _keyParent = key.GetField("parent", all);

                object[] needed =
                {
                    _self, _interpolables, _tree, _models, _duration, _playbackTime, _isPlaying, _seek, _addLeaf, _removeInterpolable,
                    _modelOwner, _modelId, _modelParameter, _interpOci, _interpKeys, _interpEnabled, _interpCtor, _keyCtor, _keyValue, _keyCurve,
                };
                foreach (var m in needed)
                    if (m == null) { _problem = "この版の Timeline には対応していません(必要なメンバーが見つかりません)"; return; }
            }
            catch (Exception ex)
            {
                _problem = "Timeline を調べられませんでした: " + ex.Message;
            }
        }

        /// <summary>Why the motion tools cannot use Timeline, or null.</summary>
        public static string Problem
        {
            get
            {
                Probe();
                if (_problem != null) return _problem;
                return _self.GetValue(null) == null ? "Timeline がまだ準備できていません(スタジオの読み込み中?)" : null;
            }
        }

        private static object Instance
        {
            get
            {
                string p = Problem;
                if (p != null) throw new MotionException(p);
                return _self.GetValue(null);
            }
        }

        // Every entry point takes Instance first: it runs the probe that fills the reflection fields
        // (an expression like _field.GetValue(Instance) would read the field before the probe ran).
        public static float Duration { get { var inst = Instance; return (float)_duration.GetValue(inst); } }
        public static float PlaybackTime { get { var inst = Instance; return (float)_playbackTime.GetValue(inst); } }
        public static bool IsPlaying { get { var inst = Instance; return (bool)_isPlaying.GetValue(null, null); } }

        public static void Pause()
        {
            var i = Instance;
            _isPlaying.SetValue(null, false, null);
        }

        /// <summary>Move the playback cursor and apply every track at that time.</summary>
        public static void Seek(float t)
        {
            var i = Instance;
            // Timeline.Seek does nothing when the cursor is already there, even if keys changed since
            if (Mathf.Abs(PlaybackTime - t) < 1e-6f) _seek.Invoke(null, new object[] { t + 0.001f });
            _seek.Invoke(null, new object[] { t });
        }

        /// <summary>Playback time is (t mod duration): a key at or past the end would never play.</summary>
        public static bool ExtendDuration(float lastKeyTime)
        {
            var inst = Instance;
            if (lastKeyTime < Duration) return false;
            _duration.SetValue(inst, Mathf.Ceil(lastKeyTime + 1f));
            return true;
        }

        public static void SetDuration(float duration)
        {
            var inst = Instance;
            _duration.SetValue(inst, duration);
        }

        /// <summary>Redraw the track list and key grid (UpdateGrid also rewrites the duration field).</summary>
        public static void RefreshUi()
        {
            var inst = Instance;
            try
            {
                if (_updateView != null) _updateView.Invoke(inst, null);
                if (_updateGrid != null) _updateGrid.Invoke(inst, null);
            }
            catch (Exception ex)
            {
                KKMotionBricksPlugin.Log.LogWarning("Timeline UI refresh failed: " + (ex.InnerException ?? ex).Message);
            }
        }

        private static TimelineTrack Wrap(object interp)
        {
            return new TimelineTrack
            {
                Interpolable = interp,
                Keys = (IDictionary)_interpKeys.GetValue(interp),
                Enabled = (bool)_interpEnabled.GetValue(interp),
            };
        }

        /// <summary>The object's guide-object tracks of one kind, by guide object.</summary>
        public static Dictionary<GuideObject, TimelineTrack> Tracks(ObjectCtrlInfo oci, string id)
        {
            var inst = Instance;
            var found = new Dictionary<GuideObject, TimelineTrack>();
            var dict = (IDictionary)_interpolables.GetValue(inst);
            foreach (DictionaryEntry e in dict)
            {
                var interp = e.Value;
                if (interp == null || !ReferenceEquals(_interpOci.GetValue(interp), oci)) continue;
                if ((string)_modelOwner.GetValue(interp) != Owner || (string)_modelId.GetValue(interp) != id) continue;
                var go = _modelParameter.GetValue(interp) as GuideObject;
                if (go != null) found[go] = Wrap(interp);
            }
            return found;
        }

        public static bool IsRegistered(TimelineTrack track)
        {
            var inst = Instance;
            var dict = (IDictionary)_interpolables.GetValue(inst);
            object key = track.Interpolable.GetHashCode();
            return dict.Contains(key) && ReferenceEquals(dict[key], track.Interpolable);
        }

        /// <summary>A new, empty track for the guide object, registered at the top level of Timeline's tree.</summary>
        public static TimelineTrack Create(ObjectCtrlInfo oci, string id, GuideObject go)
        {
            var inst = Instance;
            object model = null;
            foreach (var m in (IList)_models.GetValue(inst))
            {
                if (m != null && (string)_modelOwner.GetValue(m) == Owner && (string)_modelId.GetValue(m) == id) { model = m; break; }
            }
            if (model == null) throw new Exception("Timeline has no '" + id + "' track type");
            var interp = _interpCtor.Invoke(new object[] { oci, go, model });
            var dict = (IDictionary)_interpolables.GetValue(inst);
            object key = interp.GetHashCode();
            if (dict.Contains(key)) return Wrap(dict[key]);
            dict.Add(key, interp);
            try
            {
                _addLeaf.Invoke(_tree.GetValue(inst), new[] { interp, null });
            }
            catch
            {
                dict.Remove(key);
                throw;
            }
            return Wrap(interp);
        }

        public static void Remove(TimelineTrack track)
        {
            var inst = Instance;
            _removeInterpolable.Invoke(inst, new[] { track.Interpolable });
        }

        /// <summary>The track's value at time t as Timeline would show it; null without keys.</summary>
        public static object Sample(TimelineTrack track, float t)
        {
            object left = null, right = null;
            float leftTime = 0f, rightTime = 0f;
            foreach (DictionaryEntry e in track.Keys)
            {
                float time = (float)e.Key;
                if (!(time <= t))
                {
                    right = e.Value;
                    rightTime = time;
                    break;
                }
                left = e.Value;
                leftTime = time;
            }
            if (left == null && right == null) return null;
            if (left == null) return _keyValue.GetValue(right);
            object a = _keyValue.GetValue(left);
            if (right == null) return a;
            object b = _keyValue.GetValue(right);
            float f = ((AnimationCurve)_keyCurve.GetValue(left)).Evaluate((t - leftTime) / (rightTime - leftTime));
            if (a is Quaternion && b is Quaternion) return Quaternion.SlerpUnclamped((Quaternion)a, (Quaternion)b, f);
            if (a is Vector3 && b is Vector3) return Vector3.LerpUnclamped((Vector3)a, (Vector3)b, f);
            return a;
        }

        /// <summary>
        /// Set the track's value at a time. A key already there keeps its curve; a new key copies the
        /// curve of the key before it (Linear without one), like Timeline's own "add keyframe".
        /// </summary>
        public static void SetKey(TimelineTrack track, float time, object value)
        {
            object previous = null;
            foreach (DictionaryEntry e in track.Keys)
            {
                float k = (float)e.Key;
                if (Mathf.Abs(k - time) < TimeEps)
                {
                    _keyValue.SetValue(e.Value, value);
                    return;
                }
                if (k > time) break;
                previous = e.Value;
            }
            var curve = previous != null
                ? new AnimationCurve(((AnimationCurve)_keyCurve.GetValue(previous)).keys)
                : AnimationCurve.Linear(0f, 0f, 1f, 1f);
            track.Keys.Add(time, _keyCtor.Invoke(new[] { value, track.Interpolable, curve }));
        }

        /// <summary>
        /// Times of the keys selected in Timeline's grid that belong to the object, ascending and
        /// unique. Empty when nothing is selected or this Timeline build does not expose the selection.
        /// </summary>
        public static List<float> SelectedKeyTimes(ObjectCtrlInfo oci)
        {
            var inst = Instance;
            var times = new List<float>();
            if (_selectedKeyframes == null || _keyParent == null) return times;
            var selected = _selectedKeyframes.Invoke(null, null) as IEnumerable;
            if (selected == null) return times;
            PropertyInfo keyOf = null, valueOf = null;
            foreach (object pair in selected) // boxed KeyValuePair<float, Keyframe>
            {
                if (keyOf == null)
                {
                    keyOf = pair.GetType().GetProperty("Key");
                    valueOf = pair.GetType().GetProperty("Value");
                    if (keyOf == null || valueOf == null) return times;
                }
                object keyframe = valueOf.GetValue(pair, null);
                object interp = keyframe != null ? _keyParent.GetValue(keyframe) : null;
                if (interp == null || !ReferenceEquals(_interpOci.GetValue(interp), oci)) continue;
                times.Add((float)keyOf.GetValue(pair, null));
            }
            times.Sort();
            var unique = new List<float>();
            foreach (float t in times)
                if (unique.Count == 0 || t - unique[unique.Count - 1] > TimeEps) unique.Add(t);
            return unique;
        }

        /// <summary>
        /// Drop keys from Timeline's selection that are no longer on their track (removed by
        /// RemoveKeysBetween or by an undo); Timeline would keep acting on them otherwise.
        /// </summary>
        public static void PruneSelection()
        {
            var inst = Instance;
            if (_selectedKeyframes == null || _keyParent == null) return;
            var selected = _selectedKeyframes.Invoke(null, null) as IList; // the live List<KeyValuePair<float, Keyframe>>
            if (selected == null || selected.IsReadOnly) return;
            for (int i = selected.Count - 1; i >= 0; i--)
            {
                object pair = selected[i];
                object time = pair.GetType().GetProperty("Key").GetValue(pair, null);
                object keyframe = pair.GetType().GetProperty("Value").GetValue(pair, null);
                object interp = keyframe != null ? _keyParent.GetValue(keyframe) : null;
                var keys = interp != null ? (IDictionary)_interpKeys.GetValue(interp) : null;
                if (keys == null || !keys.Contains(time) || !ReferenceEquals(keys[time], keyframe)) selected.RemoveAt(i);
            }
        }

        /// <summary>Delete the track's keys strictly between two times. Returns how many.</summary>
        public static int RemoveKeysBetween(TimelineTrack track, float t0, float t1)
        {
            var doomed = new List<object>();
            foreach (DictionaryEntry e in track.Keys)
            {
                float k = (float)e.Key;
                if (k > t0 + TimeEps && k < t1 - TimeEps) doomed.Add(e.Key);
            }
            foreach (object k in doomed) track.Keys.Remove(k);
            return doomed.Count;
        }

        /// <summary>
        /// Set the track's value at a time together with the curve that leads to the next key
        /// (null: a key already there keeps its curve, a new one is linear).
        /// </summary>
        public static void SetKey(TimelineTrack track, float time, object value, AnimationCurve curve)
        {
            foreach (DictionaryEntry e in track.Keys)
            {
                float k = (float)e.Key;
                if (Mathf.Abs(k - time) < TimeEps)
                {
                    _keyValue.SetValue(e.Value, value);
                    if (curve != null) _keyCurve.SetValue(e.Value, curve);
                    return;
                }
                if (k > time) break;
            }
            track.Keys.Add(time, _keyCtor.Invoke(new[] { value, track.Interpolable, curve ?? AnimationCurve.Linear(0f, 0f, 1f, 1f) }));
        }

        public static AnimationCurve CurveOf(object keyframe)
        {
            return (AnimationCurve)_keyCurve.GetValue(keyframe);
        }

        public static void SetCurve(object keyframe, AnimationCurve curve)
        {
            _keyCurve.SetValue(keyframe, curve);
        }

        public static object ValueOf(object keyframe)
        {
            return _keyValue.GetValue(keyframe);
        }

        public static void SetValue(object keyframe, object value)
        {
            _keyValue.SetValue(keyframe, value);
        }
    }
}
