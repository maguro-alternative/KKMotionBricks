using Studio;

namespace KKMotionBricks
{
    // Main-thread-only helpers for Studio's objects.
    internal static class StudioAccess
    {
        private const int FkBodyIndex = 3;

        /// <summary>The first character among the objects selected in Studio's workspace tree, or null.</summary>
        public static OCIChar SelectedChar()
        {
            var studio = global::Studio.Studio.Instance;
            if (studio == null || studio.treeNodeCtrl == null || studio.dicInfo == null) return null;
            var nodes = studio.treeNodeCtrl.selectNodes;
            if (nodes == null) return null;
            foreach (var node in nodes)
            {
                ObjectCtrlInfo info;
                if (node == null || !studio.dicInfo.TryGetValue(node, out info)) continue;
                var c = info as OCIChar;
                if (c != null) return c;
            }
            return null;
        }

        /// <summary>False once the character was deleted or the scene was replaced.</summary>
        public static bool InScene(OCIChar c)
        {
            var studio = global::Studio.Studio.Instance;
            return c != null && studio != null && studio.dicObjectCtrl != null && studio.dicObjectCtrl.ContainsValue(c);
        }

        public static string SexOf(OCIChar c)
        {
            return c.sex == 0 ? "male" : "female";
        }

        public static string NameOf(OCIChar c)
        {
            try
            {
                var p = c.charInfo.chaFile.parameter;
                return string.IsNullOrEmpty(p.fullname) ? p.lastname + " " + p.firstname : p.fullname;
            }
            catch { return "?"; }
        }

        // Index into FKCtrl.parts / activeFK[] for a bone's group flags. Body-part bones carry
        // (1 << tableGroup) | Body, so the first matching part in FKCtrl.parts order is correct.
        public static int FkGroupIndex(OIBoneInfo.BoneGroup group)
        {
            var parts = FKCtrl.parts;
            for (int i = 0; i < parts.Length; i++)
                if ((group & parts[i]) != 0) return i;
            return FkBodyIndex;
        }

        public static string BoneName(OCIChar.BoneInfo b)
        {
            var t = b.guideObject != null ? b.guideObject.transformTarget : null;
            return t != null ? t.name : "";
        }
    }
}
