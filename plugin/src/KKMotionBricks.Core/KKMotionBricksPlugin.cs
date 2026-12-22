using BepInEx;
using BepInEx.Configuration;
using BepInEx.Logging;
using UnityEngine;

namespace KKMotionBricks
{
    // AI in-betweening for Studio's Timeline: a port of MMD-AINakawari (github.com/BeamManP/MMD-AINakawari).
    // The models cannot run inside the game (KK is Mono / .NET 3.5), so this plugin only owns the Studio side
    // (the panel, reading and writing Timeline keys) and asks a local Python server for the motion.
    //
    // Timeline is reached by reflection when the panel is used, so there is no hard dependency on it.
    [BepInPlugin(GUID, PluginName, Version)]
    [BepInProcess("CharaStudio")]
    public class KKMotionBricksPlugin : BaseUnityPlugin
    {
        public const string GUID = "KKMotionBricks";
        public const string PluginName = "KKMotionBricks";
        public const string Version = "0.6.0";

        internal static ManualLogSource Log;
        internal static ConfigEntry<string> ServerUrl;
        internal static ConfigEntry<string> ServerStartCommand;
        internal static ConfigEntry<KeyboardShortcut> ToggleKey;
        internal static ConfigEntry<int> ThinLevel;
        internal static ConfigEntry<int> Mode;
        internal static ConfigEntry<string> Prompt;
        internal static ConfigEntry<float> PromptWeight;
        internal static ConfigEntry<float> KeyWeight;
        internal static ConfigEntry<int> Seed;

        private readonly Panel _panel = new Panel();

        private void Awake()
        {
            Log = Logger;
            MainThread.Init();
            ServerUrl = Config.Bind("Server", "Url", Motion.MotiongenClient.DefaultUrl,
                "Address of the local motion generation server (MotionBricks). It must be on this machine.");
            ServerStartCommand = Config.Bind("Server", "StartCommand", "",
                "Full path of the server's start.cmd. Leave it empty when the server folder sits beside the plugin's DLL (as in a release): the panel finds that one itself. With either, the panel offers to start the server when it is not running.");
            ToggleKey = Config.Bind("Panel", "Toggle", new KeyboardShortcut(KeyCode.B, KeyCode.LeftControl, KeyCode.LeftShift),
                "Shows and hides the in-betweening panel.");
            ThinLevel = Config.Bind("Generate", "Thin", Motion.Thinner.DefaultLevel,
                "How far generated keys are thinned out: 0 = a key on every frame, 1 = fine, 2 = normal, 3 = coarse, 4 = very coarse. Set from the panel.");
            Mode = Config.Bind("Generate", "Mode", 0,
                "What the panel generates with: 0 = MotionBricks (fills the gaps between keys), 1 = Kimodo (motion from an English prompt, through the keys). Set from the panel.");
            Prompt = Config.Bind("Generate", "Prompt", "A person moves naturally between poses.",
                "The English prompt for Kimodo. Set from the panel.");
            PromptWeight = Config.Bind("Generate", "PromptWeight", 2f,
                "Kimodo: how strongly the motion follows the prompt, 0.5-10 (2 is the model's default). Set from the panel.");
            KeyWeight = Config.Bind("Generate", "KeyWeight", 2f,
                "Kimodo: how strongly the motion is drawn to the keys, 0.5-10 (2 is the model's default). The keys themselves are always passed through. Set from the panel.");
            Seed = Config.Bind("Generate", "Seed", -1,
                "Kimodo: -1 makes a different motion every time; 0 or more repeats the same motion for the same keys, prompt and settings. Set from the panel.");
            Log.LogInfo(PluginName + " v" + Version + " awake");
        }

        private void Update()
        {
            MainThread.Drain();
            if (ToggleKey.Value.IsDown()) _panel.Visible = !_panel.Visible;
            _panel.Update();
        }

        private void OnGUI()
        {
            _panel.OnGUI();
        }
    }
}
