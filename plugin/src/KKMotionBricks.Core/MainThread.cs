using System;
using System.Collections.Generic;
using System.Threading;

namespace KKMotionBricks
{
    // Hands work from a worker thread (the blocking call to the motion server) back to Unity's main
    // thread: the worker enqueues, the plugin's Update() drains. net35-safe (no Task / async).
    internal static class MainThread
    {
        private static readonly Queue<Action> _queue = new Queue<Action>();
        private static int _mainThreadId = -1;

        public static void Init()
        {
            _mainThreadId = Thread.CurrentThread.ManagedThreadId;
        }

        public static bool IsMainThread
        {
            get { return Thread.CurrentThread.ManagedThreadId == _mainThreadId; }
        }

        public static void Enqueue(Action action)
        {
            if (action == null) return;
            lock (_queue) _queue.Enqueue(action);
        }

        // Called from the plugin's Update().
        public static void Drain()
        {
            while (true)
            {
                Action action;
                lock (_queue)
                {
                    if (_queue.Count == 0) return;
                    action = _queue.Dequeue();
                }
                try { action(); }
                catch (Exception ex) { KKMotionBricksPlugin.Log.LogError("Main-thread action error: " + ex); }
            }
        }
    }
}
