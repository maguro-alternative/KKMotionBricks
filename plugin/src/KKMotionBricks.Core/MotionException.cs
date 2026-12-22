using System;

namespace KKMotionBricks
{
    // A failure the user can act on (FK is off, the server is not running, ...). The panel shows the
    // message as it is, so it is written for the user, in Japanese. Anything else is a bug.
    internal class MotionException : Exception
    {
        public MotionException(string message) : base(message) { }
    }

    /// <summary>Nothing answered at the server's address: it is not running (or still starting).</summary>
    internal class MotionServerDownException : MotionException
    {
        public MotionServerDownException(string message) : base(message) { }
    }

    /// <summary>The user stopped the generation; nothing was written.</summary>
    internal class MotionCanceledException : MotionException
    {
        public MotionCanceledException() : base("中断しました(何も書き込んでいません)") { }
    }
}
