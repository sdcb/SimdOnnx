using System.Diagnostics;
using Sdcb.SimdOnnx.Engine;

namespace Sdcb.SimdOnnx.Kernels;

/// <summary>
/// Intra-op parallelism. Kernels read <see cref="Threads"/> / <see cref="Options"/> on the calling
/// thread, so a session can run with its own thread budget (<see cref="Use"/>) while other sessions
/// run concurrently with theirs. Default: SIMDONNX_THREADS (legacy GCDRNET_THREADS) or the
/// processor count.
/// </summary>
internal static class Par
{
    internal static readonly int DefaultThreads = InitThreads();
    private static readonly ParallelOptions?[] s_options = new ParallelOptions?[257];
    [ThreadStatic] private static int t_threads;
    private static int s_scopes;
    private static long s_lastShared = long.MinValue / 2;

    /// <summary>How long after the last moment two runs overlapped the process still counts as shared (100 ms).</summary>
    private static readonly long SharedHoldTicks = Stopwatch.Frequency / 10;

    private static int InitThreads() =>
        int.TryParse(Env.Flag("THREADS"), out int t) && t > 0 ? t : Environment.ProcessorCount;

    /// <summary>Thread budget of the current (calling) thread's run.</summary>
    internal static int Threads => t_threads > 0 ? t_threads : DefaultThreads;

    /// <summary>Budget scopes alive in the process: the session runs in progress (each <see cref="Use"/>s its budget),
    /// <see cref="ForkJoin"/>'s estimate of how many callers share the machine.</summary>
    internal static int ActiveScopes => Volatile.Read(ref s_scopes);

    /// <summary>
    /// More than one run is in progress, or was within the last 100 ms: the process serves concurrent callers.
    /// <see cref="For"/> then uses Parallel.For, whose thread-pool replicas join a call only when a pool thread is free,
    /// so concurrent callers share the cores; <see cref="ForkJoin"/> teams would post (and wake) a fixed set of helpers
    /// per call. Measured on a 5800X, tablecls at 2 / 4 concurrent callers: base 800-830 / 1306-1344 calls/s,
    /// Parallel.For 800-826 / 1249-1350, fork-join teams 765-800 / 1082-1305, and switching per call on the
    /// instantaneous count (teams in the gaps, spinning into the other caller's run) 727-757 / 1121-1301.
    /// </summary>
    internal static bool Shared => Volatile.Read(ref s_scopes) > 1
        || Stopwatch.GetTimestamp() - Volatile.Read(ref s_lastShared) < SharedHoldTicks;

    internal static ParallelOptions Options
    {
        get
        {
            int t = Math.Min(Threads, 256);
            return s_options[t] ??= new ParallelOptions { MaxDegreeOfParallelism = t };
        }
    }

    /// <summary>Sets the calling thread's budget until the returned scope is disposed (0 = default).</summary>
    internal static Scope Use(int threads)
    {
        int prev = t_threads;
        t_threads = threads;
        if (Interlocked.Increment(ref s_scopes) > 1) Volatile.Write(ref s_lastShared, Stopwatch.GetTimestamp());
        return new Scope(prev);
    }

    /// <summary>
    /// body(from..to-1) on up to <see cref="Threads"/> threads; a budget of one (or a single index) runs inline.
    /// Top-level calls of a lone caller run on a <see cref="ForkJoin"/> team (dedicated workers that spin briefly
    /// between calls, indices handed out on demand); concurrent callers (<see cref="Shared"/>), calls nested in a
    /// body and SIMDONNX_FORKJOIN=0 use Parallel.For.
    /// </summary>
    internal static void For(int from, int to, Action<int> body)
    {
        if (to - from <= 1 || Threads <= 1)
        {
            for (int i = from; i < to; i++) body(i);
            return;
        }
        if (ForkJoin.Enabled && !ForkJoin.InJob && !Shared)
        {
            ForkJoin.Run(from, to, Math.Min(Threads, Math.Min(to - from, 256)), body);
            return;
        }
        Parallel.For(from, to, Options, body);
    }

    internal readonly struct Scope(int prev) : IDisposable
    {
        public void Dispose()
        {
            t_threads = prev;
            if (Interlocked.Decrement(ref s_scopes) > 0) Volatile.Write(ref s_lastShared, Stopwatch.GetTimestamp());
        }
    }
}

/// <summary>
/// Fork-join teams behind <see cref="Par.For"/>. Parallel.For hands a call's replicas to thread-pool
/// workers that may start late (sleeping, or busy elsewhere); with the one-task-per-thread grids of the
/// conv / GEMM kernels a late or SMT-shared worker's task then runs after another thread's, up to doubling
/// the call (measured: 16-task 1x1 conv on a 5800X, 3.6 ms instead of 2.7 ms). A team keeps its own
/// workers: after a call they spin for <see cref="SpinTicks"/> (SIMDONNX_SPIN_US, default 200 µs) waiting
/// for the next one, then block on a semaphore, and exit after <see cref="IdleExitMs"/> without work. A call
/// leases a team (one per concurrent caller, so sessions running in parallel do not share workers), posts the
/// job to its helpers, works on it itself, and returns once every index has run. Indices are claimed in chunks
/// of about an eighth of a participant's share (one index for task grids), so a worker that starts late just
/// takes fewer. Order of execution never matters to the callers (each index writes its own output), so results
/// do not depend on the scheduling.
/// <para>
/// Concurrent callers: teams serve a lone caller only — while runs overlap (<see cref="Par.Shared"/>) <see cref="Par.For"/>
/// takes Parallel.For and workers do not spin, so they cost the other callers nothing and, idle, exit after
/// <see cref="IdleExitMs"/> (a server with many callers keeps no team threads). Jobs in flight that did not come
/// from a session run still share <see cref="Environment.ProcessorCount"/>: each gets at most ProcessorCount / jobs
/// participants, down to running inline on its caller.
/// </para>
/// </summary>
internal static class ForkJoin
{
    internal static readonly bool Enabled = InitEnabled();
    internal static readonly long SpinTicks =
        (long)((int.TryParse(Env.Flag("SPIN_US"), out int us) && us >= 0 ? us : 200) * (Stopwatch.Frequency / 1e6));

    /// <summary>A sleeping worker without work for this long exits (a later call starts a new one).</summary>
    internal const int IdleExitMs = 3000;

    private static readonly int s_cpus = Math.Max(1, Environment.ProcessorCount);
    [ThreadStatic] private static bool t_inJob;
    private static readonly System.Collections.Concurrent.ConcurrentStack<Team> s_teams = new();
    private static int s_jobs, s_working, s_spinning, s_live;

    internal static bool InJob => t_inJob;

    /// <summary>Worker threads alive (tests, diagnostics).</summary>
    internal static int LiveWorkers => Volatile.Read(ref s_live);

    private static bool InitEnabled()
    {
        if (Env.Flag("FORKJOIN") == "0") return false;
#if NET5_0_OR_GREATER
        if (OperatingSystem.IsBrowser() || OperatingSystem.IsWasi()) return false;
#endif
        return true;
    }

    /// <summary>Concurrent callers sharing the processors: session runs in progress, or jobs in flight if more.</summary>
    private static int Callers() => Math.Max(1, Math.Max(Par.ActiveScopes, Volatile.Read(ref s_jobs)));

    internal static void Run(int from, int to, int threads, Action<int> body)
    {
        Interlocked.Increment(ref s_jobs);
        try
        {
            int share = Math.Max(1, s_cpus / Callers());
            int helpers = Math.Min(threads, share) - 1;
            var job = new Job(body, from, to, helpers + 1);
            if (helpers <= 0)
            {
                job.Work();   // oversubscribed: inline (same chunked claiming, same exception wrapping)
                job.Wait();
                return;
            }
            if (!s_teams.TryPop(out Team? team)) team = new Team();
            try
            {
                team.Run(job, helpers);
            }
            finally
            {
                s_teams.Push(team);
            }
        }
        finally
        {
            Interlocked.Decrement(ref s_jobs);
        }
    }

    private sealed class Job(Action<int> body, int from, int to, int threads)
    {
        private readonly Action<int> _body = body;
        private readonly int _to = to, _chunk = Math.Max(1, (to - from) / (threads * 8));
        private int _next = from, _left = to - from;
        private Exception? _error;

        public bool Done => Volatile.Read(ref _left) == 0;

        /// <summary>Claims and runs chunks until none are left.</summary>
        public void Work()
        {
            bool outer = t_inJob;
            t_inJob = true;
            try
            {
                while (true)
                {
                    int i = Interlocked.Add(ref _next, _chunk) - _chunk;
                    if (i >= _to) return;
                    int e = Math.Min(_to, i + _chunk);
                    try
                    {
                        if (_error == null)
                            for (int j = i; j < e; j++) _body(j);
                    }
                    catch (Exception ex)
                    {
                        Interlocked.CompareExchange(ref _error, ex, null);
                    }
                    finally
                    {
                        Interlocked.Add(ref _left, -(e - i));
                    }
                }
            }
            finally
            {
                t_inJob = outer;
            }
        }

        public void Wait()
        {
            for (int spins = 0; !Done; spins++)
            {
                if (spins < 4096) Thread.SpinWait(16);
                else Thread.Yield();
            }
            if (_error != null) throw new AggregateException(_error);
        }
    }

    private sealed class Team
    {
        private Worker[] _workers = [];

        /// <summary>Only the caller that leased the team touches its worker list.</summary>
        public void Run(Job job, int helpers)
        {
            if (_workers.Length < helpers) Grow(helpers);
            for (int i = 0; i < helpers; i++)
                if (!_workers[i].Post(job))
                {
                    // that worker exited after idling: replace it
                    _workers[i] = new Worker();
                    _workers[i].Post(job);
                }
            job.Work();
            job.Wait();
        }

        private void Grow(int n)
        {
            var w = new Worker[n];
            Array.Copy(_workers, w, _workers.Length);
            for (int i = _workers.Length; i < n; i++) w[i] = new Worker();
            _workers = w;
        }
    }

    private sealed class Worker
    {
        private const int Awake = 0, Sleeping = 1, Exited = 2;
        private Job? _job;
        private int _state;
        private readonly SemaphoreSlim _wake = new(0);

        public Worker()
        {
            Interlocked.Increment(ref s_live);
            new Thread(Loop) { IsBackground = true, Name = "SimdOnnx worker" }.Start();
        }

        /// <summary>Hands the job to this worker; false = it has exited (the caller replaces it).</summary>
        public bool Post(Job job)
        {
            // full fence between publishing the job and reading the state (pairs with Loop)
            Interlocked.Exchange(ref _job, job);
            while (true)
            {
                int st = Volatile.Read(ref _state);
                if (st == Exited) return false;
                if (st == Awake) return true;
                if (Interlocked.CompareExchange(ref _state, Awake, Sleeping) == Sleeping)
                {
                    _wake.Release();
                    return true;
                }
            }
        }

        /// <summary>Spinning is worth it only for a lone caller, and while it takes no processor its helpers need. With
        /// several callers a spinning worker sits on the SMT sibling of another caller's busy thread and slows it:
        /// tablecls at 2 / 4 concurrent callers measured 780 / 1160 calls/s spinning, 830 / 1290 sleeping at once
        /// (Parallel.For: 850 / 1350).</summary>
        private static bool MaySpin() =>
            !Par.Shared && Callers() == 1 && Volatile.Read(ref s_spinning) + Volatile.Read(ref s_working) < s_cpus;

        private void Loop()
        {
            try
            {
                while (true)
                {
                    Job? j = Interlocked.Exchange(ref _job, null);
                    if (j != null)
                    {
                        // a job posted after its caller finished (this worker woke late) has nothing left to claim
                        Interlocked.Increment(ref s_working);
                        j.Work();
                        Interlocked.Decrement(ref s_working);
                    }
                    if (Volatile.Read(ref _job) == null)
                    {
                        Interlocked.Increment(ref s_spinning);
                        long t0 = Stopwatch.GetTimestamp();
                        while (Volatile.Read(ref _job) == null && Stopwatch.GetTimestamp() - t0 < SpinTicks && MaySpin())
                            Thread.SpinWait(32);
                        Interlocked.Decrement(ref s_spinning);
                    }
                    if (Volatile.Read(ref _job) != null) continue;
                    Interlocked.Exchange(ref _state, Sleeping);
                    if (Volatile.Read(ref _job) != null)
                    {
                        // a post raced the flag: take the job without sleeping (or consume the poster's release)
                        if (Interlocked.CompareExchange(ref _state, Awake, Sleeping) != Sleeping) _wake.Wait();
                        continue;
                    }
                    if (_wake.Wait(IdleExitMs)) continue;   // the poster set Awake and released
                    if (Interlocked.CompareExchange(ref _state, Exited, Sleeping) == Sleeping) return;
                    _wake.Wait();   // a post won the race: its release is coming
                }
            }
            finally
            {
                Interlocked.Decrement(ref s_live);
            }
        }
    }
}
