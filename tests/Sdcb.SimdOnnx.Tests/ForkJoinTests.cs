using Sdcb.SimdOnnx.Kernels;

namespace Sdcb.SimdOnnx.Tests;

/// <summary><see cref="ForkJoin"/>: every index runs exactly once, body exceptions reach the caller, nested and
/// concurrent calls (several sessions at once) work.</summary>
public class ForkJoinTests
{
    [Theory]
    [InlineData(2, 2)]
    [InlineData(5, 3)]
    [InlineData(1000, 8)]
    [InlineData(100_003, 16)]
    public void RunsEveryIndexOnce(int n, int threads)
    {
        int[] hits = new int[n];
        using (Par.Use(threads))
            Par.For(0, n, i => Interlocked.Increment(ref hits[i]));
        Assert.All(hits, h => Assert.Equal(1, h));
    }

    [Fact]
    public void BodyException_ReachesCaller()
    {
        using (Par.Use(4))
        {
            var e = Assert.Throws<AggregateException>(() => Par.For(0, 64, i => { if (i == 37) throw new InvalidOperationException("x"); }));
            Assert.IsType<InvalidOperationException>(e.InnerException);
            // the team is usable afterwards
            int sum = 0;
            Par.For(0, 64, i => Interlocked.Add(ref sum, i));
            Assert.Equal(63 * 64 / 2, sum);
        }
    }

    [Fact]
    public void NestedAndConcurrentCalls()
    {
        const int Callers = 6, N = 40, Inner = 50;
        long[] totals = new long[Callers];
        var ts = new Thread[Callers];
        for (int c = 0; c < Callers; c++)
        {
            int cc = c;
            ts[c] = new Thread(() =>
            {
                using (Par.Use(4))
                    for (int rep = 0; rep < 20; rep++)
                        Par.For(0, N, i => Par.For(0, Inner, j => Interlocked.Add(ref totals[cc], i * Inner + j + 1)));
            });
            ts[c].Start();
        }
        foreach (Thread t in ts) t.Join();
        long want = 20L * (N * Inner) * (N * Inner + 1) / 2;
        Assert.All(totals, t => Assert.Equal(want, t));
    }
}
