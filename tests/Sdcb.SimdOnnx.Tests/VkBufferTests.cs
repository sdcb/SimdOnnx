#if NET10_0_OR_GREATER
using Sdcb.SimdOnnx.Backends.Vulkan;
using Xunit;

namespace Sdcb.SimdOnnx.Tests;

public class VkBufferTests
{
    [SkippableFact]
    public void FailedGrowthInvalidatesOldSessionsAndAllowsRetry()
    {
        Skip.IfNot(VkBackend.TryGetDefault(out _), "no Vulkan device");
        using VkDevice dev = VkDevice.Create();
        using var buffers = new VkSessionBuffers(dev);
        buffers.Ensure(256, 256, 256);
        uint count = dev.MemProps.MemoryTypeCount;
        foreach (var (arena, input, output) in new[] { (512UL, 256UL, 256UL), (512UL, 512UL, 256UL), (512UL, 512UL, 512UL) })
        {
            int generation = buffers.Generation;
            dev.MemProps.MemoryTypeCount = 0; // fail after vkCreateBuffer, without exhausting device memory
            Assert.Throws<PlatformNotSupportedException>(() => buffers.Ensure(arena, input, output));
            Assert.NotEqual(generation, buffers.Generation);
            dev.MemProps.MemoryTypeCount = count;
            buffers.Ensure(arena, input, output);
            Assert.NotEqual(IntPtr.Zero, buffers.Arena!.Memory);
            Assert.NotEqual(IntPtr.Zero, buffers.StageIn!.Memory);
            Assert.NotEqual(IntPtr.Zero, buffers.StageOut!.Memory);
        }
        buffers.StageIn!.Free();
        buffers.StageIn.Unmap();
    }

    [SkippableFact]
    public void SmallBarExhaustionRetriesOnHostMemory()
    {
        Skip.IfNot(Environment.GetEnvironmentVariable("SIMDONNX_TEST_SMALL_BAR") == "1", "opt-in small BAR test");
        using VkDevice dev = VkDevice.Create();
        Skip.If(dev.CoherentDeviceLocal, "requires a separate small BAR");
        const uint flags = VkConst.MemHostVisible | VkConst.MemHostCoherent | VkConst.MemDeviceLocal;
        ulong heap = 0;
        for (int i = 0; i < dev.MemProps.MemoryTypeCount; i++)
        {
            var type = dev.MemProps.TypeAt(i);
            if ((type.PropertyFlags & flags) != flags) continue;
            heap = dev.MemProps.HeapAt((int)type.HeapIndex).Size;
            break;
        }
        Skip.If(heap < (8UL << 20) || heap > (256UL << 20), "requires an 8–256 MiB BAR heap");
        ulong size = (heap / 2) + (1UL << 20);
        using VkBuffer held = dev.NewStorageBuffer(size, hostVisible: true);
        Skip.If((held.Flags & VkConst.MemDeviceLocal) == 0, "no free BAR space");
        using var buffers = new VkSessionBuffers(dev);
        buffers.Ensure(256, 1UL << 20, 256);
        Assert.NotEqual(0u, buffers.StageIn!.Flags & VkConst.MemDeviceLocal);
        buffers.Ensure(256, size, 256);
        Assert.Equal(0u, buffers.StageIn!.Flags & VkConst.MemDeviceLocal);
    }
    #endif
}
