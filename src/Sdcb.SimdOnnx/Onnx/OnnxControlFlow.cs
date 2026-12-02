namespace Sdcb.SimdOnnx.Onnx;

/// <summary>
/// Load-time handling of ONNX control flow (see docs/decisions.md, "Loop and If"):
/// <list type="bullet">
/// <item><c>If</c> is inlined: both branches are side-effect free, so their nodes move into the enclosing graph
/// (branch-local names get a unique prefix) and every output becomes <c>Where(cond, then, else)</c>. A branch
/// that only forwards an outer value or a constant (paddle2onnx's <c>while</c> bodies) costs one select.</item>
/// <item><c>Loop</c> bodies stay subgraphs; the compiler compiles them into a body plan
/// (<see cref="Engine.LoopP"/>).</item>
/// </list>
/// </summary>
internal static class OnnxControlFlow
{
    /// <summary>Marks the <c>Where</c> an inlined <c>If</c> output became: the compiler takes the chosen branch as is
    /// under a constant condition and refuses branches of different shapes (a select would broadcast them).</summary>
    public const string IfSelectAttr = "__simdonnx_if_select";

    public static bool IsIfSelect(OnnxNodeData n) => n.OpType == "Where" && n.Attributes.Exists(a => a.Name == IfSelectAttr);

    /// <summary>Inlines every <c>If</c> of <paramref name="g"/> and of the subgraphs below it.</summary>
    public static void InlineIf(OnnxGraphData g)
    {
        for (int i = 0; i < g.Nodes.Count; i++)
        {
            OnnxNodeData n = g.Nodes[i];
            foreach (OnnxAttributeData a in n.Attributes)
            {
                if (a.Graph is { } sg) InlineIf(sg);
                foreach (OnnxGraphData s in a.Graphs) InlineIf(s);
            }
            if (n.OpType != "If" || n.Domain is not ("" or "ai.onnx")) continue;
            OnnxGraphData th = n.Attr("then_branch")?.Graph ?? throw new InvalidDataException($"If '{n.Name}' has no then_branch.");
            OnnxGraphData el = n.Attr("else_branch")?.Graph ?? throw new InvalidDataException($"If '{n.Name}' has no else_branch.");
            if (th.Outputs.Count != n.Outputs.Count || el.Outputs.Count != n.Outputs.Count)
                throw new InvalidDataException($"If '{n.Name}': branch output count differs from the node's.");
            string tag = (n.Name.Length > 0 ? n.Name : n.Outputs[0]) + "/";
            var repl = new List<OnnxNodeData>();
            string[] thOut = Splice(th, tag + "then/", g, repl);
            string[] elOut = Splice(el, tag + "else/", g, repl);
            for (int k = 0; k < n.Outputs.Count; k++)
            {
                if (n.Outputs[k].Length == 0) continue;
                var w = new OnnxNodeData { OpType = "Where", Name = $"{tag}select{k}" };
                w.Attributes.Add(new OnnxAttributeData { Name = IfSelectAttr, Type = 2, Int = 1 });
                w.Inputs.Add(n.Inputs[0]); w.Inputs.Add(thOut[k]); w.Inputs.Add(elOut[k]);
                w.Outputs.Add(n.Outputs[k]);
                repl.Add(w);
            }
            g.Nodes.RemoveAt(i);
            g.Nodes.InsertRange(i, repl);
            i += repl.Count - 1;
        }
    }

    /// <summary>Moves branch <paramref name="b"/>'s initializers and nodes into <paramref name="g"/> (names the
    /// branch defines get <paramref name="prefix"/>); returns the branch outputs' new names.</summary>
    private static string[] Splice(OnnxGraphData b, string prefix, OnnxGraphData g, List<OnnxNodeData> into)
    {
        var local = new HashSet<string>(StringComparer.Ordinal);
        foreach (OnnxTensorData t in b.Initializers) local.Add(t.Name);
        foreach (OnnxNodeData m in b.Nodes) foreach (string o in m.Outputs) if (o.Length > 0) local.Add(o);
        string R(string s) => s.Length > 0 && local.Contains(s) ? prefix + s : s;
        foreach (OnnxTensorData t in b.Initializers)
        {
            OnnxTensorData c = t.Renamed(prefix + t.Name);
            g.Initializers.Add(c);
        }
        foreach (OnnxNodeData m in b.Nodes)
        {
            var c = new OnnxNodeData { OpType = m.OpType, Name = prefix + m.Name, Domain = m.Domain };
            c.Inputs.AddRange(m.Inputs.Select(R));
            c.Outputs.AddRange(m.Outputs.Select(R));
            foreach (OnnxAttributeData a in m.Attributes)
            {
                if (a.Graph is not null || a.Graphs.Count > 0)
                    throw new NotSupportedException($"If branch node '{m.Name}' ({m.OpType}) has a subgraph of its own.");
                c.Attributes.Add(a);
            }
            into.Add(c);
        }
        return b.Outputs.Select(o => R(o.Name)).ToArray();
    }

    /// <summary>Names the subgraphs of <paramref name="g"/>'s nodes read from an enclosing scope (recursively).</summary>
    public static HashSet<string> OuterReads(OnnxGraphData g)
    {
        var reads = new HashSet<string>(StringComparer.Ordinal);
        foreach (OnnxNodeData n in g.Nodes)
            foreach (OnnxAttributeData a in n.Attributes)
            {
                if (a.Graph is { } sg) reads.UnionWith(FreeNames(sg));
                foreach (OnnxGraphData s in a.Graphs) reads.UnionWith(FreeNames(s));
            }
        return reads;
    }

    /// <summary>Names <paramref name="g"/> (and its subgraphs) read without defining them.</summary>
    public static HashSet<string> FreeNames(OnnxGraphData g)
    {
        var defined = new HashSet<string>(StringComparer.Ordinal);
        foreach (OnnxValueInfoData i in g.Inputs) defined.Add(i.Name);
        foreach (OnnxTensorData t in g.Initializers) defined.Add(t.Name);
        foreach (OnnxNodeData n in g.Nodes) foreach (string o in n.Outputs) if (o.Length > 0) defined.Add(o);
        var free = new HashSet<string>(StringComparer.Ordinal);
        foreach (OnnxNodeData n in g.Nodes)
            foreach (string s in n.Inputs)
                if (s.Length > 0 && !defined.Contains(s)) free.Add(s);
        foreach (string s in OuterReads(g))
            if (!defined.Contains(s)) free.Add(s);
        foreach (OnnxValueInfoData o in g.Outputs)
            if (!defined.Contains(o.Name)) free.Add(o.Name);
        return free;
    }
}
