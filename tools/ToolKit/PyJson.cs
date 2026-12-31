using System.Collections;
using System.Globalization;
using System.Text;

namespace Sdcb.SimdOnnx.Tools;

/// <summary>
/// JSON laid out like Python's <c>json.dumps</c>, so that regenerating a committed golden file shows only real changes.
/// Objects are arrays of (name, value) pairs; values are strings, integers, floats and (nested) arrays.
/// </summary>
public static class PyJson
{
    /// <param name="indent">Spaces per level; null for a single line.</param>
    public static string Dump(object value, int? indent)
    {
        var text = new StringBuilder();
        Write(text, value, indent, 0);
        return text.ToString();
    }

    private static void Write(StringBuilder text, object value, int? indent, int level)
    {
        switch (value)
        {
            case string s:
                if (s.Any(c => c is < ' ' or > '~' or '"' or '\\')) throw new NotSupportedException($"String needs escaping: {s}");
                text.Append('"').Append(s).Append('"');
                break;
            case int or long: text.Append(((IFormattable)value).ToString(null, CultureInfo.InvariantCulture)); break;
            case float f: text.Append(Float(f)); break;
            case double d: text.Append(Float(d)); break;
            case (string, object)[] members:
                Items(text, '{', '}', members, indent, level, m =>
                {
                    text.Append('"').Append(m.Item1).Append("\": ");
                    Write(text, m.Item2, indent, level + 1);
                });
                break;
            case IEnumerable items: Items(text, '[', ']', items.Cast<object>(), indent, level, i => Write(text, i, indent, level + 1)); break;
            default: throw new NotSupportedException(value.GetType().ToString());
        }
    }

    private static void Items<T>(StringBuilder text, char open, char close, IEnumerable<T> items, int? indent, int level, Action<T> write)
    {
        text.Append(open);
        bool any = false;
        foreach (T item in items)
        {
            if (any) text.Append(indent is null ? ", " : ",");
            any = true;
            NewLine(level + 1);
            write(item);
        }
        if (any) NewLine(level);
        text.Append(close);

        void NewLine(int depth)
        {
            if (indent is { } n) text.Append('\n').Append(' ', n * depth);
        }
    }

    /// <summary>Python's <c>repr(float)</c>: shortest round-trip digits, exponent below 1e-4 and from 1e16.</summary>
    public static string Float(double value)
    {
        if (!double.IsFinite(value)) return double.IsNaN(value) ? "NaN" : value > 0 ? "Infinity" : "-Infinity";
        if (value == 0) return double.IsNegative(value) ? "-0.0" : "0.0";
        string[] parts = value.ToString("E16", CultureInfo.InvariantCulture).Split('E');
        int exponent = int.Parse(parts[1], CultureInfo.InvariantCulture);
        // shortest digits, without .NET's own choice of notation
        string digits = value.ToString("R", CultureInfo.InvariantCulture).TrimStart('-').Split('E')[0].Replace(".", "").TrimStart('0').TrimEnd('0');
        // rounding to 17 digits can carry (9.99..9 -> 10.0): take the exponent from the shortest form instead
        string sign = value < 0 ? "-" : "";
        if (double.Parse($"{digits[0]}.{digits[1..]}0E{exponent}", CultureInfo.InvariantCulture) != Math.Abs(value)) exponent--;
        if (exponent is < -4 or >= 16)
            return $"{sign}{digits[0]}{(digits.Length > 1 ? "." + digits[1..] : "")}e{(exponent < 0 ? '-' : '+')}{Math.Abs(exponent):00}";
        if (exponent < 0) return $"{sign}0.{new string('0', -exponent - 1)}{digits}";
        digits = digits.PadRight(exponent + 1, '0');
        return $"{sign}{digits[..(exponent + 1)]}.{(digits.Length > exponent + 1 ? digits[(exponent + 1)..] : "0")}";
    }

    /// <summary>Python's <c>round(value, digits)</c>.</summary>
    public static double Round(double value, int digits) =>
        double.Parse(value.ToString("F" + digits, CultureInfo.InvariantCulture), CultureInfo.InvariantCulture);
}
