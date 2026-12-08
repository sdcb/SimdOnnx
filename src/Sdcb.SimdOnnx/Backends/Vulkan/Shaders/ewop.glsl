// Binary elementwise op codes (EwOp): 0 add 1 sub 2 mul 3 div 4 min 5 max 6 pow 7 mod (divisor's sign)
// 8 fmod (dividend's sign) 9 eq 10 lt 11 gt 12 le 13 ge 14 and 15 or 16 xor 17 ne.
// Comparisons and logic give 1 / 0 (runtime integers and booleans are carried as floats).

// a / b, exact when the quotient is an integer: drivers may lower the division to a * rcp(b)
// (GLSL allows 2.5 ulp), so -6 / 3 can come out as -1.9999999 and an integer Div's trailing
// Trunc gives -1 (Radeon 880M). The integral candidate is kept when it reproduces a exactly.
float ewdiv(float a, float b)
{
    float q = a / b, r = round(q);
    return r * b == a ? r : q;
}

float ewop(uint op, float a, float b)
{
    if (op == 0u) return a + b;
    if (op == 1u) return a - b;
    if (op == 2u) return a * b;
    if (op == 3u) return ewdiv(a, b);
    if (op == 4u) return min(a, b);
    if (op == 5u) return max(a, b);
    if (op == 6u) return b == 2.0 ? a * a : pow(a, b);
    if (op == 7u) return b == 0.0 ? 0.0 : a - floor(ewdiv(a, b)) * b;
    if (op == 8u) return b == 0.0 ? 0.0 : a - trunc(ewdiv(a, b)) * b;
    if (op == 9u) return a == b ? 1.0 : 0.0;
    if (op == 10u) return a < b ? 1.0 : 0.0;
    if (op == 11u) return a > b ? 1.0 : 0.0;
    if (op == 12u) return a <= b ? 1.0 : 0.0;
    if (op == 13u) return a >= b ? 1.0 : 0.0;
    if (op == 14u) return a != 0.0 && b != 0.0 ? 1.0 : 0.0;
    if (op == 15u) return a != 0.0 || b != 0.0 ? 1.0 : 0.0;
    if (op == 16u) return (a != 0.0) != (b != 0.0) ? 1.0 : 0.0;
    return a != b ? 1.0 : 0.0;
}
