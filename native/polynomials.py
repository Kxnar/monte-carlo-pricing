"""Derive the polynomials of native/vector_math.hpp:  python native/polynomials.py

Each function is a power series in y with rational coefficients. The polynomial interpolates it at the
Chebyshev points of the interval, which is within a small factor of the best polynomial of its degree.
Everything is done in exact rational arithmetic and rounded once, at the end.
"""
from fractions import Fraction
from math import cos, factorial, pi

# name: (coefficient of y^k, right end of the interval in y, degree)
FUNCTIONS = {
    "COSH": (lambda k: Fraction(1, factorial(2*k+2)), 0.5**2, 4),             # (cosh(x)-1) / y, y = x^2, |x| <= 1/2
    "SINH": (lambda k: Fraction(1, factorial(2*k+1)), 0.5**2, 5),             # sinh(x) / x
    "COS": (lambda k: Fraction((-1)**k, factorial(2*k)), (pi/2)**2, 7),       # cos(x), |x| <= pi / 2
    "SIN": (lambda k: Fraction((-1)**k, factorial(2*k+1)), (pi/2)**2, 6),     # sin(x) / x
    "ATANH": (lambda k: Fraction(1, 2*k+1), (2**.5-1)**2/(2**.5+1)**2, 5),    # atanh(f) / f, f = (m-1)/(m+1)
}


def series(coefficient, y, terms=24):
    return sum(coefficient(k)*y**k for k in range(terms))


def interpolate(xs, values):
    """Monomial coefficients of the interpolating polynomial, by Newton's divided differences."""
    n, table = len(xs), list(values)
    for level in range(1, n):
        for i in range(n-1, level-1, -1):
            table[i] = (table[i]-table[i-1])/(xs[i]-xs[i-level])
    result = [table[-1]]
    for x, c in zip(reversed(xs[:-1]), reversed(table[:-1])):
        shifted = [Fraction(0), *result]
        result = [a-x*b for a, b in zip(shifted, [*result, Fraction(0)])]
        result[0] += c
    return result


def main():
    for name, (coefficient, end, degree) in FUNCTIONS.items():
        xs = [Fraction(end)*Fraction((1-cos(pi*(i+.5)/(degree+1)))/2) for i in range(degree+1)]
        rounded = [float(c) for c in interpolate(xs, [series(coefficient, x) for x in xs])]
        grid = [Fraction(end)*Fraction(i, 400) for i in range(401)]
        error = max(abs(sum(Fraction(c)*y**k for k, c in enumerate(rounded))/series(coefficient, y)-1)
                    if name != "COS" else abs(sum(Fraction(c)*y**k for k, c in enumerate(rounded))-series(coefficient, y))
                    for y in grid)
        print(f"// {'absolute' if name == 'COS' else 'relative'} error below {float(error):.1e}")
        print(f"constexpr double {name}[] = {{{', '.join(repr(c) for c in rounded)}}};")


if __name__ == "__main__":
    main()
