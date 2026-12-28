"""Normal-approximation planning sensitivity, in score points. No benchmark inputs."""

from math import sqrt
from statistics import NormalDist


def main():
    normal = NormalDist()
    z = normal.inv_cdf(0.975)
    for n in (34, 68):
        for sd in (10, 20, 30):
            se = sd / sqrt(n)
            for gap in (0, 2, 5, 10):
                power = normal.cdf(-z - gap / se) + normal.cdf(gap / se - z)
                print(f"n={n} SD={sd} gap={gap} half-width={z * se:.2f} power={power:.1%}")


if __name__ == "__main__":
    main()
