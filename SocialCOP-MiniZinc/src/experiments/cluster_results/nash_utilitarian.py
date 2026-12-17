"""Compare Gini coefficients for the recorded Nash and utilitarian examples."""


def calculate_gini(values):
    ordered = sorted(values)
    n = len(ordered)
    total = sum(ordered)
    if not total:
        return 0.0
    return sum((2 * i - n - 1) * value for i, value in enumerate(ordered, 1)) / (n * total)


if __name__ == "__main__":
    print("scheduling 1, nash", calculate_gini([17, 14, 20]))
    print("scheduling 1, util", calculate_gini([19, 12, 20]))
    print("project_assignment 4, nash", calculate_gini([4, 5, 5, 4, 4, 5]))
    print("project_assignment 4, util", calculate_gini([2, 5, 5, 5, 5, 5]))
