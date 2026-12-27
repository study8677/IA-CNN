def calculate_precision(confusion_matrix):
    from ia_cnn.metrics import calculate_precision as precision

    return precision(confusion_matrix)


def main():
    import matplotlib.pyplot as plt
    import numpy as np

    confusion_matrix_100 = np.array(
        [
            [735, 24, 49, 28, 34, 7, 9, 4, 78, 32],
            [17, 834, 7, 7, 7, 7, 4, 2, 34, 81],
            [69, 10, 568, 59, 107, 77, 66, 12, 22, 10],
            [16, 12, 82, 476, 102, 191, 57, 20, 22, 22],
            [18, 6, 93, 45, 683, 63, 43, 31, 9, 9],
            [15, 10, 75, 129, 72, 627, 23, 25, 9, 15],
            [8, 5, 57, 65, 60, 32, 752, 6, 8, 7],
            [29, 8, 44, 62, 113, 95, 16, 598, 6, 29],
            [77, 32, 24, 11, 15, 9, 7, 6, 789, 30],
            [34, 90, 17, 7, 15, 14, 5, 4, 33, 781],
        ]
    )
    confusion_matrix_200 = np.array(
        [
            [710, 13, 67, 18, 31, 9, 10, 7, 88, 47],
            [20, 767, 4, 11, 5, 9, 14, 9, 32, 129],
            [68, 3, 570, 91, 84, 69, 52, 31, 16, 16],
            [23, 11, 67, 525, 84, 147, 63, 37, 23, 20],
            [11, 3, 79, 76, 689, 35, 37, 51, 12, 7],
            [13, 3, 79, 148, 65, 577, 27, 67, 7, 14],
            [8, 8, 52, 86, 60, 30, 726, 9, 7, 14],
            [18, 1, 44, 56, 74, 75, 7, 706, 3, 16],
            [65, 25, 20, 18, 6, 8, 8, 7, 803, 40],
            [37, 60, 18, 19, 8, 5, 6, 9, 36, 802],
        ]
    )

    _, ax = plt.subplots()
    for offset, epochs, matrix in [
        (-0.2, 100, confusion_matrix_100),
        (0.2, 200, confusion_matrix_200),
    ]:
        scores = calculate_precision(matrix)
        print(epochs, scores)
        bars = ax.bar(
            np.arange(len(scores)) + offset, scores, width=0.4, label=f"{epochs} epochs"
        )
        ax.bar_label(bars, fmt="%.2f")
    ax.set(xlabel="Class", ylabel="Precision")
    ax.legend()
    plt.show()


if __name__ == "__main__":
    main()
