def main():
    import matplotlib.pyplot as plt
    import numpy as np

    categories = np.arange(1, 11)
    counts = np.full(10, 4000)

    # 创建柱状图
    plt.bar(categories, counts)
    plt.xlabel("Class")
    plt.ylabel("Count")
    plt.title("Class counts")
    plt.show()


if __name__ == "__main__":
    main()
