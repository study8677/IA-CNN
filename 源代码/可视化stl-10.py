def visualize_stl10(dataset, num_images=9):
    import matplotlib.pyplot as plt
    import numpy as np

    if num_images < 1 or not len(dataset):
        raise ValueError("need images")
    _, axes = plt.subplots((num_images + 2) // 3, 3, squeeze=False)
    for i, ax in enumerate(axes.flat):
        ax.axis("off")
        if i < num_images:
            img, label = dataset[np.random.randint(len(dataset))]
            ax.set_title(f"Label: {label}")
            ax.imshow(img.permute(1, 2, 0))
    plt.show()


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="data")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    import numpy as np
    from torchvision import datasets, transforms

    np.random.seed(args.seed)
    visualize_stl10(
        datasets.STL10(
            root=args.root,
            split="train",
            download=False,
            transform=transforms.ToTensor(),
        )
    )


if __name__ == "__main__":
    main()
