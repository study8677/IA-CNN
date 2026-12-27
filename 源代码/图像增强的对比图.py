def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="data")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    import matplotlib.pyplot as plt
    import numpy as np
    import torch
    from torchvision import datasets, transforms

    torch.manual_seed(args.seed)
    dataset = datasets.STL10(root=args.root, split="train", download=False)
    transform = transforms.Compose(
        [
            transforms.RandomRotation(20),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.ColorJitter(
                brightness=0.1, contrast=0.1, saturation=0.1, hue=0.1
            ),
        ]
    )
    _, axes = plt.subplots(2, 5, figsize=(15, 6))
    for column, index in enumerate(
        np.random.default_rng(args.seed).integers(len(dataset), size=5)
    ):
        image, _ = dataset[index]
        for ax, picture, title in zip(
            axes[:, column],
            (image, transform(image)),
            ("Original", "Augmented"),
            strict=True,
        ):
            ax.imshow(picture)
            ax.set_title(title)
            ax.axis("off")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
