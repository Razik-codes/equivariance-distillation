"""Create the fixed 90/10 train/val split of the official MNIST training set (seed 0)."""

from equidistill.data import SPLIT_PATH, SPLIT_SEED, make_split, save_split


def main():
    split = make_split(seed=SPLIT_SEED)
    save_split(split, SPLIT_PATH)
    print(f"wrote {SPLIT_PATH}: {len(split['train'])} train, {len(split['val'])} val")


if __name__ == "__main__":
    main()
