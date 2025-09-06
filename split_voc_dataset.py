"""
功能：
  按比例将 VOC 格式数据集（如 VOCOCB）划分为 train/val/test，并在输出目录生成索引文件。

如何指定路径（常用参数）：
  1) --dataset-root：数据集根目录（包含 JPEGImages、Annotations 的目录）。
     例如：--dataset-root VOCdevkit\\VOCOCB
  2) --images-dir：图片目录（相对 dataset-root 的相对路径）。
     默认 JPEGImages，如你的图片在 dataset-root/images 下，可以写 --images-dir images
  3) --annotations-dir：标注目录（相对 dataset-root 的相对路径）。
     默认 Annotations，需与图片同名的 .xml 文件。
  4) --output-dir：索引文件输出目录（相对 dataset-root 的相对路径）。
     默认 VOCPCB/Main，如果不存在会自动创建。

示例（PowerShell）：
  cd G:\\yolov5-v6.1-pytorch-master
  # 使用默认结构：VOCdevkit\\VOCOCB\\{JPEGImages, Annotations}
  python split_voc_dataset.py --dataset-root VOCdevkit\\VOCOCB

  # 自定义比例与输出目录
  python split_voc_dataset.py --dataset-root VOCdevkit\\VOCOCB \
      --train 0.7 --val 0.2 --test 0.1 \
      --output-dir VOCPCB\\Main
"""

import argparse
import os
import random
from pathlib import Path
from typing import List, Tuple


def list_image_basenames(images_dir: Path, annotations_dir: Path) -> List[str]:
    supported_exts = {".jpg", ".jpeg", ".png", ".bmp"}
    basenames: List[str] = []
    if not images_dir.exists():
        raise FileNotFoundError(f"Images directory not found: {images_dir}")
    if not annotations_dir.exists():
        raise FileNotFoundError(f"Annotations directory not found: {annotations_dir}")

    for entry in images_dir.iterdir():
        if not entry.is_file():
            continue
        ext = entry.suffix.lower()
        if ext not in supported_exts:
            continue
        name = entry.stem
        xml_path = annotations_dir / f"{name}.xml"
        if xml_path.exists():
            basenames.append(name)

    if not basenames:
        raise RuntimeError(
            f"No images with matching XML annotations found in {images_dir} and {annotations_dir}"
        )

    return sorted(basenames)


def split_indices(
    basenames: List[str], train_ratio: float, val_ratio: float, test_ratio: float, seed: int
) -> Tuple[List[str], List[str], List[str]]:
    total_ratio = train_ratio + val_ratio + test_ratio
    if not (0.999 <= total_ratio <= 1.001):
        raise ValueError("train + val + test ratios must sum to 1.0")

    rnd = random.Random(seed)
    shuffled = basenames.copy()
    rnd.shuffle(shuffled)

    n = len(shuffled)
    n_train = int(round(n * train_ratio))
    n_val = int(round(n * val_ratio))
    # Ensure the sum equals n by assigning remainder to test
    n_test = n - n_train - n_val

    train_set = shuffled[:n_train]
    val_set = shuffled[n_train:n_train + n_val]
    test_set = shuffled[n_train + n_val:]

    return train_set, val_set, test_set


def write_index(file_path: Path, names: List[str]) -> None:
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with file_path.open("w", encoding="utf-8") as f:
        for name in names:
            f.write(f"{name}\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Split a VOC-style dataset into train/val/test and write ImageSets/Main/*.txt indexes"
        )
    )
    parser.add_argument(
        "--dataset-root",  # 数据集根目录：包含 JPEGImages 与 Annotations 的目录
        type=str,
        default=str(Path("G:/yolov5-v6.1-pytorch-master/VOCPCB")),
        help=(
            "Root of the VOC-style dataset (contains JPEGImages, Annotations, ImageSets/Main)."
        ),
    )
    parser.add_argument(
        "--images-dir",  # 图片目录（相对 dataset-root）：默认 JPEGImages
        type=str,
        default="jpg",
        help="Relative path under dataset-root to images directory.",
    )
    parser.add_argument(
        "--annotations-dir",  # 标注目录（相对 dataset-root）：默认 Annotations（需有同名 .xml）
        type=str,
        default="xml",
        help="Relative path under dataset-root to annotations directory.",
    )
    parser.add_argument(
        "--output-dir",  # 输出索引目录（相对 dataset-root）：默认 VOCPCB/Main
        type=str,
        default=str(Path("Main")),
        help=(
            "Relative path under dataset-root to write index files (default: Main)."
        ),
    )
    parser.add_argument("--train", type=float, default=0.8, help="Train ratio (default: 0.8)")  # 训练集比例
    parser.add_argument("--val", type=float, default=0.1, help="Val ratio (default: 0.1)")      # 验证集比例
    parser.add_argument("--test", type=float, default=0.1, help="Test ratio (default: 0.1)")    # 测试集比例
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")       # 随机种子（可复现）

    args = parser.parse_args()

    dataset_root = Path(args.dataset_root)  # 在这里填写你的数据集根目录，例如 VOCdevkit/VOCOCB
    images_dir = dataset_root / args.images_dir  # 在这里可自定义图片目录名（相对 dataset_root）
    annotations_dir = dataset_root / args.annotations_dir  # 在这里可自定义标注目录名（相对 dataset_root）
    output_dir = dataset_root / args.output_dir  # 在这里可自定义索引输出目录（相对 dataset_root）

    basenames = list_image_basenames(images_dir, annotations_dir)
    train_set, val_set, test_set = split_indices(
        basenames, args.train, args.val, args.test, args.seed
    )

    # VOC-style index files (names without extension)
    write_index(output_dir / "train.txt", sorted(train_set))
    write_index(output_dir / "val.txt", sorted(val_set))
    write_index(output_dir / "test.txt", sorted(test_set))
    # Common helper: trainval = train ∪ val
    write_index(output_dir / "trainval.txt", sorted(train_set + val_set))

    print(
        "Wrote indexes to:",
        output_dir,
        "(train.txt, val.txt, test.txt, trainval.txt)",
    )


if __name__ == "__main__":
    main()


