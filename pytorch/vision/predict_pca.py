"""Predict one identity using the saved PCA baseline."""
import argparse
from pathlib import Path
from types import SimpleNamespace

import joblib

from model.data_loader import CONDITIONS, load_image
from pca_baseline import flat


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image', required=True, type=Path)
    parser.add_argument('--model', type=Path,
                        default=Path('experiments/pca/pca_model.joblib'))
    args = parser.parse_args()

    if not args.model.is_file():
        parser.error(f'Saved model not found: {args.model}')
    if not args.image.is_file():
        parser.error(f'Input image not found: {args.image}')

    saved = joblib.load(args.model)
    size = SimpleNamespace(
        image_width=saved['image_width'],
        image_height=saved['image_height'],
    )
    image = load_image(args.image, size)
    pixels = flat(image.unsqueeze(0), CONDITIONS['clean'])
    features = saved['pca'].transform(pixels)
    label = int(saved['knn'].predict(features)[0])

    print(f"Predicted identity: {saved['classes'][label]}")


if __name__ == '__main__':
    main()