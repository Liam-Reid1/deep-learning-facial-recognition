"""Eigenfaces baseline (PCA + 1-nearest-neighbour) on the same split, scored under the same conditions."""
import joblib
import argparse
from pathlib import Path
import numpy as np
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import utils
from evaluate import report
from model.data_loader import load_manifest, YaleBDataset, CONDITIONS


def flat(images, condition):
    return condition(images.float().div(255)).reshape(len(images), -1).numpy()


def rank_identities(knn, features, training_labels, class_count):
    """Rank each identity by the distance to its nearest training image."""
    labels = np.asarray(training_labels)
    top1 = knn.predict(features)
    k = min(3, class_count)
    ranked = np.empty((len(features), k), dtype=int)
    ranked[:, 0] = top1
    # Query in batches so the full neighbor matrix stays small.
    for start in range(0, len(features), 64):
        stop = start + 64
        neighbors = knn.kneighbors(features[start:stop], n_neighbors=len(labels),
                                   return_distance=False)
        for row, indices in enumerate(neighbors, start=start):
            identities = dict.fromkeys([top1[row], *labels[indices]])
            ranked[row] = list(identities)[:k]
    return ranked


def fit_baseline(images, labels, params):
    pca = PCA(n_components=params.n_components, svd_solver='randomized', random_state=params.seed)
    knn = KNeighborsClassifier(n_neighbors=1)
    knn.fit(pca.fit_transform(flat(images, CONDITIONS['clean'])), labels)
    return pca, knn


def plot_training_size_curve(train, val, params, out, split_hash):
    """Measure validation accuracy as the number of training images increases."""
    fractions = (0.10, 0.25, 0.50, 0.75, 1.0)
    indices = np.arange(len(train.labels))
    labels = np.asarray(train.labels)
    val_features = flat(val.images, CONDITIONS['clean'])
    rows = []
    for fraction in fractions:
        if fraction == 1.0:
            selected = indices
        else:
            selected, _ = train_test_split(
                indices, train_size=fraction, stratify=labels, random_state=params.seed
            )
        images = train.images if fraction == 1.0 else train.images[selected]
        pca, knn = fit_baseline(images, labels[selected], params)
        accuracy = float(np.mean(knn.predict(pca.transform(val_features)) == val.labels))
        rows.append({'training_images': len(selected), 'validation_accuracy': accuracy})
        print(f'{len(selected):>6} training images | validation accuracy: {accuracy:.2%}')

    utils.save_dict_to_json({
        'split': 'val', 'condition': 'clean', 'split_sha256': split_hash,
        'validation_images': len(val.labels), 'seed': params.seed,
        'n_components': params.n_components, 'points': rows,
    }, out / 'pca_learning_curve.json')
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot([row['training_images'] for row in rows],
            [row['validation_accuracy'] * 100 for row in rows], marker='o')
    ax.set(xlabel='Training images', ylabel='Validation accuracy (%)',
           title='PCA + nearest neighbour learning curve', ylim=(0, 100))
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / 'pca_learning_curve.png', dpi=150)
    plt.close(fig)
    print(f'Wrote PCA learning curve JSON and PNG to {out}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data_dir', default='data/yaleb')
    parser.add_argument('--model_dir', default='experiments/pca')
    parser.add_argument('--split', default='val', choices=['val', 'test'])
    parser.add_argument('--learning-curve', action='store_true',
                        help='Plot clean validation accuracy versus training set size')
    parser.add_argument('--save-model', action='store_true',
                        help='Save the fitted PCA baseline for single-image inference')
    args = parser.parse_args()
    if args.learning_curve and args.split != 'val':
        parser.error('--learning-curve uses validation only')
    params = utils.Params(Path(args.model_dir) / 'params.json')
    manifest = load_manifest(args.data_dir)
    train = YaleBDataset(manifest['splits']['train'], manifest['classes'], params, None)
    target = YaleBDataset(manifest['splits'][args.split], manifest['classes'], params, None)
    if args.learning_curve:
        plot_training_size_curve(train, target, params, Path(args.model_dir),
                                 manifest.get('split_sha256'))
        return
    pca, knn = fit_baseline(train.images, train.labels, params)
    if args.save_model:
        model_path = Path(args.model_dir) / 'pca_model.joblib'
        joblib.dump({
            'pca': pca,
            'knn': knn,
            'classes': train.classes,
            'image_width': params.image_width,
            'image_height': params.image_height,
        }, model_path, compress=3)
        print(f'Saved PCA model to {model_path}')
    print(f'PCA {params.n_components} components, explained variance {pca.explained_variance_ratio_.sum():.3f}')
    preds = {
        name: rank_identities(knn, pca.transform(flat(target.images, transform)),
                              train.labels, len(train.classes))
        for name, transform in CONDITIONS.items()
    }
    report(preds, target.labels, target.records, target.classes, Path(args.model_dir),
           args.split, source=manifest['source'])


if __name__ == '__main__':
    main()
