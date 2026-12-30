"""Few-shot CIFAR-10의 CNN 초기화와 미세 조정 비교."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms


def split(labels, per_class, seed):
    """클래스별 40개 Train과 별도 Validation 표본을 뽑는다."""
    rng = np.random.default_rng(seed)
    train, validation = [], []
    for label in np.unique(labels):
        positions = rng.permutation(np.flatnonzero(labels == label))
        train.extend(positions[:per_class].tolist())
        validation.extend(positions[per_class:per_class+30].tolist())
    return train, validation


def loaders(root, per_class, batch_size, augment):
    """CIFAR-10의 공식 Test와 Train에서 분리한 Validation을 사용한다."""
    normalize = transforms.Normalize([.485, .456, .406], [.229, .224, .225])
    evaluation = transforms.Compose([transforms.Resize((96, 96)), transforms.ToTensor(), normalize])
    operations = [transforms.RandomHorizontalFlip(), transforms.ColorJitter(brightness=.2)] if augment else []
    training = transforms.Compose([*operations, transforms.Resize((96, 96)), transforms.ToTensor(), normalize])
    trainset = datasets.CIFAR10(root=root, train=True, transform=training)
    validation = datasets.CIFAR10(root=root, train=True, transform=evaluation)
    test = datasets.CIFAR10(root=root, train=False, transform=evaluation)
    train_indices, val_indices = split(np.array(trainset.targets), per_class, 42)
    rng = np.random.default_rng(43)
    test_indices = [int(i) for c in range(10) for i in rng.permutation(np.flatnonzero(np.array(test.targets)==c))[:80]]
    return (DataLoader(Subset(trainset, train_indices), batch_size, shuffle=True,
                       generator=torch.Generator().manual_seed(42)),
            DataLoader(Subset(validation, val_indices), batch_size),
            DataLoader(Subset(test, test_indices), batch_size), test, test_indices)


@torch.no_grad()
def evaluate(model, loader):
    """교차 엔트로피, 정확도, 예측 레이블 및 신뢰도를 반환한다."""
    model.eval()
    losses, probabilities, labels = 0., [], []
    for x, y in loader:
        logits = model(x)
        losses += float(nn.functional.cross_entropy(logits, y, reduction='sum'))
        probabilities.append(logits.softmax(1))
        labels.append(y)
    probability, target = torch.cat(probabilities), torch.cat(labels)
    confidence, prediction = probability.max(dim=1)
    return losses/len(target), float((prediction==target).float().mean()), target, prediction, confidence


def fit(method, weights_path, data, epochs):
    """동일 split에서 모델을 학습하고 Validation 최적 상태를 복원한다."""
    torch.manual_seed(42)
    train, validation, test, _, _ = data
    model = models.mobilenet_v3_small()
    if method != 'scratch':
        if weights_path:
            state = torch.load(weights_path, map_location='cpu', weights_only=True)
        else:
            state = models.MobileNet_V3_Small_Weights.DEFAULT.get_state_dict(progress=True, check_hash=True)
        model.load_state_dict(state)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, 10)
    if method == 'probe':
        model.features.requires_grad_(False)
        model.classifier[:-1].requires_grad_(False)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                  lr=.0004 if method.startswith('finetune') else .001)
    history, state, best = [], None, float('inf')
    for _ in range(epochs):
        model.train()
        if method == 'probe':
            model.features.eval()
            model.classifier[:-1].eval()
        total = 0.
        for x, y in train:
            optimizer.zero_grad()
            loss = nn.functional.cross_entropy(model(x), y)
            loss.backward()
            optimizer.step()
            total += loss.item()*len(y)
        validation_loss, validation_accuracy, *_ = evaluate(model, validation)
        history.append([total/len(train.dataset), validation_loss, validation_accuracy])
        if validation_loss < best:
            best = validation_loss
            state = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(state)
    return history, evaluate(model, test)


def main():
    """세 기본 실험과 증강 실험을 비교하고 사람이 검토할 오류를 추출한다."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cifar_root', type=Path)
    parser.add_argument('--weights', type=Path)
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--per-class', type=int, default=40, choices=range(1, 50))
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error('epochs는 1 이상이어야 합니다.')
    torch.set_num_threads(2)
    out = Path('outputs')
    out.mkdir(exist_ok=True)
    data = loaders(args.cifar_root, args.per_class, 32, augment=False)
    augmented = loaders(args.cifar_root, args.per_class, 32, augment=True)
    results, outputs = {}, {}
    fig, ax = plt.subplots()
    for method, loaders_for_method in [('scratch', data), ('probe', data),
                                       ('finetune', data), ('finetune_augmentation', augmented)]:
        history, result = fit(method, args.weights, loaders_for_method, args.epochs)
        ax.plot([row[0] for row in history], label=f'{method} Train')
        ax.plot([row[1] for row in history], '--', label=f'{method} Validation')
        results[method] = dict(history=history, test_loss=result[0], test_accuracy=result[1])
        outputs[method] = result
        print(method, results[method], flush=True)
    ax.set(xlabel='Epoch', ylabel='Cross entropy')
    ax.legend(fontsize='small')
    fig.savefig(out/'transfer_loss.png', bbox_inches='tight')
    plt.close(fig)
    best = min(results, key=lambda method: min(row[1] for row in results[method]['history']))
    _, _, truth, prediction, confidence = outputs[best]
    dataset, indices = data[3:]
    errors = [(int(i), dataset.classes[truth[i]], dataset.classes[prediction[i]], float(confidence[i]))
              for i in torch.where(truth != prediction)[0]]
    with (out/'image_errors.csv').open('w', newline='', encoding='utf-8') as file:
        writer = csv.writer(file)
        writer.writerow(['cifar_test_index', 'actual', 'predicted', 'confidence', 'human_tag', 'notes'])
        writer.writerows((indices[i], actual, pred, score, '', '') for i, actual, pred, score in errors)
    for page in range(0, min(48, len(errors)), 12):
        fig, axes = plt.subplots(3, 4, figsize=(10, 7))
        for ax in axes.flat:
            ax.axis('off')
        for ax, (i, actual, pred, _) in zip(axes.flat, errors[page:page+12]):
            ax.imshow(dataset.data[indices[i]])
            ax.set_title(f'{indices[i]}: {actual} → {pred}', fontsize=8)
        fig.tight_layout()
        fig.savefig(out/f'gallery_{page//12+1}.png')
        plt.close(fig)
    (out/'transfer.json').write_text(json.dumps(dict(chosen=best, n_errors=len(errors), models=results),
                                               indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
