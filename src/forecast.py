"""시계열 순서와 동일 Test 구간을 지키는 GRU 평가."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn


def metrics(actual, forecast):
    """MAE, RMSE, MAPE를 계산한다. MAPE는 실제값이 0인 날을 제외한다."""
    error = actual-forecast
    valid = actual != 0
    return dict(mae=float(np.mean(np.abs(error))), rmse=float(np.sqrt(np.mean(error**2))),
                mape=float(np.mean(np.abs(error[valid]/actual[valid]))*100) if valid.any() else None)


class Forecaster(nn.Module):
    """GRU의 마지막 상태에서 다음 시점의 표준화 값을 예측한다."""

    def __init__(self, hidden, dropout):
        super().__init__()
        self.gru = nn.GRU(1, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, x):
        """각 시퀀스의 마지막 GRU 출력을 사용한다."""
        features, _ = self.gru(x)
        return self.head(features[:, -1]).squeeze(-1)


def train_model(x, y, train, validation, *, epochs, dropout):
    """Validation 손실이 최소인 상태를 선택한다."""
    torch.manual_seed(42)
    model = Forecaster(hidden=24, dropout=dropout)
    optimizer = torch.optim.Adam(model.parameters(), lr=.006, weight_decay=.001 if dropout else 0.)
    loss_fn = nn.MSELoss()
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x[train], y[train]),
                                         batch_size=64, shuffle=False)
    history, best, state = [], float('inf'), None
    for _ in range(epochs):
        model.train()
        for batch, labels in loader:
            optimizer.zero_grad()
            loss_fn(model(batch), labels).backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            train_loss = float(loss_fn(model(x[train]), y[train]))
            val_loss = float(loss_fn(model(x[validation]), y[validation]))
        history.append((train_loss, val_loss))
        if val_loss < best:
            state = {key: value.clone() for key, value in model.state_dict().items()}
            best = val_loss
    model.load_state_dict(state)
    return model, history, best


def run(dates, values, output, epochs):
    """Naive/SMA/EMA를 먼저 평가하고 두 GRU 변형을 비교한다."""
    lookback = 20
    n = len(values)
    train_end, val_end = int(.7*n), int(.8*n)
    if n < 700 or (dates[-1]-dates[0]).days < 365*3-5:
        raise ValueError('최소 3년 일별 데이터가 필요합니다.')
    mean, std = values[:train_end].mean(), values[:train_end].std()
    if std == 0:
        raise ValueError('Train 값의 분산이 0입니다.')
    test_dates, actual = dates[val_end:], values[val_end:]
    previous = np.arange(val_end, n)
    predictions = {
        'Naive': values[previous-1],
        'SMA(20)': np.array([values[i-lookback:i].mean() for i in previous]),
        'EMA(0.3)': pd.Series(values).ewm(alpha=.3, adjust=False).mean().to_numpy()[previous-1],
    }
    results = {name: metrics(actual, prediction) for name, prediction in predictions.items()}
    print('Baselines:', results, flush=True)
    standardized = (values-mean)/std
    starts = np.arange(lookback, n)
    x = torch.tensor(np.array([standardized[i-lookback:i] for i in starts]), dtype=torch.float32).unsqueeze(-1)
    y = torch.tensor(standardized[lookback:], dtype=torch.float32)
    train = slice(0, train_end-lookback)
    validation = slice(train_end-lookback, val_end-lookback)
    test = slice(val_end-lookback, None)
    fig, ax = plt.subplots()
    trials = []
    for name, dropout in [('GRU', 0.), ('Regularized GRU', .25)]:
        model, history, score = train_model(x, y, train, validation, epochs=epochs, dropout=dropout)
        ax.plot([p[0] for p in history], label=f'{name} Train')
        ax.plot([p[1] for p in history], '--', label=f'{name} Validation')
        trials.append((score, name, model, history))
    _, name, chosen, _ = min(trials, key=lambda item: item[0])
    with torch.no_grad():
        predictions[name] = chosen(x[test]).numpy()*std+mean
    results[name] = metrics(actual, predictions[name])
    output.mkdir(exist_ok=True, parents=True)
    ax.set(xlabel='Epoch', ylabel='Standardized MSE')
    ax.legend()
    fig.savefig(output/'forecast_loss.png')
    plt.close(fig)
    fig, ax = plt.subplots()
    ax.plot(test_dates, actual, label='Actual')
    for model_name, prediction in predictions.items():
        ax.plot(test_dates, prediction, label=model_name, alpha=.75)
    ax.legend()
    fig.autofmt_xdate()
    fig.savefig(output/'predictions.png')
    plt.close(fig)
    frame = pd.DataFrame(results).T
    fig, ax = plt.subplots()
    frame[['mae', 'rmse']].plot.bar(ax=ax)
    fig.tight_layout()
    fig.savefig(output/'baseline.png')
    plt.close(fig)
    payload = dict(split=[str(dates[0].date()), str(dates[train_end].date()), str(dates[val_end].date())],
                   counts=[train_end, val_end-train_end, n-val_end],
                   validation_trials={trial[1]: dict(best=trial[0], loss=trial[3]) for trial in trials},
                   chosen=name, results=results,
                   relative_mae_change_pct={base: (1-results[name]['mae']/value['mae'])*100
                                            for base, value in results.items() if base != name and value['mae']})
    (output/'forecast.json').write_text(json.dumps(payload, indent=2), encoding='utf-8')


def main():
    """정렬 가능한 날짜/값 CSV 또는 yfinance 일봉을 입력으로 받는다."""
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--csv', type=Path)
    group.add_argument('--ticker')
    parser.add_argument('--date-column', default='date')
    parser.add_argument('--value-column', default='value')
    parser.add_argument('--start', default='2020-01-01')
    parser.add_argument('--end', default='2025-01-01')
    parser.add_argument('--epochs', type=int, default=20)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error('epochs는 1 이상이어야 합니다.')
    if args.csv:
        raw = pd.read_csv(args.csv)
        frame = raw[[args.date_column, args.value_column]].copy()
        frame.columns = ['date', 'value']
    else:
        import yfinance as yf

        raw = yf.download(args.ticker, start=args.start, end=args.end, auto_adjust=False, progress=False)
        if raw.empty:
            parser.error('일봉을 다운로드하지 못했습니다. CSV를 입력할 수 있습니다.')
        frame = pd.DataFrame({'date': raw.index, 'value': raw['Close'].to_numpy().ravel()})
    frame['date'] = pd.to_datetime(frame.date, errors='raise')
    frame['value'] = pd.to_numeric(frame.value, errors='raise')
    frame = frame.dropna().sort_values('date')
    if frame.date.duplicated().any() or not np.isfinite(frame.value.to_numpy()).all():
        parser.error('날짜 중복 및 무한대 값이 없어야 합니다.')
    torch.set_num_threads(2)
    run(pd.DatetimeIndex(frame.date), frame.value.to_numpy(float), Path('outputs'), args.epochs)


if __name__ == '__main__':
    main()
