#!/usr/bin/env python3
"""Run the supplied synthetic e-voting model and save CSVs and four figures.

Install: python -m pip install numpy pandas matplotlib
Run:     python evoting_simulation.py

Outputs: evoting_output/ next to this script (or --output-dir PATH).
This is a synthetic model: latency and security outcomes are assumptions,
not measured cryptographic performance or experimentally validated defenses.
The DDoS interval includes minutes 60 through 95 (36 minute bins).
"""
import argparse
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
import json

try:
    import numpy as np
    import pandas as pd
    import matplotlib
    matplotlib.use('Agg')  # Save figures without requiring a desktop display.
    import matplotlib.pyplot as plt
except ImportError as exc:
    raise SystemExit('Missing dependency. Run: python -m pip install numpy pandas matplotlib') from exc

@dataclass
class SimConfig:
    n_voters: int = 5000
    duration_minutes: int = 180
    seed: int = 42
    base_arrival_rate: float = 20.0
    peak_multiplier: float = 2.5
    mfa_sms_mean_ms: float = 900
    mfa_sms_std_ms: float = 250
    biometric_mean_ms: float = 450
    biometric_std_ms: float = 140
    rbac_check_mean_ms: float = 30
    rbac_check_std_ms: float = 10
    encrypt_mean_ms: float = 80
    encrypt_std_ms: float = 25
    decrypt_mean_ms: float = 55
    decrypt_std_ms: float = 18
    base_auth_fail_prob: float = 0.02
    base_submit_fail_prob: float = 0.01
    replay_attack_prob: float = 0.005
    mitm_attempt_prob: float = 0.003
    ddos_start_minute: int = 60
    ddos_end_minute: int = 95
    ddos_packets_per_sec_mean: int = 25000
    ddos_packets_per_sec_std: int = 7000
    waf_block_rate: float = 0.92


def simulate(cfg):
    rng = np.random.default_rng(cfg.seed)
    def normal_ms(mean, std, size):
        return np.maximum(rng.normal(mean, std, size), 1).astype(int)

    t = np.arange(cfg.duration_minutes)
    peak = np.exp(-0.5 * ((t - cfg.duration_minutes / 2) / (cfg.duration_minutes / 5)) ** 2)
    rates = cfg.base_arrival_rate * (1 + (cfg.peak_multiplier - 1) * peak)
    rates[:10] *= 0.6
    rates[-10:] *= 0.7
    arrivals = rng.poisson(rates).astype(int)
    scale = cfg.n_voters / max(arrivals.sum(), 1)
    arrivals = rng.poisson(rates * scale).astype(int)
    diff = cfg.n_voters - arrivals.sum()
    if diff > 0:
        for i in rng.choice(cfg.duration_minutes, size=diff, replace=True):
            arrivals[i] += 1
    elif diff < 0:
        remove = -diff
        available = np.where(arrivals > 0)[0]
        while remove > 0 and len(available) > 0:
            m = rng.choice(available)
            arrivals[m] -= 1
            remove -= 1
            available = np.where(arrivals > 0)[0]

    start = datetime(2026, 1, 20, 9, 0, 0)
    rows = []
    voter_id = 1
    for minute, count in enumerate(arrivals):
        for _ in range(count):
            sec = int(rng.integers(0, 60))
            ts = start + timedelta(minutes=int(minute), seconds=sec)
            sms = normal_ms(cfg.mfa_sms_mean_ms, cfg.mfa_sms_std_ms, 1)[0]
            bio = normal_ms(cfg.biometric_mean_ms, cfg.biometric_std_ms, 1)[0]
            rbac = normal_ms(cfg.rbac_check_mean_ms, cfg.rbac_check_std_ms, 1)[0]
            enc = normal_ms(cfg.encrypt_mean_ms, cfg.encrypt_std_ms, 1)[0]
            dec = normal_ms(cfg.decrypt_mean_ms, cfg.decrypt_std_ms, 1)[0]
            replay = rng.random() < cfg.replay_attack_prob
            mitm = rng.random() < cfg.mitm_attempt_prob
            replay_blocked = replay
            mitm_success = mitm and (rng.random() < 0.02)
            auth_fail = cfg.base_auth_fail_prob + (0.15 if mitm_success else 0.0)
            auth_success = rng.random() >= auth_fail
            in_ddos = cfg.ddos_start_minute <= minute <= cfg.ddos_end_minute
            submit_fail = cfg.base_submit_fail_prob + (0.04 if in_ddos else 0.0)
            submit_success = auth_success and (rng.random() >= submit_fail) and (not replay_blocked)
            rows.append(dict(voter_id=voter_id, timestamp=ts, minute_index=minute,
                auth_sms_ms=sms, auth_biometric_ms=bio, auth_rbac_ms=rbac,
                auth_total_ms=sms+bio+rbac, encrypt_ms=enc, decrypt_ms=dec,
                replay_attempt=replay, replay_blocked=replay_blocked,
                mitm_attempt=mitm, mitm_success=mitm_success,
                auth_success=auth_success, submit_success=submit_success,
                in_ddos_window=in_ddos))
            voter_id += 1
    voters = pd.DataFrame(rows)
    network_rows = []
    for minute in range(cfg.duration_minutes):
        in_ddos = cfg.ddos_start_minute <= minute <= cfg.ddos_end_minute
        mean, std = ((cfg.ddos_packets_per_sec_mean, cfg.ddos_packets_per_sec_std)
                     if in_ddos else (1200, 300))
        pps = int(np.maximum(rng.normal(mean, std, 1), 1)[0])
        blocked = int(pps * (cfg.waf_block_rate if in_ddos else 0.05))
        network_rows.append(dict(timestamp_minute=start+timedelta(minutes=minute),
            minute_index=minute, packets_per_sec=pps, blocked_pps=blocked,
            allowed_pps=pps-blocked, in_ddos_window=in_ddos))
    network = pd.DataFrame(network_rows)
    agg = voters.groupby('minute_index').agg(
        voters_arrived=('voter_id', 'count'), auth_success=('auth_success', 'sum'),
        votes_submitted=('submit_success', 'sum'),
        auth_p50_ms=('auth_total_ms', lambda x: np.percentile(x, 50)),
        auth_p95_ms=('auth_total_ms', lambda x: np.percentile(x, 95)),
        enc_p50_ms=('encrypt_ms', lambda x: np.percentile(x, 50)),
        enc_p95_ms=('encrypt_ms', lambda x: np.percentile(x, 95))).reset_index()
    metrics = agg.merge(network[['minute_index', 'packets_per_sec', 'blocked_pps',
        'allowed_pps', 'in_ddos_window']], on='minute_index', how='left')
    return voters, network, metrics


def save_figures(voters, metrics, output):
    plt.rcParams.update({'figure.figsize': (8, 4.5), 'font.size': 11})
    def finish(fig, ax, filename, xlabel, ylabel, title):
        ax.set(xlabel=xlabel, ylabel=ylabel, title=title)
        ax.grid(alpha=0.2)
        fig.tight_layout()
        fig.savefig(output / filename, dpi=300)
        plt.close(fig)
    fig, ax = plt.subplots()
    ax.plot(metrics.minute_index, metrics.votes_submitted)
    finish(fig, ax, 'figure_2_throughput.png', 'Minute', 'Successful votes per minute',
           'Synthetic vote submission throughput')
    fig, ax = plt.subplots()
    ax.plot(metrics.minute_index, metrics.auth_p95_ms)
    finish(fig, ax, 'figure_3_authentication.png', 'Minute', 'Authentication p95 (ms)',
           'Synthetic authentication latency')
    fig, ax = plt.subplots()
    ax.plot(metrics.minute_index, metrics.packets_per_sec, label='Total traffic')
    ax.plot(metrics.minute_index, metrics.blocked_pps, label='Blocked traffic')
    ax.legend()
    finish(fig, ax, 'figure_4_network.png', 'Minute', 'Packets per second',
           'Synthetic network traffic and blocked traffic')
    fig, ax = plt.subplots()
    ax.hist(voters.encrypt_ms, bins=40)
    finish(fig, ax, 'figure_5_encryption.png', 'Modeled encryption time (ms)',
           'Voter count', 'Synthetic vote encryption time distribution')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path,
                        default=Path(__file__).resolve().parent / 'evoting_output')
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cfg = SimConfig()
    voters, network, metrics = simulate(cfg)
    voters.to_csv(args.output_dir / 'synthetic_voters_dataset.csv', index=False)
    network.to_csv(args.output_dir / 'synthetic_network_dataset.csv', index=False)
    metrics.to_csv(args.output_dir / 'synthetic_system_metrics.csv', index=False)
    save_figures(voters, metrics, args.output_dir)
    from dataclasses import asdict
    metadata = {'config': asdict(cfg), 'numpy_version': np.__version__,
                'pandas_version': pd.__version__, 'matplotlib_version': matplotlib.__version__,
                'data_type': 'synthetic', 'start_time': '2026-01-20T09:00:00'}
    (args.output_dir / 'simulation_config.json').write_text(json.dumps(metadata, indent=2)+'\n')
    print(f'Completed: {len(voters):,} synthetic voters, {len(network)} network minutes.')
    print(f'Vote submission success: {100*voters.submit_success.mean():.2f}%')
    print(f'Median authentication latency: {voters.auth_total_ms.median():.0f} ms')
    print(f'Saved 3 CSV files, 4 PNG charts, and configuration to: {args.output_dir.resolve()}')
    print('Synthetic assumptions; these outputs are not measurements of a deployed voting system.')

if __name__ == '__main__':
    main()
