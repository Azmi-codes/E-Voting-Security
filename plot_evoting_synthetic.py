"""Plot approximate paper figures from evoting_synthetic_data.csv.
Usage: python plot_evoting_synthetic.py [CSV_PATH] [OUTPUT_DIRECTORY]
Dependencies: pip install pandas matplotlib numpy

This is illustrative synthetic data, not recovered experimental observations.
Figure rows were estimated from raster images; exact values cannot be recovered.
Voter records are independently invented to match selected text summaries.
Do not merge these two sources as if they were one measured experiment.
Unreported columns remain blank, including future-work metrics and AI outcomes.
No biometric identifiers, ballots, encryption keys or national IDs are included.
Figure 1 is an architecture diagram and cannot be generated from numeric data.
"""
from pathlib import Path
import sys
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
    here=Path(__file__).resolve().parent
    source=Path(sys.argv[1]) if len(sys.argv)>1 else here/'evoting_synthetic_data.csv'
    target=Path(sys.argv[2]) if len(sys.argv)>2 else here/'synthetic_figures'
    target.mkdir(parents=True,exist_ok=True)
    df=pd.read_csv(source)
    curves=df[df.record_type=='figure_curve_estimate'].sort_values('minute')
    bins=df[df.record_type=='figure_histogram_estimate'].sort_values('figure5_bin_left_ms')
    def save(fig,n):
        fig.text(.5,.015,'SYNTHETIC / APPROXIMATE IMAGE RECONSTRUCTION',ha='center',fontsize=8,color='dimgray')
        fig.subplots_adjust(bottom=.17)
        fig.savefig(target/f'figure_{n}_synthetic.png',dpi=200)
        plt.close(fig)
    fig,ax=plt.subplots(figsize=(6.4,4.8))
    ax.plot(curves.minute,curves.figure2_successful_votes_per_minute)
    ax.set(title='Vote submission throughput over time',xlabel='Minute',ylabel='Successful votes submitted')
    save(fig,2)
    fig,ax=plt.subplots(figsize=(6.4,4.8))
    ax.plot(curves.minute,curves.figure3_authentication_p95_ms)
    ax.set(title='Authentication latency (95th percentile) over time',xlabel='Minute',ylabel='Authentication latency p95 (ms)')
    save(fig,3)
    fig,ax=plt.subplots(figsize=(6.4,4.8))
    ax.plot(curves.minute,curves.figure4_total_traffic_packets_s,label='Total traffic')
    ax.plot(curves.minute,curves.figure4_blocked_traffic_packets_s,label='Blocked traffic')
    ax.set(title='Network traffic and blocked traffic over time',xlabel='Minute',ylabel='Packets per second')
    ax.legend();save(fig,4)
    fig,ax=plt.subplots(figsize=(6.4,4.8))
    ax.bar(bins.figure5_bin_left_ms,bins.figure5_estimated_count,width=bins.figure5_bin_right_ms-bins.figure5_bin_left_ms,align='edge')
    ax.set(title='Distribution of vote encryption time',xlabel='Encryption time (ms)',ylabel='Count')
    save(fig,5)
    voters=df[df.record_type=='synthetic_voter_transaction']
    print(f'Synthetic cohort: {len(voters)} voters; {voters.vote_submission_success.mean():.1%} success; median authentication {voters.authentication_latency_ms.median():.0f} ms.')
    print(f'Approximate reconstructed figures saved to {target}. They do not validate original findings.')
if __name__=='__main__': main()
