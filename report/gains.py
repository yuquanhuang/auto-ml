import pandas as pd
import numpy as np


# gains table output
def gains_report(preds, actual, n_bins, **kwargs):
    df_report = pd.DataFrame(np.zeros([n_bins, 12]), index=range(1, n_bins + 1, 1),
                             columns=["# Total", "Min Score", "Max Score", "Mean Score", "# Non-Bad", "% Total Non-Bad",
                                      "Cum % Total Non-Bad",
                                      "# Bads", "% Total Bads", "Cum % Total Bads", 'Interval Bads Rate',
                                      "Bads vs. Non-Bad K-S"])

    # other status data
    status_df = kwargs.get('status', pd.DataFrame())

    df = pd.concat(
        [pd.Series(preds, index=actual.index, name='prob_score'), pd.Series(actual, index=actual.index, name='bad')],
        axis=1)
    if not status_df.empty:
        df = pd.concat([df, status_df], axis=1)
    from scipy.stats import rankdata
    df['rank'] = len(df) + 1 - rankdata(df.prob_score, method='ordinal')
    from math import ceil
    # cut bins
    n_cut = ceil(len(actual) / n_bins)
    bins = [a * n_cut for a in range(n_bins + 1)]
    # calculate value
    bad_preds = float(sum(df.bad))
    good_preds = len(df) - bad_preds
    bad = [sum(df[np.logical_and(x[0] < df['rank'], df['rank'] <= x[1])]['bad']) for x in
           zip(bins[0:n_bins], bins[1:n_bins + 1])]
    good = [sum(1 - df[np.logical_and(x[0] < df['rank'], df['rank'] <= x[1])]['bad']) for x in
            zip(bins[0:n_bins], bins[1:n_bins + 1])]
    bad_pcnt = [str(round(100 * x / bad_preds, 2)) + '%' for x in bad]
    good_pcnt = [str(round(100 * x / good_preds, 2)) + '%' for x in good]
    min_score = [round(min(df[np.logical_and(x[0] < df['rank'], df['rank'] <= x[1])]['prob_score']), 6) for x in
                 zip(bins[0:n_bins], bins[1:n_bins + 1])]
    max_score = [round(max(df[np.logical_and(x[0] < df['rank'], df['rank'] <= x[1])]['prob_score']), 6) for x in
                 zip(bins[0:n_bins], bins[1:n_bins + 1])]
    mean_score = [round(np.mean(df[np.logical_and(x[0] < df['rank'], df['rank'] <= x[1])]['prob_score']), 6) for x in
                  zip(bins[0:n_bins], bins[1:n_bins + 1])]
    total = [x[0] + x[1] for x in zip(bad, good)]
    interval_bad_pcnt = [str(round(x[0] * 100 / x[1], 2)) + '%' for x in zip(bad, total)]
    cum_bad = [sum(df[df['rank'] <= x]['bad']) for x in bins[1:n_bins + 1]]
    cum_good = [sum(1 - df[df['rank'] <= x]['bad']) for x in bins[1:n_bins + 1]]
    cum_total = [x[0] + x[1] for x in zip(cum_bad, cum_good)]
    cum_bad_pcnt = [str(round(100 * x / bad_preds, 2)) + '%' for x in cum_bad]
    cum_good_pcnt = [str(round(100 * x / good_preds, 2)) + '%' for x in cum_good]
    KS = [str(round(100 * x[0] / bad_preds - 100 * x[1] / good_preds, 2)) + '%' for x in zip(cum_bad, cum_good)]
    if not status_df.empty:
        bin_pass = [df[(x[0] < df['rank']) & (df['rank'] <= x[1]) & (df['bad'])]['pass'].sum() or 0 for x in
                    zip(bins[0:n_bins], bins[1:n_bins + 1])]
        bin_pay = [df[(x[0] < df['rank']) & (df['rank'] <= x[1]) & (df['bad'])]['pay'].sum() or 0 for x in
                   zip(bins[0:n_bins], bins[1:n_bins + 1])]
        pass_rate = [str(round(x[0] * 100 / x[1], 2)) + '%' for x in zip(bin_pass, bad)]
        pay_rate = [str(round(x[0] * 100 / x[1], 2)) + '%' for x in zip(bin_pay, bad)]
    # build dataframe
    (df_report["# Total"], df_report["Min Score"], df_report["Max Score"], df_report["Mean Score"],
     df_report["# Non-Bad"],
     df_report["% Total Non-Bad"], df_report["Cum % Total Non-Bad"], df_report["# Bads"], df_report["% Total Bads"],
     df_report["Cum % Total Bads"], df_report["Interval Bads Rate"], df_report["Bads vs. Non-Bad K-S"]) = \
        (total, min_score, max_score, mean_score, good, good_pcnt, cum_good_pcnt, bad, bad_pcnt, cum_bad_pcnt,
         interval_bad_pcnt, KS)
    if not status_df.empty:
        df_report["Pass"], df_report["Pass Rate"], df_report["Pay"], df_report[
            "Pay Rate"] = bin_pass, pass_rate, bin_pay, pay_rate
        df_report.loc['Total', "Pass"] = sum(bin_pass)
        df_report.loc['Total', "Pay"] = sum(bin_pay)
        df_report.loc['Total', "Pass Rate"] = str(round(100 * sum(bin_pass) / sum(bad), 2)) + '%'
        df_report.loc['Total', "Pay Rate"] = str(round(100 * sum(bin_pay) / sum(bad), 2)) + '%'
    # calculate total value
    df_report.loc['Total', "# Total"] = len(df)
    df_report.loc['Total', "Min Score"] = round(min(df.prob_score), 6)
    df_report.loc['Total', "Max Score"] = round(max(df.prob_score), 6)
    df_report.loc['Total', "Mean Score"] = round(np.mean(df.prob_score), 6)
    df_report.loc['Total', "# Non-Bad"] = sum(good)
    df_report.loc['Total', "% Total Non-Bad"] = '100.00%'
    df_report.loc['Total', "Cum % Total Non-Bad"] = '.'
    df_report.loc['Total', "# Bads"] = sum(bad)
    df_report.loc['Total', "% Total Bads"] = '100.00%'
    df_report.loc['Total', "Cum % Total Bads"] = '.'
    df_report.loc['Total', "Interval Bads Rate"] = str(round(100 * sum(df.bad) / len(df), 2)) + '%'
    df_report.loc['Total', "Bads vs. Non-Bad K-S"] = str(
        max([round(100 * x[0] / bad_preds - 100 * x[1] / good_preds, 2) for x in zip(cum_bad, cum_good)])) + '%'
    df_report.index.name = 'Rank'
    return df_report
