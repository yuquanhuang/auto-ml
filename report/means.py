import numpy as np
import pandas as pd


def means_report(sample, weight=None):
    # Use describe method to get percentiles
    means_tab = sample.describe(percentiles=[0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99]).T
    # NMiss
    means_tab['NMiss'] = sample.shape[0] - means_tab['count']

    idt_rate = lambda a: a.value_counts().max() / a.size
    identical_perc = sample.apply(idt_rate).reset_index(name='identical_rate').rename(columns={'index': 'feature'})

    # MissRate
    means_tab['MissRate'] = means_tab['NMiss'] / (sample.shape[0] / 1.)
    means_tab.reset_index(inplace=True)
    means_tab.rename(columns={'index': 'feature'}, inplace=True)
    means_tab = means_tab.merge(identical_perc, on='feature')

    if weight is None:
        return means_tab
    means_tab.drop(['mean', 'std'], axis=1, inplace=True, errors='ignore')
    # Mean
    means_tab = means_tab.join \
        (pd.DataFrame(np.average(sample, weights=weight, axis=0), index=sample.columns, columns=['Mean']))

    # Std
    for item in sample.columns:
        means_tab.loc[item, 'Std'] = np.sqrt(np.sum((sample[item] - means_tab.loc[item, 'Mean']) ** 2 * weight) /
                                             ((weight.sum() - 1) / 1.))

    # Rename
    means_tab.rename(columns={'count': 'N', 'min': 'Min', 'max': 'Max'}, inplace=True)

    return means_tab[
        ['N', 'NMiss', 'MissRate', 'Mean', 'Std', 'Min', '1%', '5%', '25%', '50%', '75%', '95%', '99%', 'Max']]
