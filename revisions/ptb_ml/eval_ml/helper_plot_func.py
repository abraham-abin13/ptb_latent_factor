#!/bin/python
# This script will ...
#
#
#
# Abin Abraham
# created on: 2020-06-23 11:17:32

from scipy.interpolate import interp1d
import numpy as np

def get_auroc_coords(metric_results):

    # unpack data
    metrics_results = metric_results
    fpr = metrics_results['fpr']
    tpr = metrics_results['tpr']
    auc = metrics_results['roc_auc']

    # calc
    lin_fx = interp1d(fpr, tpr, kind='linear', assume_sorted=True)
    interp_fpr = np.linspace(0, 1, 100)
    interp_tpr = lin_fx(interp_fpr)

    # force a 0,0 start
    interp_fpr = np.hstack((np.array([0]), interp_fpr))
    interp_tpr = np.hstack((np.array([0]), interp_tpr))

    return interp_fpr, interp_tpr, auc

def get_pr_coord(metrics_results, y_test):

    pr = metrics_results['pr_curve']
    rc = metrics_results['rc_curve']
    pr_auc = metrics_results['avg_prec']
    pos_prop=np.sum(y_test)/len(y_test)


    # calc
    lin_fx = interp1d(rc, pr, kind='linear')
    interp_rc = np.linspace(0, 1, 100)
    interp_pr = lin_fx(interp_rc)

    # force a 1,pos_prop end
    interp_rc = np.hstack((interp_rc, np.array([1])))
    interp_pr = np.hstack((interp_pr, np.array([pos_prop])))

    return interp_rc, interp_pr, pr_auc, pos_prop



def plot_roc(ax, metric_results, clasif_label, curve_color, sprop, linestyle='-', label="", no_chance=False, legend_outside=False):


    interp_fpr, interp_tpr, auc = get_auroc_coords(metric_results)

    if label == "":
        label= "AUC={:.2f}".format(auc)
    else:
        label= "{} (AUC={:.2f})".format(label, auc)

    _ = ax.plot(interp_fpr, interp_tpr, lw=2, alpha=1, linestyle=linestyle,  color=curve_color, label=label)

    if not no_chance:
        _ = ax.plot([0, 1], [0, 1], linestyle='--', lw=1, color='k', label='Chance', alpha=.8)


    ax.set_xlim(0,1.0)
    ax.set_xticks(np.arange(0,1.2,0.2))
    ax.set_xticklabels(['{:.1f}'.format(x) for x in np.arange(0,1.2,0.2)], fontproperties=sprop)

    ax.set_ylim(0,1.0)
    ax.set_yticks(np.arange(0,1.2,0.2))
    ax.set_yticklabels(['{:.1f}'.format(x) for x in np.arange(0,1.2,0.2)],fontproperties=sprop)
    ax.set_box_aspect(1)

    _ = ax.set_xlabel('False Positive Rate', fontproperties=sprop)
    _ = ax.set_ylabel('True Positive Rate', fontproperties=sprop)
    _ = ax.set_title(clasif_label, fontproperties=sprop)
    if legend_outside:
        legend = ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), prop=sprop, frameon=True, handletextpad=0.5,handlelength=1, fancybox=False, framealpha=0.8, shadow=False, borderpad=0.5)
    else:
        legend = ax.legend(loc="best", prop=sprop, frameon=True, handletextpad=0.5,handlelength=1, fancybox=False, framealpha=0.8, shadow=False, borderpad=0.5)
    legend.get_title().set_fontsize('16')
    for handle, text in zip(legend.legend_handles, legend.get_texts()):
        text.set_color(handle.get_color())
        handle.set_visible(True)

    return ax

def plot_pr(ax, metric_results, y_test, clasif_label, curve_color, sprop, linestyle='-', label="", no_chance=False, legend_outside=False, chance_color=None):


    interp_rc, interp_pr, pr_auc, pos_prop = get_pr_coord(metric_results, y_test)

    if label == "":
        label= "AUC={:.2f}".format(pr_auc)
    else:
        label= "{} (AUC={:.2f})".format(label, pr_auc)

    _ = ax.plot(interp_rc, interp_pr, lw=2, alpha=1, linestyle=linestyle,  color=curve_color, label=label)

    if not no_chance:
        chance_line_color = chance_color if chance_color is not None else 'k'
        _ = ax.plot([0, 1], [pos_prop, pos_prop], lw=1, linestyle='--',  color=chance_line_color, label="Chance={:.2f}".format(pos_prop), alpha=1)

    ax.set_xlim(0,1.0)
    ax.set_xticks(np.arange(0,1.2,0.2))
    ax.set_xticklabels(['{:.1f}'.format(x) for x in np.arange(0,1.2,0.2)], fontproperties=sprop)

    ax.set_ylim(0,1.0)
    ax.set_yticks(np.arange(0,1.2,0.2))
    ax.set_yticklabels(['{:.1f}'.format(x) for x in np.arange(0,1.2,0.2)],fontproperties=sprop)
    ax.set_box_aspect(1)
    _ = ax.set_title(clasif_label, fontproperties=sprop)
    _ = ax.set_xlabel('Recall (Sensitivity)', fontproperties=sprop)
    _ = ax.set_ylabel('Precision (PPV)', fontproperties=sprop)


    if legend_outside:
        legend = ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), prop=sprop, frameon=True, handletextpad=0.5,handlelength=1, fancybox=False, framealpha=0.8, shadow=False, borderpad=0.5)
    else:
        legend = ax.legend(loc="best",  prop=sprop, frameon=True, handletextpad=0.5,handlelength=1, fancybox=False, framealpha=0.8, shadow=False, borderpad=0.5)
    legend.get_title().set_fontsize('16')
    for handle, text in zip(legend.legend_handles, legend.get_texts()):
        text.set_color(handle.get_color())
        handle.set_visible(True)

    return ax
