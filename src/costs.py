"""
Cost model for the proactive-SMS decision (naira). SIMULATED economics —
tune these to a real business case.

Logic per order:
  - not flagged & late      -> full complaint cost (reactive support)
  - flagged                 -> SMS cost; and if late, SMS averts a fraction of
                               the complaint, leaving a residual complaint cost
  - flagged & NOT late      -> SMS cost + an over-messaging cost (warning an
                               on-time customer erodes trust / drives opt-outs)
Baseline ("do nothing") = every late order generates a full complaint.

The over-messaging cost is what stops the optimizer from simply texting
everyone, giving a genuine interior optimum.
"""
import numpy as np

COMPLAINT_COST = 2000.0     # ₦ per late-delivery complaint handled reactively
SMS_COST = 15.0             # ₦ per proactive SMS
SMS_AVERTS = 0.60           # fraction of complaint cost a timely SMS avoids
OVER_MESSAGE_COST = 120.0   # ₦ trust/opt-out cost of texting an on-time customer


def model_cost(y_true, flagged):
    y_true = np.asarray(y_true)
    flagged = np.asarray(flagged).astype(bool)
    late = y_true == 1
    not_flagged_late = (~flagged) & late
    flagged_late = flagged & late
    flagged_not_late = flagged & (~late)
    cost = (
        not_flagged_late.sum() * COMPLAINT_COST
        + flagged.sum() * SMS_COST
        + flagged_late.sum() * (1 - SMS_AVERTS) * COMPLAINT_COST
        + flagged_not_late.sum() * OVER_MESSAGE_COST
    )
    return float(cost)


def do_nothing_cost(y_true):
    return float((np.asarray(y_true) == 1).sum() * COMPLAINT_COST)


def savings(y_true, flagged):
    return do_nothing_cost(y_true) - model_cost(y_true, flagged)
