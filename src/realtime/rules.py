"""Fast, review-only rules using point-in-time payment features."""


def additional_rule_reasons(features: dict[str, float], amount: float,
                            baseline: float | None, history_count: int) -> list[str]:
    reasons = []
    last_week_count = features["sender_outgoing_count_prev_week"]
    last_24h_count = features["outgoing_count_24h"]
    if last_week_count >= 7 and last_24h_count >= 12 and last_24h_count >= 5 * last_week_count / 7:
        reasons.append("OUTGOING_COUNT_SPIKE_24H")

    since_incoming = features["hours_since_last_incoming"]
    if history_count >= 3 and baseline and 0 < since_incoming <= 0.25 and amount >= 3 * baseline:
        reasons.append("UNUSUAL_AMOUNT_AFTER_RECENT_INCOMING")

    week_count = features["sender_outgoing_count_so_far_wk"]
    unique_receivers = features["sender_unique_receivers_so_far_wk"]
    if 10 <= unique_receivers <= week_count and unique_receivers >= 0.8 * week_count:
        reasons.append("MANY_DISTINCT_RECEIVERS_THIS_WEEK")

    return reasons
