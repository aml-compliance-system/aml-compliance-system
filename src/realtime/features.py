"""Numerical feature order and payment format codes used by the trained model."""

XGB_FEATURES = [
    "Amount Received", "Amount Paid",
    "sender_out_degree", "sender_in_degree", "sender_unique_counterparties",
    "receiver_out_degree", "receiver_in_degree", "receiver_unique_counterparties",
    "sender_receiver_frequency", "bidirectional_relationship",
    "sender_outgoing_count_so_far_wk", "sender_unique_receivers_so_far_wk",
    "outgoing_count_24h", "outgoing_sum_24h", "outgoing_count_72h", "outgoing_sum_72h",
    "sender_total_sent_prev_week", "sender_avg_sent_prev_week", "sender_max_sent_prev_week",
    "sender_outgoing_count_prev_week", "receiver_total_received_prev_week",
    "receiver_avg_received_prev_week", "receiver_max_received_prev_week",
    "receiver_incoming_count_prev_week", "amount_vs_prev_max_diff",
    "amount_vs_prev_max_ratio", "transaction_frequency_diff", "transaction_frequency_ratio",
    "hours_since_last_incoming", "outgoing_to_incoming_ratio",
    "hour_of_day", "currency_mismatch", "same_bank", "payment_format_hash",
]

# Fixed category IDs used by the trained model.
PAYMENT_FORMAT_CODES = {
    "Reinvestment": 0,
    "Cheque": 1,
    "Credit Card": 2,
    "ACH": 3,
    "Cash": 4,
    "Wire": 5,
    "Bitcoin": 6,
}
