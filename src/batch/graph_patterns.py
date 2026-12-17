"""Account-day patterns computed from Lakehouse transaction edges."""
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components


def add_graph_patterns(accounts: pd.DataFrame, edges: pd.DataFrame) -> pd.DataFrame:
    result = accounts.copy()
    result["cycle_involvement"] = 0.0
    member_rows = []
    for graph_date, day_edges in edges.groupby("graph_date", sort=False):
        pairs = day_edges[["sender", "receiver"]].drop_duplicates()
        ids = pd.Index(pd.unique(pairs[["sender", "receiver"]].to_numpy().ravel()))
        senders = ids.get_indexer(pairs["sender"])
        receivers = ids.get_indexer(pairs["receiver"])
        graph = csr_matrix((np.ones(len(pairs)), (senders, receivers)), shape=(len(ids), len(ids)))
        _, component = connected_components(graph, directed=True, connection="strong")
        members = ids[np.bincount(component)[component] > 1]
        member_rows.extend((graph_date, account) for account in members)
    if member_rows:
        keys = pd.MultiIndex.from_frame(result[["graph_date", "Account"]])
        result["cycle_involvement"] = keys.isin(member_rows).astype(float)

    # Count outgoing payments comparable to a preceding same-currency receipt.
    usable = edges.dropna(subset=["timestamp"]).loc[lambda df: df["amount"] > 0]
    usable = usable[usable["currency"] != "UNKNOWN"]
    outgoing = usable.rename(columns={"sender": "Account", "amount": "sent"})
    incoming = usable.rename(columns={"receiver": "Account", "amount": "received"})
    keys = ["graph_date", "Account", "currency"]
    matched = pd.merge_asof(
        outgoing[keys + ["timestamp", "sent"]].sort_values("timestamp"),
        incoming[keys + ["timestamp", "received"]].sort_values("timestamp"),
        on="timestamp", by=keys, tolerance=pd.Timedelta(hours=1),
        direction="backward", allow_exact_matches=False,
    )
    matched["matched"] = matched["sent"].div(matched["received"]).between(0.8, 1.2)
    passed = matched.groupby(["graph_date", "Account"])["matched"].mean().rename("pass_through_score")
    result = result.join(passed, on=["graph_date", "Account"])
    result["pass_through_score"] = result["pass_through_score"].fillna(0.0)
    result["seedless_motif_score"] = result[
        ["fan_score", "pass_through_score", "cycle_involvement"]
    ].max(axis=1)
    return result
