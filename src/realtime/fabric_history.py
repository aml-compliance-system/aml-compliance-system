"""Use the Eventhouse sender history function with a local Azure CLI session."""
from datetime import timedelta, timezone


class FabricHistoryUnavailable(RuntimeError):
    pass


class FabricHistory:
    def __init__(self, endpoint: str, database: str):
        from azure.kusto.data import KustoClient, KustoConnectionStringBuilder

        self.database = database
        self.client = KustoClient(KustoConnectionStringBuilder.with_az_cli_authentication(endpoint))

    def close(self):
        self.client.close()

    def __call__(self, sender, currency, timestamp):
        from azure.kusto.data import ClientRequestProperties
        from azure.kusto.data.exceptions import KustoError

        request = ClientRequestProperties()
        request.set_option(request.request_timeout_option_name, timedelta(seconds=3))
        request.set_parameter("sender_id", sender)
        request.set_parameter("pay_currency", currency)
        utc = timestamp.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
        request.set_parameter("as_of", f"datetime({utc})")
        query = """
declare query_parameters(sender_id:string, pay_currency:string, as_of:datetime);
GetAccountBaseline30d(sender_id, pay_currency, as_of)
| extend RecentTransferCount = tolong(column_ifexists("RecentTransferCount", long(null)))
"""
        try:
            result = self.client.execute_query(self.database, query, request)
            row = next(iter(result.primary_results[0]))
            count = row["HistoryCount"]
            return (row["AverageAmount"] if count else None, count, row["RecentNearLimitCount"], row["RecentTransferCount"])
        except (KustoError, IndexError, StopIteration) as exc:
            raise FabricHistoryUnavailable("Eventhouse sender history is unavailable") from exc
