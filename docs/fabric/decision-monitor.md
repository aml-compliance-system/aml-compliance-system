# Decision Monitor dashboard (Fabric Real-Time Dashboard)

This guide builds Priority 1: a **Decision Monitor** page with a `STOP` / `FLAG` / `CONTINUE` trend, recent review rows, and a drillthrough to payment evidence. It uses the `FindetectRealtimeDB` KQL database (`RealtimeDecisions` and `UniqueCleanTransactions`).

> Review the latest decision per `EventId` and filter on `DecisionTime`, not `EventTime`. The replay keeps October 2022 event timestamps, while the decision writer stamps `DecisionTime` with the current UTC clock. All queries below use the dashboard's predefined `_startTime` and `_endTime` parameters so tiles can also be used for alerts.

## Before you start

1. In the Fabric workspace, open `FindetectRealtimeDB` and run this check in a KQL queryset:

   ```kusto
   RealtimeDecisions
   | summarize Rows = count(), LastDecision = max(DecisionTime) by Decision
   ```

   You should see `STOP`, `FLAG`, and/or `CONTINUE` rows with a recent `LastDecision`. If the table is empty, replay a payment and run the local decision writer first.

2. Confirm Silver payments are available for the evidence join:

   ```kusto
   UniqueCleanTransactions
   | take 5
   ```

## 1. Create the dashboard and page

1. In the Fabric workspace, create a **Real-Time Dashboard** named `FINDETECT Decision Monitor`.
2. Add `FindetectRealtimeDB` as a data source.
3. Rename the first page **Decision Monitor**.
4. Turn on **Editing**.

## 2. Add the STOP / FLAG / CONTINUE count tiles

Add three **Stat** tiles (or KPI Number tiles) from the canvas. Each tile uses one query below, with the listed title.

**STOP decisions**

```kusto
RealtimeDecisions
| where isnotnull(DecisionTime) and isnotempty(EventId)
| summarize arg_max(DecisionTime, *) by EventId
| where DecisionTime between (_startTime .. _endTime)
| summarize StopCount = countif(Decision == "STOP")
```

**FLAG decisions**

```kusto
RealtimeDecisions
| where isnotnull(DecisionTime) and isnotempty(EventId)
| summarize arg_max(DecisionTime, *) by EventId
| where DecisionTime between (_startTime .. _endTime)
| summarize FlagCount = countif(Decision == "FLAG")
```

**CONTINUE decisions**

```kusto
RealtimeDecisions
| where isnotnull(DecisionTime) and isnotempty(EventId)
| summarize arg_max(DecisionTime, *) by EventId
| where DecisionTime between (_startTime .. _endTime)
| summarize ContinueCount = countif(Decision == "CONTINUE")
```

For each tile, select **Run**, choose the **Stat** visual, and select **Done**.

## 3. Add the STOP / FLAG / CONTINUE trend tile

Add a **Time chart** tile named **Decision trend**.

```kusto
let latestDecisions = RealtimeDecisions
| where isnotnull(DecisionTime) and isnotempty(EventId)
| summarize arg_max(DecisionTime, *) by EventId
| where DecisionTime between (_startTime .. _endTime);
let bucket = iff(_endTime - _startTime <= 3h, 5m, iff(_endTime - _startTime <= 2d, 15m, 1h));
latestDecisions
| extend Bucket = bin(DecisionTime, bucket)
| summarize Decisions = count() by Bucket, Decision
| order by Bucket asc
```

In the visual settings:

- **Visual type:** Time chart
- **X column:** `Bucket`
- **Y columns:** `Decisions`
- **Series columns:** `Decision`
- Optional **Series colors:** red for `STOP`, amber for `FLAG`, green/grey for `CONTINUE`

The bucket size adapts to the dashboard time range: 5 minutes for short windows, 15 minutes up to two days, and 1 hour for longer windows.

## 4. Add the recent review table

Add a **Table** tile named **Recent review queue (STOP / FLAG)**.

```kusto
let latestDecisions = RealtimeDecisions
| where isnotnull(DecisionTime) and isnotempty(EventId)
| summarize arg_max(DecisionTime, *) by EventId
| where DecisionTime between (_startTime .. _endTime)
| where Decision in ("STOP", "FLAG");
latestDecisions
| top 50 by DecisionTime desc
| extend Reasons = parse_json(ReasonsJson)
| extend ReasonCodes = iff(isnotnull(array_length(Reasons)), strcat_array(Reasons, ", "), "")
| project EventId, DecisionTime, Decision, Score = round(XgbScore, 3), ReasonCodes, SenderAccount
```

In the visual settings:

- Select **Table** as the visual type.
- Reorder columns as `EventId`, `Decision`, `DecisionTime`, `Score`, `ReasonCodes`, `SenderAccount`.
- Optional **Conditional formatting** on the `Decision` column (apply to cells): `STOP` = red, `FLAG` = yellow/amber.
- Leave drillthrough wiring for Step 6.

## 5. Create the evidence page

1. In the **Pages** pane, select **+ Add page** and rename it **Decision evidence**.
2. Select **Parameters** > **New parameter** and create:
   - **Label:** `Event ID`
   - **Parameter type:** Free text (or Single selection query-based)
   - **Variable name:** `_eventId`
   - **Data type:** String
   - **Show on pages:** Decision evidence
   - **Pin as dashboard filter:** selected
3. Add a **Table** tile named **Decision and payment evidence** on the **Decision evidence** page.

```kusto
let selectedId = tostring(_eventId);
let decision = RealtimeDecisions
| where EventId == selectedId
| where isnotnull(DecisionTime)
| summarize arg_max(DecisionTime, *) by EventId
| project EventId, Decision, DecisionTime, Score = round(XgbScore, 3), AvgAmountPaid30d, HistoryCount30d, ReasonsJson;
let payment = UniqueCleanTransactions
| where EventId == selectedId
| summarize arg_max(EventTime, *) by EventId
| project EventId, PaymentTime = EventTime, PayerAccount = SenderAccount, ReceiverAccount, FromBank, ToBank, AmountPaid, AmountReceived, PaymentCurrency, ReceivingCurrency, PaymentFormat;
decision
| join kind=leftouter payment on EventId
| extend Reasons = parse_json(ReasonsJson)
| extend ReasonCodes = iff(isnotnull(array_length(Reasons)), strcat_array(Reasons, ", "), "")
| project EventId, Decision, DecisionTime, Score, ReasonCodes, AvgAmountPaid30d, HistoryCount30d, PaymentTime, PayerAccount, ReceiverAccount, FromBank, ToBank, AmountPaid, AmountReceived, PaymentCurrency, ReceivingCurrency, PaymentFormat
```

This returns one row for the selected `EventId` with:

- decision, `DecisionTime`, model score, and reason codes;
- sender baseline (`AvgAmountPaid30d`, `HistoryCount30d`);
- the matching Silver payment (`UniqueCleanTransactions`) for evidence review.

The default fast-lane thresholds are `0.50` (`FLAG`) and `0.95` (`STOP`). The reason codes include `XGBOOST_STOP_THRESHOLD` or `XGBOOST_FLAG_THRESHOLD` when the model score triggered the decision, plus any rule reasons. If you changed `FINDETECT_REALTIME_FLAG_SCORE` or `FINDETECT_REALTIME_STOP_SCORE`, compare the score against those values.

4. Optional: add a **Sender history** table on the evidence page to see other decisions for the same sender.

```kusto
let selectedId = tostring(_eventId);
let sender = toscalar(
    RealtimeDecisions
    | where EventId == selectedId
    | summarize arg_max(DecisionTime, *) by EventId
    | project SenderAccount
);
RealtimeDecisions
| where SenderAccount == sender
| where isnotnull(DecisionTime) and isnotempty(EventId)
| summarize arg_max(DecisionTime, *) by EventId
| top 20 by DecisionTime desc
| extend Reasons = parse_json(ReasonsJson)
| extend ReasonCodes = iff(isnotnull(array_length(Reasons)), strcat_array(Reasons, ", "), "")
| project EventId, DecisionTime, Decision, Score = round(XgbScore, 3), ReasonCodes
```

## 6. Wire the evidence drillthrough

1. Go back to the **Decision Monitor** page and edit the **Recent review queue** table.
2. Open **Visual** > **Interactions** and turn on **Drillthrough**.
3. Select **Create new** and set:
   - **Destination page:** `Decision evidence`
   - **Column:** `EventId`
   - **Parameter:** `Event ID` (`_eventId`)
   - **Notes:** `Open payment evidence for this EventId`
4. Select **Apply changes** and save the dashboard.
5. Test it: right-click any row in the recent review table, choose **Drill through** > **Decision evidence**, and confirm the evidence table shows that payment.

## 7. Connect the alert to the evidence

If you already built the STOP alert tile from the earlier setup, keep it. Otherwise create the alert from the **STOP decisions** Stat tile on this dashboard.

1. Set the dashboard time range to **Last 15 minutes** before creating the rule.
2. On the **STOP decisions** tile, select **Set alert**.
3. Configure:
   - **Name:** `FINDETECT - STOP decisions detected`
   - **Run query every:** 5 minutes
   - **Condition:** On each event when `StopCount` **increases above** `0`
   - **Action:** Send email to yourself
   - **Subject:** `FINDETECT STOP decision detected`
   - **Headline:** `STOP decisions detected in FINDETECT`
   - **Notes:** paste the dashboard link here (from **Share** > **Copy link** on the Decision Monitor dashboard)
   - **Context:** `StopCount`
4. Select **Create**.

The email notification links to the Activator rule by default. Pasting the dashboard link into **Notes** gives the recipient a one-click path to the Decision Monitor, where the recent review table shows the STOP/FLAG rows and **Drill through** opens the payment evidence.

Activator copies the tile query when the rule is created. Later changes to the dashboard do not update the existing rule; delete and recreate the rule from the tile if you change the STOP query.

### Optional: include the EventId in the alert email

If you want the email itself to name the STOP event, create an extra per-event STOP tile and rule:

**Tile query (Column chart, title: STOP events by EventId)**

```kusto
RealtimeDecisions
| where isnotnull(DecisionTime) and isnotempty(EventId)
| summarize arg_max(DecisionTime, *) by EventId
| where DecisionTime between (_startTime .. _endTime)
| where Decision == "STOP"
| project EventId, DecisionTime, StopFlag = 1
```

- Visual: Column chart, X column `EventId`, Y columns `StopFlag`
- Activator condition: **On each event grouped by** `EventId`, when `StopFlag` **is greater than** `0`
- In the email **Notes**, use `@EventId` and `@DecisionTime` from the property picker, plus the dashboard link

Keep the aggregate STOP tile and rule as the main alert if you only need one notification when the STOP count rises above zero.

## 8. Verify with a replay

1. Open the dashboard with the time range set to **Last 15 minutes** (or wider while testing).
2. Replay a known STOP payment with a new `EventId` using the local Fast Lane API and decision writer.
3. Wait for the next query run and check:
   - the STOP count tile increases;
   - the trend chart shows a STOP point;
   - the recent review table shows the row with `EventId`, `DecisionTime`, score, and reason codes;
   - right-click `EventId` > **Drill through** > **Decision evidence** shows the matching payment;
   - the alert email arrives with the dashboard link.
4. If something is missing:
   - **No rows in any tile:** check the dashboard time range and whether `RealtimeDecisions` has a recent `DecisionTime`. The 2022 `EventTime` is not used for the time filter.
   - **No rows in the review table but tiles have counts:** the table shows only `STOP` and `FLAG`, not `CONTINUE`.
   - **Evidence page is empty after drillthrough:** verify the same `EventId` exists in `UniqueCleanTransactions`; the left join intentionally returns the decision even if the Silver payment is missing, with payment columns empty.
   - **Set alert is disabled on the STOP tile:** make sure the tile uses the Stat visual and the query contains `where DecisionTime between (_startTime .. _endTime)` with no custom time range.
