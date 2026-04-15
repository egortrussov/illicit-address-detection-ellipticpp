# full_dataset_preparation.ipynb
# Complete pipeline for correcting Elliptic++ temporal split and generating wallet/user features

import pandas as pd
import numpy as np
from collections import defaultdict
from copy import deepcopy
import warnings
warnings.filterwarnings('ignore')

# ------------------------------
# 1. Load raw Elliptic++ data
# ------------------------------

DATA_DIR = "../dataset/Elliptic++ Dataset/"
OUT_DIR = "../dataset/custom/train_test_split/"

addr_tx = pd.read_csv(DATA_DIR + "AddrTx_edgelist.csv")          # (input_address, txId)
tx_addr = pd.read_csv(DATA_DIR + "TxAddr_edgelist.csv")          # (txId, output_address)
tx_features = pd.read_csv(DATA_DIR + "txs_features.csv")         # txId, fees, in_BTC_total, out_BTC_total, Time step
wallet_features = pd.read_csv(DATA_DIR + "wallets_features.csv") # address, Time step, btc_*, tx_cnt, ...
wallet_classes = pd.read_csv(DATA_DIR + "wallets_classes.csv")   # address, class (1=illicit,2=licit,3=unknown)

print("Raw data loaded.")
print(f"AddrTx: {addr_tx.shape}, TxAddr: {tx_addr.shape}, txs: {tx_features.shape}")
print(f"wallets_features: {wallet_features.shape}, classes: {wallet_classes.shape}")

# ------------------------------
# 2. Temporal split (non-intersecting wallets)
#    Cutoff time step = 40 (as in original Elliptic++ paper)
# ------------------------------

CUTOFF = 40

# Build full address -> time steps (from both input and output edges)
addr_to_ts_inp = addr_tx.merge(tx_features[["txId","Time step"]], on="txId", how="left")
addr_to_ts_inp = addr_to_ts_inp.rename(columns={"input_address": "addrId"})[["addrId","txId","Time step"]]

addr_to_ts_out = tx_addr.merge(tx_features[["txId","Time step"]], on="txId", how="left")
addr_to_ts_out = addr_to_ts_out.rename(columns={"output_address": "addrId"})[["addrId","txId","Time step"]]

addr_to_ts = pd.concat([addr_to_ts_inp, addr_to_ts_out], ignore_index=True).drop_duplicates(["addrId","txId"])

# Split: training wallets are those that appear ONLY in time steps <= CUTOFF
train_addrs = set(addr_to_ts[addr_to_ts["Time step"] <= CUTOFF]["addrId"].unique())
test_addrs = set(addr_to_ts[addr_to_ts["Time step"] > CUTOFF]["addrId"].unique())
# Ensure no overlap (but some wallets may appear in both periods – we remove them)
overlap = train_addrs & test_addrs
train_addrs = train_addrs - overlap
test_addrs = test_addrs - overlap

print(f"Train wallets: {len(train_addrs)}, Test wallets: {len(test_addrs)}")
print(f"Overlap removed: {len(overlap)} wallets appear in both periods")

# Filter wallet features accordingly
wallet_features_train = wallet_features[wallet_features["address"].isin(train_addrs) & (wallet_features["Time step"] <= CUTOFF)]
wallet_features_test  = wallet_features[wallet_features["address"].isin(test_addrs) & (wallet_features["Time step"] > CUTOFF)]

print(f"Train wallet-feature rows: {wallet_features_train.shape}, Test rows: {wallet_features_test.shape}")

# ------------------------------
# 3. User clustering (multi-input transactions)
# ------------------------------

# Build mapping txId -> list of input addresses
tx_inputs = defaultdict(list)
for _, row in addr_tx.iterrows():
    tx_inputs[row["txId"]].append(row["input_address"])

# Build undirected graph among addresses that appear together as inputs in the same tx
addr_neighbors = defaultdict(list)
for addrs in tx_inputs.values():
    if len(addrs) <= 1:
        continue
    for i in range(len(addrs)):
        for j in range(i+1, len(addrs)):
            addr_neighbors[addrs[i]].append(addrs[j])
            addr_neighbors[addrs[j]].append(addrs[i])

# DFS to find connected components (users)
used = defaultdict(bool)
addr_to_user = {}
current_user = 1

def dfs(node, uid):
    stack = [node]
    while stack:
        cur = stack.pop()
        if used[cur]:
            continue
        used[cur] = True
        addr_to_user[cur] = uid
        for nb in addr_neighbors[cur]:
            if not used[nb]:
                stack.append(nb)

for addr in set(addr_to_ts["addrId"]):
    if not used[addr]:
        dfs(addr, current_user)
        current_user += 1

print(f"Number of users: {current_user-1}")
print(f"Addresses mapped: {len(addr_to_user)}")

# Save addr -> user mapping
addr_user_df = pd.DataFrame({"addrId": list(addr_to_user.keys()), "userId": list(addr_to_user.values())})
addr_user_df.to_csv(OUT_DIR + "AddrUser.csv", index=False)

# ------------------------------
# 4. User-level features (from training period only, then test period similarly)
# ------------------------------

def compute_user_features(period_addrs, period_tx_ids, period_label="train"):
    """
    Compute user-level aggregated features for a given set of addresses and transactions.
    period_addrs: set of addresses active in this period
    period_tx_ids: set of transaction ids that belong to this period (time step <= CUTOFF for train, >CUTOFF for test)
    """
    # Filter addr->user mapping to those addresses
    user_addrs = addr_user_df[addr_user_df["addrId"].isin(period_addrs)]
    # For each user, count addresses
    user_addr_cnt = user_addrs.groupby("userId")["addrId"].nunique().reset_index().rename(columns={"addrId": "addr_cnt"})

    # Outgoing transactions (from user via input addresses)
    # We need: user -> list of txId where user appears as input
    addr_tx_period = addr_tx[addr_tx["input_address"].isin(period_addrs) & addr_tx["txId"].isin(period_tx_ids)]
    addr_tx_period = addr_tx_period.merge(addr_user_df, left_on="input_address", right_on="addrId")
    # Now (userId, txId) pairs
    user_tx_out = addr_tx_period[["userId","txId"]].drop_duplicates()
    user_out_tx_cnt = user_tx_out.groupby("userId")["txId"].nunique().reset_index().rename(columns={"txId": "out_tx_cnt"})

    # Incoming transactions (user via output addresses)
    tx_addr_period = tx_addr[tx_addr["output_address"].isin(period_addrs) & tx_addr["txId"].isin(period_tx_ids)]
    tx_addr_period = tx_addr_period.merge(addr_user_df, left_on="output_address", right_on="addrId")
    user_tx_in = tx_addr_period[["userId","txId"]].drop_duplicates()
    user_in_tx_cnt = user_tx_in.groupby("userId")["txId"].nunique().reset_index().rename(columns={"txId": "in_tx_cnt"})

    # User-to-user edges (from input to output addresses)
    # For each transaction, get input users and output users
    # Build a list of (input_user, output_user) per tx
    user_user_edges = []
    # For each transaction that has at least one input and one output in the period
    for txid in period_tx_ids:
        inputs = set(addr_tx[addr_tx["txId"]==txid]["input_address"])
        outputs = set(tx_addr[tx_addr["txId"]==txid]["output_address"])
        input_users = set(addr_user_df[addr_user_df["addrId"].isin(inputs)]["userId"])
        output_users = set(addr_user_df[addr_user_df["addrId"].isin(outputs)]["userId"])
        for iu in input_users:
            for ou in output_users:
                user_user_edges.append((iu, ou))
    user_user_df = pd.DataFrame(user_user_edges, columns=["inputUserId","outputUserId"]).drop_duplicates()
    # Count distinct incoming and outgoing user neighbours
    in_neighbors = user_user_df.groupby("outputUserId")["inputUserId"].nunique().reset_index().rename(columns={"outputUserId":"userId","inputUserId":"in_user_cnt"})
    out_neighbors = user_user_df.groupby("inputUserId")["outputUserId"].nunique().reset_index().rename(columns={"inputUserId":"userId","outputUserId":"out_user_cnt"})

    # BTC amounts sent and received (using transaction features)
    tx_features_period = tx_features[tx_features["txId"].isin(period_tx_ids)]
    # Outgoing BTC: sum of in_BTC_total per user (since user is input, they send BTC)
    user_out_btc = addr_tx_period.merge(tx_features_period[["txId","in_BTC_total"]], on="txId") \
                    .groupby("userId")["in_BTC_total"].sum().reset_index().rename(columns={"in_BTC_total":"btc_sent_total"})
    # Incoming BTC: sum of out_BTC_total per user (user receives)
    user_in_btc = tx_addr_period.merge(tx_features_period[["txId","out_BTC_total"]], on="txId") \
                   .groupby("userId")["out_BTC_total"].sum().reset_index().rename(columns={"out_BTC_total":"btc_received_total"})

    # Median amounts (per transaction) – we can compute from wallet_features aggregated later, but for simplicity:
    # We'll use the wallet-level per-time-step data to compute user medians.
    # Alternatively, compute from per-transaction values.
    # Here we compute median of transaction amounts per user.
    user_out_amt_per_tx = addr_tx_period.merge(tx_features_period[["txId","in_BTC_total"]], on="txId") \
                            .groupby(["userId","txId"])["in_BTC_total"].first().reset_index()
    user_btc_sent_median = user_out_amt_per_tx.groupby("userId")["in_BTC_total"].median().reset_index().rename(columns={"in_BTC_total":"btc_sent_median"})
    user_in_amt_per_tx = tx_addr_period.merge(tx_features_period[["txId","out_BTC_total"]], on="txId") \
                           .groupby(["userId","txId"])["out_BTC_total"].first().reset_index()
    user_btc_received_median = user_in_amt_per_tx.groupby("userId")["out_BTC_total"].median().reset_index().rename(columns={"out_BTC_total":"btc_received_median"})

    # Active time steps (from wallet_features per time step)
    user_time_steps = wallet_features[wallet_features["address"].isin(period_addrs) & (wallet_features["Time step"].isin(period_tx_ids.map(lambda t: tx_features[tx_features["txId"]==t]["Time step"].iloc[0]) if not period_tx_ids else []))]
    # Simpler: get time steps from transactions where user participated
    user_ts_out = addr_tx_period.merge(tx_features[["txId","Time step"]], on="txId")[["userId","Time step"]].drop_duplicates()
    user_ts_in = tx_addr_period.merge(tx_features[["txId","Time step"]], on="txId")[["userId","Time step"]].drop_duplicates()
    user_ts = pd.concat([user_ts_out, user_ts_in]).drop_duplicates()
    user_active_ts_cnt = user_ts.groupby("userId")["Time step"].nunique().reset_index().rename(columns={"Time step":"active_ts_cnt"})

    # Gini coefficient of time steps (inequality of activity across time)
    def gini(x):
        if len(x) < 2 or x.sum() == 0:
            return 0.0
        x = np.sort(x)
        n = len(x)
        cumsum = np.cumsum(x).sum()
        return (2 * cumsum) / (n * x.sum()) - (n+1)/n
    user_ts_gini = user_ts.groupby("userId")["Time step"].apply(lambda ts: gini(ts.value_counts().values)).reset_index().rename(columns={"Time step":"activity_gini"})

    # Fee analysis: ratio of transaction fee to time-step average fee
    tx_fees = tx_features_period[["txId","fees","Time step"]]
    ts_avg_fee = tx_fees.groupby("Time step")["fees"].mean().to_dict()
    def fee_ratio(row):
        return row["fees"] / ts_avg_fee.get(row["Time step"], 1.0)
    tx_fees["fee_ratio"] = tx_fees.apply(fee_ratio, axis=1)
    # User fee ratios (mean, min, max) via outgoing transactions (user as input)
    user_fees = addr_tx_period.merge(tx_fees[["txId","fee_ratio"]], on="txId")[["userId","fee_ratio"]]
    user_fee_stats = user_fees.groupby("userId")["fee_ratio"].agg(["mean","min","max"]).reset_index().rename(columns={"mean":"fee_ratio_mean","min":"fee_ratio_min","max":"fee_ratio_max"})

    # Integer fee flags (whether fee is integer in satoshis)
    # We use whole_fee_5: fee * 1e5 is integer (5 decimal places)
    tx_fees["whole_fee_5"] = (np.floor(tx_fees["fees"] * 1e5) == tx_fees["fees"] * 1e5).astype(int)
    user_whole_fee = addr_tx_period.merge(tx_fees[["txId","whole_fee_5"]], on="txId").groupby("userId")["whole_fee_5"].sum().reset_index().rename(columns={"whole_fee_5":"whole_fee_5_cnt"})

    # Exchange interaction flag: if user has transacted with an exchange wallet.
    # Exchange wallets are defined as those with >100 incoming and >100 outgoing neighbours.
    # We'll compute this globally (over all time) for simplicity, but could be period-specific.
    # Compute address degree (in+out) from full data.
    addr_degree = {}
    for _, row in addr_tx.iterrows():
        addr_degree[row["input_address"]] = addr_degree.get(row["input_address"], 0) + 1
    for _, row in tx_addr.iterrows():
        addr_degree[row["output_address"]] = addr_degree.get(row["output_address"], 0) + 1
    exchange_addrs = {addr for addr, deg in addr_degree.items() if deg > 100}
    # Mark users that have at least one address that is an exchange
    user_exchange = addr_user_df[addr_user_df["addrId"].isin(exchange_addrs)]["userId"].unique()
    user_exchange_flag = pd.DataFrame({"userId": user_exchange, "exchange_interaction": 1})
    # Merge with all users (fill 0)
    all_users = pd.DataFrame({"userId": range(1, current_user)})
    user_exchange_flag = all_users.merge(user_exchange_flag, on="userId", how="left").fillna(0)

    # Merge all user features
    user_features = user_addr_cnt
    for df in [user_out_tx_cnt, user_in_tx_cnt, in_neighbors, out_neighbors, user_out_btc, user_in_btc,
               user_btc_sent_median, user_btc_received_median, user_active_ts_cnt, user_ts_gini,
               user_fee_stats, user_whole_fee, user_exchange_flag]:
        user_features = user_features.merge(df, on="userId", how="left").fillna(0)

    # Add class label (min class among user's wallets, because if any wallet is illicit -> user illicit)
    user_classes = addr_user_df.merge(wallet_classes[["address","class"]], left_on="addrId", right_on="address", how="left")
    user_min_class = user_classes.groupby("userId")["class"].min().reset_index().rename(columns={"class":"user_class"})
    user_features = user_features.merge(user_min_class, on="userId", how="left")
    user_features["user_class"] = user_features["user_class"].fillna(3)  # unknown if no class info

    return user_features

# Compute for training period
train_tx_ids = set(tx_features[tx_features["Time step"] <= CUTOFF]["txId"])
train_addrs_set = train_addrs
user_features_train = compute_user_features(train_addrs_set, train_tx_ids, "train")
user_features_train.to_csv(OUT_DIR + "users_features__train.csv", index=False)

# Compute for test period
test_tx_ids = set(tx_features[tx_features["Time step"] > CUTOFF]["txId"])
test_addrs_set = test_addrs
user_features_test = compute_user_features(test_addrs_set, test_tx_ids, "test")
user_features_test.to_csv(OUT_DIR + "users_features__test.csv", index=False)

print("User-level features saved.")

# ------------------------------
# 5. Wallet-level features (per time step) with corrected temporal split
# ------------------------------

# We already have wallet_features_train and wallet_features_test.
# But we need to add new features: Gini coefficient of time steps, fee ratios, integer fee flags, etc.

def add_wallet_features(df, period_tx_ids, period_addrs):
    """
    Add extra features to wallet_features DataFrame (per time step).
    df: wallet_features with columns [address, Time step, ...original features]
    """
    # Gini coefficient of time steps (per wallet)
    ts_counts = df.groupby("address")["Time step"].value_counts().reset_index(name="count")
    gini_per_wallet = ts_counts.groupby("address")["count"].apply(lambda x: gini(x.values)).reset_index(name="wallet_ts_gini")
    df = df.merge(gini_per_wallet, on="address", how="left")

    # Fee ratios: need transaction-level fees per wallet per time step
    # For each wallet, we need the fees from transactions where it participated.
    # Use addr_tx and tx_addr to link wallet to txId, then join tx_features.
    # We'll compute per time step average fee and then wallet's transaction fee ratio.
    tx_fees_period = tx_features[tx_features["txId"].isin(period_tx_ids)][["txId","fees","Time step"]]
    ts_avg_fee = tx_fees_period.groupby("Time step")["fees"].mean().to_dict()
    tx_fees_period["fee_ratio"] = tx_fees_period.apply(lambda r: r["fees"] / ts_avg_fee.get(r["Time step"], 1.0), axis=1)

    # For outgoing transactions (wallet as input)
    out_tx = addr_tx[addr_tx["input_address"].isin(period_addrs) & addr_tx["txId"].isin(period_tx_ids)]
    out_tx = out_tx.merge(tx_fees_period[["txId","fee_ratio"]], on="txId")
    out_fee_ratio = out_tx.groupby(["input_address","Time step"])["fee_ratio"].mean().reset_index()
    out_fee_ratio = out_fee_ratio.rename(columns={"input_address":"address","fee_ratio":"out_fee_ratio_mean"})
    # For incoming transactions (wallet as output)
    in_tx = tx_addr[tx_addr["output_address"].isin(period_addrs) & tx_addr["txId"].isin(period_tx_ids)]
    in_tx = in_tx.merge(tx_fees_period[["txId","fee_ratio"]], on="txId")
    in_fee_ratio = in_tx.groupby(["output_address","Time step"])["fee_ratio"].mean().reset_index()
    in_fee_ratio = in_fee_ratio.rename(columns={"output_address":"address","fee_ratio":"in_fee_ratio_mean"})

    # Integer fee flags (whole_fee_5) per wallet per time step
    out_whole = addr_tx[addr_tx["input_address"].isin(period_addrs) & addr_tx["txId"].isin(period_tx_ids)]
    out_whole = out_whole.merge(tx_fees_period[["txId","whole_fee_5"]], on="txId")
    out_whole_cnt = out_whole.groupby(["input_address","Time step"])["whole_fee_5"].sum().reset_index().rename(columns={"input_address":"address","whole_fee_5":"out_whole_fee_5_cnt"})
    in_whole = tx_addr[tx_addr["output_address"].isin(period_addrs) & tx_addr["txId"].isin(period_tx_ids)]
    in_whole = in_whole.merge(tx_fees_period[["txId","whole_fee_5"]], on="txId")
    in_whole_cnt = in_whole.groupby(["output_address","Time step"])["whole_fee_5"].sum().reset_index().rename(columns={"output_address":"address","whole_fee_5":"in_whole_fee_5_cnt"})

    # Merge all new features
    df = df.merge(out_fee_ratio, on=["address","Time step"], how="left").fillna(0)
    df = df.merge(in_fee_ratio, on=["address","Time step"], how="left").fillna(0)
    df = df.merge(out_whole_cnt, on=["address","Time step"], how="left").fillna(0)
    df = df.merge(in_whole_cnt, on=["address","Time step"], how="left").fillna(0)

    # Add class label
    df = df.merge(wallet_classes, left_on="address", right_on="address", how="left")
    df["class"] = df["class"].fillna(3)  # unknown

    return df

wallet_features_train_aug = add_wallet_features(wallet_features_train, train_tx_ids, train_addrs_set)
wallet_features_test_aug = add_wallet_features(wallet_features_test, test_tx_ids, test_addrs_set)

# Save per-time-step wallet features
wallet_features_train_aug.to_csv(OUT_DIR + "wallets_features__train.csv", index=False)
wallet_features_test_aug.to_csv(OUT_DIR + "wallets_features__test.csv", index=False)

# Also create aggregated wallet features (one row per wallet, aggregating over time steps)
def aggregate_wallet_features(df):
    # Drop time step and aggregate numeric columns
    agg_cols = [c for c in df.columns if c not in ["address","Time step","class"]]
    agg = df.groupby("address").agg({col: "sum" if col not in ["median","gini","ratio","mean"] else "mean" for col in agg_cols}).reset_index()
    # For class, take min (if any illicit -> illicit)
    class_agg = df.groupby("address")["class"].min().reset_index()
    agg = agg.merge(class_agg, on="address")
    return agg

wallet_agg_train = aggregate_wallet_features(wallet_features_train_aug)
wallet_agg_test = aggregate_wallet_features(wallet_features_test_aug)

wallet_agg_train.to_csv(OUT_DIR + "wallets_features_agg__train.csv", index=False)
wallet_agg_test.to_csv(OUT_DIR + "wallets_features_agg__test.csv", index=False)

print("All datasets prepared successfully.")
print(f"Train wallets (aggregated): {wallet_agg_train.shape}, Test wallets: {wallet_agg_test.shape}")
print(f"Train users: {user_features_train.shape}, Test users: {user_features_test.shape}")
