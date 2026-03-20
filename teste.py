import streamlit as st
import pandas as pd
import numpy as np
import re

st.set_page_config(page_title="Surveillance Energia", layout="wide")

MONTH_MAP_PT = {
    "JAN": 1, "FEV": 2, "MAR": 3, "ABR": 4, "MAI": 5, "JUN": 6,
    "JUL": 7, "AGO": 8, "SET": 9, "OUT": 10, "NOV": 11, "DEZ": 12
}
MONTH_REGEX_PT = r"(JAN|FEV|MAR|ABR|MAI|JUN|JUL|AGO|SET|OUT|NOV|DEZ)"


# =========================================================
# Helpers gerais
# =========================================================
def _to_datetime(s):
    return pd.to_datetime(s, errors="coerce", utc=False)


def parse_asset(asset):
    """
    Exemplo esperado:
    SUL CON MEN ABR/26
    [submercado] [tipo] [tenor] [periodo]
    """
    if asset is None or (isinstance(asset, float) and np.isnan(asset)):
        return None, None, None, None, None

    s = str(asset).strip().upper()
    parts = re.split(r"\s+", s)

    if len(parts) < 4:
        return None, None, None, None, None

    submarket, energy_type, tenor = parts[0], parts[1], parts[2]
    period_token = parts[3]

    m = re.match(rf"^{MONTH_REGEX_PT}/(\d{{2}}|\d{{4}})$", period_token)
    if not m:
        return submarket, energy_type, tenor, None, period_token

    mon_abbr = period_token.split("/")[0]
    y = period_token.split("/")[1]
    year = int(y) if len(y) == 4 else 2000 + int(y)
    month = MONTH_MAP_PT.get(mon_abbr)

    delivery_period = f"{year:04d}-{month:02d}" if month else None
    return submarket, energy_type, tenor, delivery_period, period_token


def enrich_asset(df, asset_col="asset"):
    parsed = df[asset_col].apply(parse_asset)
    df[["submarket", "energy_type", "tenor", "delivery_period", "period_label"]] = pd.DataFrame(
        parsed.tolist(), index=df.index
    )

    df["delivery_period"] = df["delivery_period"].fillna(
        df["ts"].dt.to_period("M").astype(str)
    )

    df["product_key"] = df.apply(
        lambda r: f"{r['submarket']} {r['energy_type']} {r['tenor']}"
        if pd.notna(r["submarket"])
        else str(r[asset_col]).upper(),
        axis=1
    )
    return df


# =========================================================
# MONEY PASS
# =========================================================
def load_money_pass(uploaded_file):
    name = uploaded_file.name.lower()
    df = pd.read_parquet(uploaded_file) if name.endswith(".parquet") else pd.read_csv(uploaded_file)
    df.columns = [c.strip() for c in df.columns]

    required = {"ts", "asset", "agent_id", "counterparty_id", "side", "mwmed", "price"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Faltando colunas obrigatórias: {sorted(missing)}")

    df["ts"] = _to_datetime(df["ts"])
    if df["ts"].isna().any():
        raise ValueError("Coluna 'ts' inválida.")

    df["mwmed"] = pd.to_numeric(df["mwmed"], errors="coerce")
    df["price"] = pd.to_numeric(df["price"], errors="coerce")

    df["side"] = (
        df["side"]
        .astype(str)
        .str.upper()
        .str.strip()
        .replace({"B": "BUY", "S": "SELL"})
    )

    df = df[df["side"].isin(["BUY", "SELL"])].copy()
    df = enrich_asset(df)
    df["notional"] = df["mwmed"] * df["price"]

    for col in ["passive_order_ts", "aggressive_order_ts"]:
        if col in df.columns:
            df[col] = _to_datetime(df[col])

    for col in ["passive_order_mwmed", "aggressive_order_mwmed"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def build_roundtrips(df, max_swing_days):
    keys = ["agent_id", "counterparty_id", "product_key", "delivery_period"]
    rows = []

    for k, g in df.sort_values("ts").groupby(keys, sort=False):
        ag, cpty, prodkey, deliv = k
        open_buys = []
        open_sells = []

        for _, tr in g.sort_values("ts").iterrows():
            side = tr["side"]
            mwmed = float(tr["mwmed"]) if pd.notna(tr["mwmed"]) else 0.0
            price = float(tr["price"]) if pd.notna(tr["price"]) else 0.0
            ts = tr["ts"]

            if mwmed <= 0 or price <= 0:
                continue

            if side == "BUY":
                remaining = mwmed
                while remaining > 1e-9 and open_sells:
                    lot = open_sells[0]
                    matched = min(remaining, lot["mwmed"])
                    pnl = (lot["price"] - price) * matched
                    days = abs((ts.date() - lot["ts"].date()).days)

                    if days <= max_swing_days:
                        rows.append({
                            "agent_id": ag,
                            "counterparty_id": cpty,
                            "product_key": prodkey,
                            "delivery_period": deliv,
                            "open_ts": lot["ts"],
                            "close_ts": ts,
                            "open_side": "SELL",
                            "close_side": "BUY",
                            "mwmed": matched,
                            "open_price": lot["price"],
                            "close_price": price,
                            "pnl": pnl,
                            "abs_pnl": abs(pnl),
                            "duration_sec": (ts - lot["ts"]).total_seconds(),
                            "is_same_day": ts.date() == lot["ts"].date(),
                        })

                    lot["mwmed"] -= matched
                    remaining -= matched
                    if lot["mwmed"] <= 1e-9:
                        open_sells.pop(0)

                if remaining > 1e-9:
                    open_buys.append({"ts": ts, "mwmed": remaining, "price": price})

            else:
                remaining = mwmed
                while remaining > 1e-9 and open_buys:
                    lot = open_buys[0]
                    matched = min(remaining, lot["mwmed"])
                    pnl = (price - lot["price"]) * matched
                    days = abs((ts.date() - lot["ts"].date()).days)

                    if days <= max_swing_days:
                        rows.append({
                            "agent_id": ag,
                            "counterparty_id": cpty,
                            "product_key": prodkey,
                            "delivery_period": deliv,
                            "open_ts": lot["ts"],
                            "close_ts": ts,
                            "open_side": "BUY",
                            "close_side": "SELL",
                            "mwmed": matched,
                            "open_price": lot["price"],
                            "close_price": price,
                            "pnl": pnl,
                            "abs_pnl": abs(pnl),
                            "duration_sec": (ts - lot["ts"]).total_seconds(),
                            "is_same_day": ts.date() == lot["ts"].date(),
                        })

                    lot["mwmed"] -= matched
                    remaining -= matched
                    if lot["mwmed"] <= 1e-9:
                        open_buys.pop(0)

                if remaining > 1e-9:
                    open_sells.append({"ts": ts, "mwmed": remaining, "price": price})

    return pd.DataFrame(rows)


def compute_mp_indicators(df_tx, df_round):
    ag_total = df_tx.groupby("agent_id")["notional"].sum().rename("agent_total_notional")
    ag_cpty = df_tx.groupby(["agent_id", "counterparty_id"])["notional"].sum().rename("agent_cpty_notional")
    conc = (ag_cpty / ag_total).rename("counterparty_concentration").reset_index()

    if df_round.empty:
        return conc.assign(
            n_roundtrips=0,
            pnl_sum=0.0,
            abs_pnl_sum=0.0,
            hit_rate=np.nan,
            error_rate=np.nan,
            avg_duration_sec=np.nan,
            same_day_share=np.nan
        )

    agg = df_round.groupby(["agent_id", "counterparty_id"]).agg(
        n_roundtrips=("pnl", "size"),
        pnl_sum=("pnl", "sum"),
        abs_pnl_sum=("abs_pnl", "sum"),
        hit_rate=("pnl", lambda s: (s > 0).mean()),
        error_rate=("pnl", lambda s: (s < 0).mean()),
        avg_duration_sec=("duration_sec", "mean"),
        same_day_share=("is_same_day", "mean")
    ).reset_index()

    out = conc.merge(agg, on=["agent_id", "counterparty_id"], how="left")

    if {"passive_order_ts", "aggressive_order_ts"}.issubset(df_tx.columns):
        dt = df_tx.dropna(subset=["passive_order_ts", "aggressive_order_ts"]).copy()
        dt["perm_sec"] = (dt["aggressive_order_ts"] - dt["passive_order_ts"]).dt.total_seconds().clip(lower=0)
        tmp = dt.groupby(["agent_id", "counterparty_id"]).agg(avg_perm_sec=("perm_sec", "mean")).reset_index()
        out = out.merge(tmp, on=["agent_id", "counterparty_id"], how="left")

    if {"passive_order_mwmed", "aggressive_order_mwmed"}.issubset(df_tx.columns):
        sz = df_tx.dropna(subset=["passive_order_mwmed", "aggressive_order_mwmed"]).copy()
        mn = np.minimum(sz["passive_order_mwmed"], sz["aggressive_order_mwmed"])
        mx = np.maximum(sz["passive_order_mwmed"], sz["aggressive_order_mwmed"])
        sz["size_indicator"] = np.where(mx > 0, mn / mx, np.nan)
        tmp = sz.groupby(["agent_id", "counterparty_id"]).agg(size_indicator=("size_indicator", "mean")).reset_index()
        out = out.merge(tmp, on=["agent_id", "counterparty_id"], how="left")

    return out


def score_mp(ind, cfg):
    df = ind.copy()

    if "avg_perm_sec" in df.columns:
        df["time_indicator"] = np.clip(df["avg_perm_sec"] / float(cfg["time_max_sec"]), 0, 1)

    df["flag_conc"] = df["counterparty_concentration"].fillna(0) >= cfg["min_concentration"]
    df["flag_abs_pnl"] = df["abs_pnl_sum"].fillna(0) >= cfg["min_abs_pnl"]
    df["flag_hit"] = df["hit_rate"].fillna(0) >= cfg["min_hit_rate"]
    df["flag_n"] = df["n_roundtrips"].fillna(0) >= cfg["min_roundtrips"]

    if "time_indicator" in df.columns:
        df["flag_time"] = df["time_indicator"].fillna(1) <= cfg["max_time_indicator"]
    else:
        df["flag_time"] = False

    if "size_indicator" in df.columns:
        df["flag_size"] = df["size_indicator"].fillna(0) >= cfg["min_size_indicator"]
    else:
        df["flag_size"] = False

    flags = ["flag_conc", "flag_abs_pnl", "flag_hit", "flag_n", "flag_time", "flag_size"]
    df["score"] = df[flags].sum(axis=1)
    df["is_alert"] = df["score"] >= cfg["min_score"]

    return df.sort_values(["is_alert", "score", "abs_pnl_sum"], ascending=[False, False, False])


# =========================================================
# SPOOFING / LAYERING
# =========================================================
def load_order_events(uploaded_file):
    name = uploaded_file.name.lower()
    df = pd.read_parquet(uploaded_file) if name.endswith(".parquet") else pd.read_csv(uploaded_file)
    df.columns = [c.strip() for c in df.columns]

    required = {"ts", "asset", "agent_id", "order_id", "side", "event_type", "price", "mwmed"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Para spoofing/layering faltam colunas: {sorted(missing)}")

    df["ts"] = _to_datetime(df["ts"])
    df["mwmed"] = pd.to_numeric(df["mwmed"], errors="coerce")
    df["price"] = pd.to_numeric(df["price"], errors="coerce")

    df["side"] = (
        df["side"]
        .astype(str)
        .str.upper()
        .str.strip()
        .replace({"B": "BUY", "S": "SELL"})
    )

    df["event_type"] = (
        df["event_type"]
        .astype(str)
        .str.upper()
        .str.strip()
        .replace({
            "NEW": "INSERT",
            "ADD": "INSERT",
            "I": "INSERT",
            "M": "MODIFY",
            "U": "MODIFY",
            "C": "CANCEL",
            "X": "CANCEL",
            "T": "TRADE",
            "EXECUTE": "TRADE"
        })
    )

    for col in [
        "book_share", "size_benchmark", "trade_mwmed", "pre_best_bid",
        "pre_best_ask", "level", "trade_price"
    ]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return enrich_asset(df)


def _events_after(g, start_ts, secs):
    end_ts = start_ts + pd.Timedelta(seconds=secs)
    return g[(g["ts"] >= start_ts) & (g["ts"] <= end_ts)].copy()


def detect_spoofing_cycles(df, lookahead_sec, expressive_mult, min_book_share):
    rows = []

    for (agent_id, product_key, delivery_period), g in df.sort_values("ts").groupby(
        ["agent_id", "product_key", "delivery_period"], sort=False
    ):
        inserts = g[g["event_type"].isin(["INSERT", "MODIFY"])].copy()

        if "size_benchmark" not in inserts.columns:
            inserts["size_benchmark"] = np.nan
        if "book_share" not in inserts.columns:
            inserts["book_share"] = np.nan

        inserts["size_ratio"] = inserts["mwmed"] / inserts["size_benchmark"].replace(0, np.nan)

        expressive = inserts[
            (inserts["size_ratio"].fillna(0) >= expressive_mult) |
            (inserts["book_share"].fillna(0) >= min_book_share)
        ].copy()

        for _, art in expressive.iterrows():
            desired_side = "SELL" if art["side"] == "BUY" else "BUY"
            after = _events_after(g, art["ts"], lookahead_sec)

            trades = after[(after["event_type"] == "TRADE") & (after["side"] == desired_side)]
            cancels = after[
                (after["event_type"].isin(["CANCEL", "MODIFY"])) &
                (after["order_id"] == art["order_id"])
            ]

            if trades.empty or cancels.empty:
                continue

            first_trade = trades.sort_values("ts").iloc[0]
            first_cancel = cancels.sort_values("ts").iloc[0]

            potential_gain = np.nan
            if {"pre_best_bid", "pre_best_ask", "trade_price"}.issubset(after.columns):
                qty = float(first_trade.get("trade_mwmed", first_trade["mwmed"]))
                if desired_side == "SELL" and pd.notna(first_trade.get("pre_best_bid")) and pd.notna(first_trade.get("trade_price")):
                    potential_gain = (first_trade["trade_price"] - first_trade["pre_best_bid"]) * qty
                elif desired_side == "BUY" and pd.notna(first_trade.get("pre_best_ask")) and pd.notna(first_trade.get("trade_price")):
                    potential_gain = (first_trade["pre_best_ask"] - first_trade["trade_price"]) * qty

            rows.append({
                "alert_type": "Spoofing",
                "agent_id": agent_id,
                "asset": art["asset"],
                "product_key": product_key,
                "delivery_period": delivery_period,
                "artificial_order_id": art["order_id"],
                "artificial_side": art["side"],
                "desired_trade_side": desired_side,
                "artificial_ts": art["ts"],
                "trade_ts": first_trade["ts"],
                "cancel_ts": first_cancel["ts"],
                "artificial_mwmed": art["mwmed"],
                "size_benchmark": art.get("size_benchmark", np.nan),
                "size_ratio": art.get("size_ratio", np.nan),
                "book_share": art.get("book_share", np.nan),
                "trade_mwmed": first_trade.get("trade_mwmed", first_trade["mwmed"]),
                "trade_price": first_trade.get("trade_price", first_trade["price"]),
                "potential_gain": potential_gain,
                "lifetime_ms": (first_cancel["ts"] - art["ts"]).total_seconds() * 1000,
                "has_trade": True,
                "has_cancel": True,
            })

    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values(["potential_gain", "size_ratio"], ascending=[False, False])
    return out


def detect_layering_cycles(df, lookahead_sec, min_layers, min_book_share):
    rows = []

    for (agent_id, product_key, delivery_period), g in df.sort_values("ts").groupby(
        ["agent_id", "product_key", "delivery_period"], sort=False
    ):
        starts = g[g["event_type"].isin(["INSERT", "MODIFY"])].sort_values("ts")

        for _, start in starts.iterrows():
            after = _events_after(g, start["ts"], lookahead_sec)
            side_art = start["side"]
            desired_side = "SELL" if side_art == "BUY" else "BUY"

            candidate = after[
                (after["event_type"].isin(["INSERT", "MODIFY"])) &
                (after["side"] == side_art) &
                (after["agent_id"] == agent_id)
            ].copy()

            if "book_share" not in candidate.columns:
                candidate["book_share"] = np.nan

            if "level" in candidate.columns:
                candidate = candidate[candidate["level"].fillna(999) <= 3]

            n_layers = candidate["price"].nunique()
            share_ok = candidate["book_share"].fillna(0).max() >= min_book_share

            trades = after[(after["event_type"] == "TRADE") & (after["side"] == desired_side)]
            cancels = after[
                (after["event_type"].isin(["CANCEL", "MODIFY"])) &
                (after["side"] == side_art)
            ]

            if n_layers < min_layers or trades.empty or cancels.empty or not share_ok:
                continue

            first_trade = trades.sort_values("ts").iloc[0]
            first_cancel = cancels.sort_values("ts").iloc[0]

            potential_gain = np.nan
            if {"pre_best_bid", "pre_best_ask", "trade_price"}.issubset(after.columns):
                qty = float(first_trade.get("trade_mwmed", first_trade["mwmed"]))
                if desired_side == "SELL" and pd.notna(first_trade.get("pre_best_bid")) and pd.notna(first_trade.get("trade_price")):
                    potential_gain = (first_trade["trade_price"] - first_trade["pre_best_bid"]) * qty
                elif desired_side == "BUY" and pd.notna(first_trade.get("pre_best_ask")) and pd.notna(first_trade.get("trade_price")):
                    potential_gain = (first_trade["pre_best_ask"] - first_trade["trade_price"]) * qty

            rows.append({
                "alert_type": "Layering",
                "agent_id": agent_id,
                "asset": start["asset"],
                "product_key": product_key,
                "delivery_period": delivery_period,
                "artificial_side": side_art,
                "desired_trade_side": desired_side,
                "start_ts": start["ts"],
                "trade_ts": first_trade["ts"],
                "cancel_ts": first_cancel["ts"],
                "n_layers": n_layers,
                "max_book_share": candidate["book_share"].fillna(0).max(),
                "layer_total_mwmed": candidate["mwmed"].sum(),
                "trade_mwmed": first_trade.get("trade_mwmed", first_trade["mwmed"]),
                "trade_price": first_trade.get("trade_price", first_trade["price"]),
                "potential_gain": potential_gain,
                "lifetime_ms": (first_cancel["ts"] - start["ts"]).total_seconds() * 1000,
                "has_trade": True,
                "has_cancel": True,
            })

    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values(["potential_gain", "n_layers"], ascending=[False, False])
    return out


def score_book_alerts(df, cfg, mode):
    if df.empty:
        return df

    out = df.copy()

    if mode == "Spoofing":
        out["flag_size"] = out["size_ratio"].fillna(0) >= cfg["expressive_mult"]
        out["flag_share"] = out["book_share"].fillna(0) >= cfg["min_book_share"]
        flags = ["flag_size", "flag_share"]
    else:
        out["flag_layers"] = out["n_layers"].fillna(0) >= cfg["min_layers"]
        out["flag_share"] = out["max_book_share"].fillna(0) >= cfg["min_book_share"]
        flags = ["flag_layers", "flag_share"]

    out["flag_trade"] = out["has_trade"].fillna(False)
    out["flag_cancel"] = out["has_cancel"].fillna(False)
    out["flag_lifetime"] = out["lifetime_ms"].fillna(np.inf) <= cfg["max_lifetime_ms"]
    out["flag_gain"] = out["potential_gain"].fillna(0) >= cfg["min_potential_gain"]

    flags += ["flag_trade", "flag_cancel", "flag_lifetime", "flag_gain"]

    out["score"] = out[flags].sum(axis=1)
    out["is_alert"] = out["score"] >= cfg["min_score"]

    return out.sort_values(["is_alert", "score", "potential_gain"], ascending=[False, False, False])


# =========================================================
# UI
# =========================================================
st.title("Surveillance • Energia")

page = st.sidebar.radio("Módulo", ["Money Pass", "Spoofing / Layering"])

if page == "Money Pass":
    with st.sidebar:
        max_swing_days = st.number_input("Janela máxima (dias)", 0, 60, 10, 1)
        min_roundtrips = st.number_input("Mínimo de roundtrips", 1, 1000, 3, 1)
        min_concentration = st.slider("Concentração mínima", 0.0, 1.0, 0.70, 0.01)
        min_abs_pnl = st.number_input("Materialidade mínima (R$)", 0.0, 200000.0, 200000.0, 25000.0)
        min_hit_rate = st.slider("Índice de acerto mínimo", 0.0, 1.0, 0.80, 0.01)
        time_max_sec = st.number_input("Normalização do tempo", 1, 3600, 3600, 60)
        max_time_indicator = st.slider("Tempo máximo (indicador)", 0.0, 1.0, 0.20, 0.01)
        min_size_indicator = st.slider("Tamanho mínimo (indicador)", 0.0, 1.0, 0.90, 0.01)
        min_score = st.selectbox("Score mínimo", [2, 3, 4, 5, 6], index=2)

    uploaded = st.file_uploader(
        "Suba CSV/Parquet de transações",
        type=["csv", "parquet"],
        key="mp"
    )

    if not uploaded:
        st.info("Envie uma base de transações para usar o módulo Money Pass.")
    else:
        tx = load_money_pass(uploaded)
        roundtrips = build_roundtrips(tx, max_swing_days)
        ind = compute_mp_indicators(tx, roundtrips)

        cfg = dict(
            min_concentration=float(min_concentration),
            min_abs_pnl=float(min_abs_pnl),
            min_hit_rate=float(min_hit_rate),
            min_roundtrips=int(min_roundtrips),
            time_max_sec=float(time_max_sec),
            max_time_indicator=float(max_time_indicator),
            min_size_indicator=float(min_size_indicator),
            min_score=int(min_score),
        )

        scored = score_mp(ind, cfg)

        st.success(f"Transações carregadas: {len(tx):,}")

        st.subheader("Amostra")
        st.dataframe(tx.head(50), use_container_width=True)

        st.subheader("Roundtrips")
        st.dataframe(roundtrips.head(50), use_container_width=True)

        st.subheader("Ranking")
        st.dataframe(scored.head(300), use_container_width=True)

else:
    with st.sidebar:
        lookahead_sec = st.number_input("Janela do ciclo (segundos)", 1, 300, 10, 1)
        expressive_mult = st.number_input("Múltiplo mínimo vs benchmark (spoofing)", 1.0, 50.0, 5.0, 0.5)
        min_book_share = st.slider("Participação mínima no livro", 0.0, 1.0, 0.20, 0.01)
        max_lifetime_ms = st.number_input("Tempo máximo de vida da oferta artificial (ms)", 1, 100000, 1500, 100)
        min_potential_gain = st.number_input("Ganho potencial mínimo (R$)", 0.0, 100000000.0, 5000.0, 500.0)
        min_layers = st.number_input("Mínimo de camadas (layering)", 2, 20, 2, 1)
        min_score_book = st.selectbox("Score mínimo", [2, 3, 4, 5, 6], index=2)

    uploaded = st.file_uploader(
        "Suba CSV/Parquet de eventos de ordens/livro",
        type=["csv", "parquet"],
        key="book"
    )

    st.markdown(
        "**Colunas mínimas:** `ts, asset, agent_id, order_id, side, event_type, price, mwmed`  \n"
        "**Colunas opcionais recomendadas:** `size_benchmark, book_share, level, trade_mwmed, trade_price, pre_best_bid, pre_best_ask`"
    )

    if not uploaded:
        st.info("Envie uma base de eventos de ordens/livro para usar Spoofing / Layering.")
    else:
        orders = load_order_events(uploaded)

        cfg = dict(
            lookahead_sec=int(lookahead_sec),
            expressive_mult=float(expressive_mult),
            min_book_share=float(min_book_share),
            max_lifetime_ms=float(max_lifetime_ms),
            min_potential_gain=float(min_potential_gain),
            min_layers=int(min_layers),
            min_score=int(min_score_book),
        )

        spoof = detect_spoofing_cycles(
            orders,
            cfg["lookahead_sec"],
            cfg["expressive_mult"],
            cfg["min_book_share"]
        )
        spoof_scored = score_book_alerts(spoof, cfg, "Spoofing") if not spoof.empty else spoof

        layering = detect_layering_cycles(
            orders,
            cfg["lookahead_sec"],
            cfg["min_layers"],
            cfg["min_book_share"]
        )
        layering_scored = score_book_alerts(layering, cfg, "Layering") if not layering.empty else layering

        t1, t2, t3 = st.tabs(["Amostra eventos", "Spoofing", "Layering"])

        with t1:
            st.success(f"Eventos carregados: {len(orders):,}")
            st.dataframe(orders.head(100), use_container_width=True)

        with t2:
            if spoof_scored.empty:
                st.warning("Nenhum ciclo de spoofing encontrado com os parâmetros atuais.")
            else:
                st.metric("Alertas", int(spoof_scored["is_alert"].sum()))
                st.dataframe(spoof_scored.head(200), use_container_width=True)

        with t3:
            if layering_scored.empty:
                st.warning("Nenhum ciclo de layering encontrado com os parâmetros atuais.")
            else:
                st.metric("Alertas", int(layering_scored["is_alert"].sum()))
                st.dataframe(layering_scored.head(200), use_container_width=True)