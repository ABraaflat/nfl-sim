import os, json, math, random
import numpy as np
import pandas as pd
import streamlit as st
try:
    import streamlit.components.v1 as components
except Exception:
    components = None
import nflreadpy as nfl
try:                                   # nflreadpy keeps downloads for 24 hours by default, which hides new final scores; 2 minutes is plenty
    from nflreadpy.config import update_config as _nfl_cfg
    _nfl_cfg(cache_duration=120)
except Exception:
    pass
from sklearn.linear_model import Ridge

st.set_page_config(page_title="NFL Simulator", page_icon="🏈", layout="wide", initial_sidebar_state="collapsed")

CURRENT_SEASON = 2026
FIX = {"OAK": "LV", "SD": "LAC", "STL": "LA"}
STATS = ["passing_yards", "passing_tds", "interceptions", "rushing_yards", "rushing_tds", "receptions", "receiving_yards", "receiving_tds"]
DISCRETE = {"passing_tds", "interceptions", "rushing_tds", "receiving_tds"}
NICE = {"passing_yards": "Pass yds", "passing_tds": "Pass TD", "interceptions": "INT", "rushing_yards": "Rush yds", "rushing_tds": "Rush TD", "receptions": "Rec", "receiving_yards": "Rec yds", "receiving_tds": "Rec TD"}
SHOW = {"QB": ["passing_yards", "passing_tds", "interceptions", "rushing_yards"], "RB": ["rushing_yards", "rushing_tds", "receptions", "receiving_yards"], "FB": ["rushing_yards", "rushing_tds", "receptions", "receiving_yards"], "WR": ["receptions", "receiving_yards", "receiving_tds"], "TE": ["receptions", "receiving_yards", "receiving_tds"]}
SLOTS = {"RB": 2, "WR": 3, "TE": 1}
COLORS = {"ARI": "#97233F", "ATL": "#A71930", "BAL": "#241773", "BUF": "#00338D", "CAR": "#0085CA", "CHI": "#0B162A", "CIN": "#FB4F14", "CLE": "#311D00", "DAL": "#003594", "DEN": "#FB4F14", "DET": "#0076B6", "GB": "#203731", "HOU": "#03202F", "IND": "#002C5F", "JAX": "#006778", "KC": "#E31837", "LV": "#A5ACAF", "LAC": "#0080C6", "LA": "#003594", "MIA": "#008E97", "MIN": "#4F2683", "NE": "#002244", "NO": "#D3BC8D", "NYG": "#0B2265", "NYJ": "#125740", "PHI": "#004C54", "PIT": "#FFB612", "SEA": "#69BE28", "SF": "#AA0000", "TB": "#D50A0A", "TEN": "#4B92DB", "WAS": "#5A1414"}

# ---- league-average fallbacks (used when play-by-play style data is unavailable or switched off) ----
CODES = ["TD", "FG", "PUNT", "INT", "FUM", "DOWNS"]
DEFAULT_LEAGUE = {"rates": {"TD": 0.22, "FG": 0.14, "PUNT": 0.49, "TO": 0.10, "DOWNS": 0.05}, "fg_pct": 0.85, "int_share": 0.60, "pass_td_share": 0.62, "ypp": 5.6, "mpp": 0.43, "plays_pd": 5.8, "tpd": 2.7}
PS_INT, PS_FUM = 0.09, 0.035      # chance a turnover is returned for a touchdown
TD_PTS = 6.94                     # average points per touchdown incl. extra point / 2-pt tries
QB_K = 100          # how strongly low-snap QBs are pulled toward replacement level
DROPBACKS = 36.0    # typical dropbacks per team per game
QB_WEIGHT = 1.0     # 1.0 = full effect of the QB difference; lower it to dampen
DRIVE_GAP = 0.15    # minutes between drives (kickoffs, timeouts, etc.)
STYLE_PRIOR = 60.0  # drives of league-average behavior blended into each team's style numbers
rng = np.random.default_rng()
rnd = random.Random()


def to_pandas(df):
    try:
        return df.to_pandas()
    except Exception:
        return pd.DataFrame(df.to_dicts())


def mmss(m):
    s = int(round(max(m, 0) * 60))
    return f"{s // 60}:{s % 60:02d}"


def yl(s):
    s = float(s)
    if s >= 99.5:
        return "goal line"
    if s <= 50:
        return f"own {max(int(round(s)), 1)}"
    return f"opp {max(int(round(100 - s)), 1)}"


# =====================================================================
# DATA LOADING
# =====================================================================
@st.cache_data(ttl=2 * 3600, show_spinner="Loading 10 seasons of NFL data (first time takes a minute)...")
def load_data():
    seasons = list(range(CURRENT_SEASON - 9, CURRENT_SEASON + 1))
    try:
        sched = to_pandas(nfl.load_schedules(seasons))
    except Exception:
        seasons = seasons[:-1]
        sched = to_pandas(nfl.load_schedules(seasons))
    sched["home_team"] = sched["home_team"].replace(FIX)
    sched["away_team"] = sched["away_team"].replace(FIX)
    pl = to_pandas(nfl.load_player_stats(seasons))
    ren = {}
    for new, options in [("tm", ["team", "recent_team"]), ("pname", ["player_display_name", "player_name"]), ("interceptions", ["passing_interceptions", "interceptions"])]:
        for o in options:
            if o in pl.columns:
                ren[o] = new
                break
    pl = pl.rename(columns=ren)
    if "season_type" in pl.columns:
        pl = pl[pl["season_type"] == "REG"].copy()
    pl["tm"] = pl["tm"].replace(FIX)
    for c in STATS + ["carries", "targets", "attempts"]:
        if c not in pl.columns:
            pl[c] = 0
        pl[c] = pl[c].fillna(0)
    sack_col = "sacks_suffered" if "sacks_suffered" in pl.columns else ("sacks" if "sacks" in pl.columns else None)
    pl["dropbacks"] = pl["attempts"] + (pl[sack_col].fillna(0) if sack_col else 0)
    pl["pass_epa"] = pl["passing_epa"].fillna(0) if "passing_epa" in pl.columns else 0.0
    keep = ["player_id", "pname", "position", "tm", "season", "week", "carries", "targets", "attempts", "dropbacks", "pass_epa"] + STATS
    pl = pl[[c for c in dict.fromkeys(keep) if c in pl.columns]].copy()
    return sched, pl, seasons


@st.cache_data(ttl=180, show_spinner=False)
def load_sched_fresh(seasons_t):
    """The schedule on its own, re-checked every few minutes so a final score shows up soon after the game ends."""
    try:
        s = to_pandas(nfl.load_schedules(list(seasons_t)))
        s["home_team"] = s["home_team"].replace(FIX)
        s["away_team"] = s["away_team"].replace(FIX)
        return s, pd.Timestamp.now(tz="UTC")
    except Exception:
        return None, pd.Timestamp.now(tz="UTC")


@st.cache_data(ttl=1200, show_spinner="Checking the latest injury reports...")
def load_injuries(season):
    try:
        df = to_pandas(nfl.load_injuries([season]))
    except Exception:
        return pd.DataFrame()
    if df is None or len(df) == 0:
        return pd.DataFrame()
    for c in ["team", "week", "gsis_id", "position", "full_name", "report_primary_injury", "report_status", "practice_status"]:
        if c not in df.columns:
            df[c] = None
    df["team"] = df["team"].replace(FIX)
    return df[["team", "week", "gsis_id", "position", "full_name", "report_primary_injury", "report_status", "practice_status"]].copy()


AVAILABLE_OK = {"questionable", "probable"}


def unavailable(status):
    return bool(status) and str(status).lower() not in AVAILABLE_OK


def inj_lookup(inj_df, team, week):
    if inj_df is None or inj_df.empty or week is None:
        return {}
    x = inj_df[(inj_df["team"] == team) & (inj_df["week"] == week) & inj_df["report_status"].notna()]
    out = {}
    for r in x.itertuples(index=False):
        out[r.gsis_id] = {"status": str(r.report_status).title(), "injury": r.report_primary_injury if isinstance(r.report_primary_injury, str) else "", "name": r.full_name, "pos": r.position, "practice": r.practice_status if isinstance(r.practice_status, str) else ""}
    return out


def game_week(sched, season, home, away):
    x = sched[(sched["season"] == season) & sched["home_score"].isna() & (((sched["home_team"] == home) & (sched["away_team"] == away)) | ((sched["home_team"] == away) & (sched["away_team"] == home)))]
    return int(x["week"].min()) if len(x) else None


# =====================================================================
# TEAM STYLE (from play-by-play drives)
# =====================================================================
CATMAP = {"Touchdown": "TD", "Field goal": "FG", "Missed field goal": "FG", "Punt": "PUNT", "Turnover": "TO", "Opp touchdown": "TO", "Turnover on downs": "DOWNS"}
RATE_KEYS = ["TD", "FG", "PUNT", "TO", "DOWNS"]


def _mins(s):
    parts = s.astype(str).str.split(":", expand=True)
    if parts.shape[1] < 2:
        return pd.Series(np.nan, index=s.index)
    return pd.to_numeric(parts[0], errors="coerce") + pd.to_numeric(parts[1], errors="coerce") / 60.0


def _summ(g, L=None, prior=STYLE_PRIOR):
    w = g["w"]
    n = float(w.sum())
    if n <= 0:
        return None
    def blend(val, lval, k=prior):
        return (n * val + k * lval) / (n + k) if lval is not None else val
    out = {"n": n, "rates": {}}
    for c in RATE_KEYS:
        r = float(w[g["cat"] == c].sum()) / n
        out["rates"][c] = blend(r, L["rates"][c]) if L else r
    fga = float(w[g["cat"] == "FG"].sum())
    made = float(w[(g["cat"] == "FG") & (g["result"] == "Field goal")].sum())
    out["fg_pct"] = made / fga if fga > 0 else 0.85
    plays = float((w * g["plays"]).sum())
    out["plays_pd"] = blend(plays / n, L["plays_pd"] if L else None)
    out["ypp"] = blend(float((w * g["yds"]).sum()) / max(plays, 1.0), L["ypp"] if L else None)
    tpd = float((w * g["tpo"]).sum()) / n
    out["tpd"] = blend(tpd, L["tpd"] if L else None)
    out["mpp"] = max(0.25, (out["tpd"] - DRIVE_GAP) / max(out["plays_pd"], 1.0))
    ints, fums = float((w * g["ints"]).sum()), float((w * g["fums"]).sum())
    ls = L["int_share"] if L else 0.6
    out["int_share"] = (ints + 12 * ls) / (ints + fums + 12)
    ptd, rtd = float((w * g["ptd"]).sum()), float((w * g["rtd"]).sum())
    lp = L["pass_td_share"] if L else 0.62
    out["pass_td_share"] = (ptd + 10 * lp) / (ptd + rtd + 10)
    return out


@st.cache_data(persist="disk", show_spinner="Learning each team's style from play-by-play (the first time takes a few minutes)...")
def load_style(latest, version):
    want = ["game_id", "season", "season_type", "posteam", "defteam", "fixed_drive", "fixed_drive_result", "drive_time_of_possession", "play_type", "yards_gained", "pass_touchdown", "rush_touchdown", "interception", "fumble_lost", "play_deleted"]
    frames = []
    for s in (latest - 1, latest):
        try:
            raw = nfl.load_pbp([s])
            frames.append(raw.select([c for c in want if c in raw.columns]).to_pandas())
        except Exception:
            continue
    if not frames:
        return None
    df = pd.concat(frames, ignore_index=True)
    need = {"game_id", "posteam", "defteam", "fixed_drive", "fixed_drive_result", "drive_time_of_possession"}
    if not need.issubset(df.columns):
        return None
    if "season_type" in df.columns:
        df = df[df["season_type"] == "REG"]
    df = df[df["posteam"].notna() & df["defteam"].notna() & df["fixed_drive"].notna()].copy()
    for c in ["play_deleted", "pass_touchdown", "rush_touchdown", "interception", "fumble_lost", "yards_gained"]:
        if c not in df.columns:
            df[c] = 0
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)
    df["posteam"] = df["posteam"].replace(FIX)
    df["defteam"] = df["defteam"].replace(FIX)
    df["is_play"] = df["play_type"].isin(["pass", "run"]) & (df["play_deleted"] == 0)
    df["yds"] = np.where(df["is_play"], df["yards_gained"], 0.0)
    df["tpo"] = _mins(df["drive_time_of_possession"])
    g = df.groupby(["season", "game_id", "posteam", "defteam", "fixed_drive"], sort=False).agg(result=("fixed_drive_result", "first"), tpo=("tpo", "first"), plays=("is_play", "sum"), yds=("yds", "sum"), ints=("interception", "sum"), fums=("fumble_lost", "sum"), ptd=("pass_touchdown", "sum"), rtd=("rush_touchdown", "sum")).reset_index()
    g["cat"] = g["result"].map(CATMAP)
    g = g[g["cat"].notna() & (g["plays"] >= 1) & g["tpo"].notna()].copy()
    if len(g) < 500:
        return None
    g["w"] = np.where(g["season"] == g["season"].max(), 1.0, 0.5)
    league = _summ(g, None)
    if league is None:
        return None
    teams = {}
    for t in sorted(set(g["posteam"]) | set(g["defteam"])):
        o = _summ(g[g["posteam"] == t], league)
        d = _summ(g[g["defteam"] == t], league)
        if o is not None and d is not None:
            teams[t] = {"off": o, "def": d}
    return {"league": league, "teams": teams, "latest": int(latest)}


def exp_drives(S, a, b):
    if not S:
        return 11.0
    L = S["league"]
    ta, tb = S["teams"].get(a), S["teams"].get(b)
    pa = ta["off"]["tpd"] if ta else L["tpd"]
    pb = tb["off"]["tpd"] if tb else L["tpd"]
    return float(np.clip(60.0 / (pa + pb), 8.5, 13.5))


def make_model(S, off, dfn, mu, n_exp):
    """Per-drive outcome probabilities for one team's offense, scaled so the expected score equals mu."""
    L = S["league"] if S else DEFAULT_LEAGUE
    O = S["teams"].get(off) if S else None
    D = S["teams"].get(dfn) if S else None
    r = {}
    for c in RATE_KEYS:
        lr = L["rates"][c]
        o = O["off"]["rates"][c] if O else lr
        d = D["def"]["rates"][c] if D else lr
        r[c] = max(1e-4, o * d / lr)
    tot = sum(r.values())
    r = {k: v / tot for k, v in r.items()}
    fgp = float(np.clip(L["fg_pct"], 0.75, 0.93))
    int_share = (O["off"]["int_share"] + L["int_share"]) / 2 if O else L["int_share"]
    extra = n_exp * L["rates"]["TO"] * (L["int_share"] * PS_INT + (1 - L["int_share"]) * PS_FUM) * TD_PTS
    ppd = r["TD"] * TD_PTS + r["FG"] * fgp * 3
    c = max(mu - extra, 3.0) / (n_exp * ppd)
    pt = min(r["TD"] * c, 0.60)
    pf = min(r["FG"] * c, 0.36)
    oth = r["PUNT"] + r["TO"] + r["DOWNS"]
    sc = (1 - pt - pf) / oth
    ypp = (O["off"]["ypp"] if O else L["ypp"]) * (D["def"]["ypp"] if D else L["ypp"]) / L["ypp"]
    return {"TD": pt, "FG": pf, "PUNT": r["PUNT"] * sc, "INT": r["TO"] * sc * int_share, "FUM": r["TO"] * sc * (1 - int_share), "DOWNS": r["DOWNS"] * sc,
            "fg_pct": fgp, "ypp": float(np.clip(ypp, 4.0, 8.0)), "mpp": O["off"]["mpp"] if O else L["mpp"],
            "pscale": float(np.clip((O["off"]["plays_pd"] if O else L["plays_pd"]) / (pt * 8.3 + pf * 7.7 + (1 - pt - pf) * 4.9), 0.7, 1.4)),
            "pass_td": O["off"]["pass_td_share"] if O else L["pass_td_share"]}


# =====================================================================
# SCORE ENGINE (fast, vectorized): scores are built from touchdowns, field goals, extra points
# =====================================================================
def sample_points(m, m_opp, n, n_opp, form, r):
    pt = np.clip(m["TD"] * form, 0.0, 0.68)
    pf = np.clip(m["FG"] * form, 0.0, 0.40)
    td = r.binomial(n, pt)
    cond = np.clip(pf / np.maximum(1.0 - pt, 1e-6), 0.0, 1.0)
    fga = r.binomial(n - td, cond)
    fgm = r.binomial(fga, m["fg_pct"])
    two = r.binomial(td, 0.05)
    two_ok = r.binomial(two, 0.48)
    xp = r.binomial(td - two, 0.94)
    pts = 6 * td + xp + 2 * two_ok + 3 * fgm
    lam = n_opp * (m_opp["INT"] * PS_INT + m_opp["FUM"] * PS_FUM)
    pts = pts + 7 * r.poisson(lam)
    return pts


def calibrate_noise(target_sd, mu):
    """How much game-to-game 'hot/cold' variation is needed so simulated score spread matches real NFL results."""
    m = make_model(None, "A", "B", mu, 11.0)
    def sd_for(sig):
        r = np.random.default_rng(123)
        n = np.clip(np.round(r.normal(11, 1.3, 30000)), 6, 17).astype(int)
        form = np.exp(r.normal(-sig * sig / 2, sig, 30000)) if sig > 0 else np.ones(30000)
        return float(sample_points(m, m, n, n, form, r).std())
    if sd_for(0.0) >= target_sd:
        return 0.0
    lo, hi = 0.0, 0.6
    for _ in range(14):
        mid = (lo + hi) / 2
        if sd_for(mid) < target_sd:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def calibrate_drive_noise(target_sd, mu):
    """Same idea as calibrate_noise, for the drive-by-drive engine."""
    mm = make_model(None, "A", "B", mu, 11.0)
    prep = {"home": "A", "away": "B", "M": {"A": dict(mm), "B": dict(mm)}, "ros": {"A": make_roster([]), "B": make_roster([])}, "noise": 0.0}
    def sd_for(sig, n=1500):
        prep["noise"] = sig
        rnd.seed(3)
        return float(np.std([run_game(prep, True)["score"]["A"] for _ in range(n)]))
    try:
        if sd_for(0.0) >= target_sd:
            out = 0.0
        else:
            lo, hi = 0.0, 0.6
            for _ in range(9):
                mid = (lo + hi) / 2
                if sd_for(mid) < target_sd:
                    lo = mid
                else:
                    hi = mid
            out = (lo + hi) / 2
    finally:
        rnd.seed()
    return out


@st.cache_data(show_spinner="Fitting team ratings...")
def fit_ratings(_sched, decay, alpha, version):
    played = _sched.dropna(subset=["home_score", "away_score"]).reset_index(drop=True)
    teams = sorted(set(played["home_team"]) | set(played["away_team"]))
    tidx = {t: i for i, t in enumerate(teams)}
    n, m = len(teams), len(played)
    hi = played["home_team"].map(tidx).values
    ai = played["away_team"].map(tidx).values
    if "location" in played.columns:
        hfa = np.where(played["location"].astype(str).str.lower().eq("neutral"), 0, 1)
    else:
        hfa = np.ones(m)
    r = np.arange(m)
    X = np.zeros((2 * m, 2 * n + 1))
    X[r, hi] = 1
    X[r, n + ai] = 1
    X[r, -1] = hfa
    X[m + r, ai] = 1
    X[m + r, n + hi] = 1
    X[m + r, -1] = -hfa
    y = np.concatenate([played["home_score"].values, played["away_score"].values]).astype(float)
    w = np.tile(decay ** (played["season"].max() - played["season"].values), 2)
    model = Ridge(alpha=alpha).fit(X, y, sample_weight=w)
    sd = float(np.sqrt(np.average((y - model.predict(X)) ** 2, weights=w)))
    league_avg = float(model.intercept_)
    return {"league_avg": league_avg, "off": {t: float(model.coef_[tidx[t]]) for t in teams}, "dfn": {t: float(model.coef_[n + tidx[t]]) for t in teams}, "home_adv": float(model.coef_[-1]), "sd": sd, "teams": teams, "noise": calibrate_noise(sd, league_avg), "noise_drive": calibrate_drive_noise(sd, league_avg)}


def expected_points(R, home, away, neutral, adj=None):
    adj = adj or {}
    ha = 0 if neutral else R["home_adv"]
    mu_h = R["league_avg"] + R["off"][home] + R["dfn"][away] + ha + adj.get(home, 0.0)
    mu_a = R["league_avg"] + R["off"][away] + R["dfn"][home] - ha + adj.get(away, 0.0)
    return max(mu_h, 3.0), max(mu_a, 3.0)


def simulate_game(R, S, home, away, sims, neutral, adj=None):
    mu_h, mu_a = expected_points(R, home, away, neutral, adj)
    n_exp = exp_drives(S, home, away)
    Mh, Ma = make_model(S, home, away, mu_h, n_exp), make_model(S, away, home, mu_a, n_exp)
    sig = R["noise"]
    base = np.clip(np.round(rng.normal(n_exp, 1.3, sims)), 6, 17).astype(int)
    nh = base
    na = np.clip(base + rng.integers(-1, 2, sims), 6, 17)
    fh = np.exp(rng.normal(-sig * sig / 2, sig, sims))
    fa = np.exp(rng.normal(-sig * sig / 2, sig, sims))
    hs = sample_points(Mh, Ma, nh, na, fh, rng).astype(float)
    as_ = sample_points(Ma, Mh, na, nh, fa, rng).astype(float)
    tie = hs == as_
    coin = rng.random(sims) < 0.5
    hs = np.where(tie & coin, hs + 3, hs)
    as_ = np.where(tie & ~coin, as_ + 3, as_)
    pairs, counts = np.unique(np.stack([hs, as_], 1), axis=0, return_counts=True)
    top = pairs[counts.argmax()]
    return {"hs": hs, "as": as_, "common": (int(top[0]), int(top[1])), "mu": (mu_h, mu_a)}


# =====================================================================
# LIVE ROSTERS
# =====================================================================
STAT_TXT = {"RES": "on injured reserve", "DEV": "on the practice squad", "CUT": "released", "RET": "retired", "EXE": "on the exempt list", "TRD": "traded", "TRC": "trade pending", "TRT": "trade pending", "INA": "inactive", "ACT": "active"}
STAT_TAG = {"RES": "on IR", "DEV": "practice squad", "CUT": "released", "RET": "retired", "EXE": "exempt list", "TRD": "traded", "TRC": "trade pending", "TRT": "trade pending"}
ON_ROSTER = ("ACT", "INA")
MODELED = ["QB", "RB", "FB", "WR", "TE"]


@st.cache_data(ttl=3600, show_spinner="Checking the latest team rosters...")
def load_rosters(season):
    try:
        df = to_pandas(nfl.load_rosters_weekly([season]))
    except Exception:
        return pd.DataFrame()
    if df is None or len(df) == 0:
        return pd.DataFrame()
    need = ["team", "week", "gsis_id", "full_name", "position", "status", "jersey_number", "years_exp"]
    for c in need:
        if c not in df.columns:
            df[c] = None
    df = df[need].dropna(subset=["gsis_id", "team", "week"]).copy()
    df["team"] = df["team"].replace(FIX)
    df["week"] = df["week"].astype(int)
    df["status"] = df["status"].fillna("ACT")
    return df.drop_duplicates(["gsis_id", "week"], keep="last").reset_index(drop=True)


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def load_trade_list(season):
    try:
        t = to_pandas(nfl.load_trades())
    except Exception:
        return pd.DataFrame()
    if t is None or len(t) == 0:
        return pd.DataFrame()
    t = t[(t["season"] == season) & t["pfr_name"].fillna("").ne("")].copy()
    if t.empty:
        return t
    t["gave"] = t["gave"].replace(FIX)
    t["received"] = t["received"].replace(FIX)
    return t.sort_values("trade_date", ascending=False)[["trade_date", "pfr_name", "gave", "received"]].rename(columns={"trade_date": "Date", "pfr_name": "Player", "gave": "From", "received": "To"})


def roster_state(ros):
    """Each player's team and status in his team's newest roster week (teams on a bye have no rows that week): {gsis_id: (team, status)}."""
    if ros is None or ros.empty:
        return {}
    tw = ros.groupby("team")["week"].transform("max")
    last = ros[ros["week"] == tw]
    return {r.gsis_id: (r.team, r.status) for r in last.itertuples(index=False)}


@st.cache_data(show_spinner=False)
def roster_moves(ros):
    """Builds a feed of roster changes. Teams on a bye have no roster that week, so each player is compared with his own previous appearance."""
    if ros is None or ros.empty:
        return pd.DataFrame(columns=["week", "gsis_id", "Player", "Pos", "From", "To", "Move", "Detail"])
    r = ros.sort_values(["gsis_id", "week"]).reset_index(drop=True)
    g = r.groupby("gsis_id")
    r["pt"], r["ps"] = g["team"].shift(), g["status"].shift()
    team_weeks = {t: sorted(x["week"].unique()) for t, x in r.groupby("team")}
    first_wk = {t: w[0] for t, w in team_weeks.items()}
    ev = []

    def add(week, row, frm, to, kind, detail):
        ev.append({"week": int(week), "gsis_id": row.gsis_id, "Player": row.full_name, "Pos": row.position, "From": frm, "To": to, "Move": kind, "Detail": detail})

    for row in r.itertuples(index=False):
        extra = f" ({STAT_TXT.get(row.status, row.status)})" if row.status not in ON_ROSTER else ""
        if isinstance(row.pt, str):
            if row.pt != row.team:
                add(row.week, row, row.pt, row.team, "Changed teams", f"{row.pt} to {row.team}{extra}")
            elif row.ps != row.status and {row.ps, row.status} != {"ACT", "INA"}:
                new, old = row.status, row.ps
                if new == "RES":
                    kind = "Placed on IR"
                elif old == "RES" and new in ON_ROSTER:
                    kind = "Activated from IR"
                elif old == "DEV" and new in ON_ROSTER:
                    kind = "Promoted to active roster"
                elif new == "DEV":
                    kind = "Moved to practice squad"
                elif new == "CUT":
                    kind = "Released"
                elif new == "RET":
                    kind = "Retired"
                else:
                    kind = "Status change"
                add(row.week, row, row.team, row.team, kind, f"{STAT_TXT.get(old, old)} to {STAT_TXT.get(new, new)}")
        elif row.week > first_wk.get(row.team, row.week):
            add(row.week, row, None, row.team, "Added to roster", f"signed by {row.team}{extra}")
    last = r.groupby("gsis_id").tail(1)
    for row in last.itertuples(index=False):
        nxt = [w for w in team_weeks.get(row.team, []) if w > row.week]
        if nxt and row.status not in ("CUT", "RET"):
            add(nxt[0], row, row.team, None, "Left roster", f"no longer on {row.team}'s roster")
    out = pd.DataFrame(ev, columns=["week", "gsis_id", "Player", "Pos", "From", "To", "Move", "Detail"])
    return out.sort_values(["week", "Player"], ascending=[False, True]).reset_index(drop=True)


def _tag_candidate(c, team_now, team_before, info, manual=False):
    c = dict(c)
    c["moved_from"] = team_before if team_before != team_now else None
    c["manual"] = bool(manual and team_before != team_now)
    status = info[1] if info else None
    if info is None:
        c["rlabel"] = "not on a roster"
    elif status in ON_ROSTER:
        c["rlabel"] = None
    else:
        c["rlabel"] = STAT_TAG.get(status, status)
    c["blocked"] = c["rlabel"] is not None
    return c


def rehome_pool(pool, rst, ov=()):
    """Moves each skill player to the team the newest roster says he is on, and flags anyone on IR / practice squad / released / not rostered."""
    if not rst:
        return pool
    out = {}
    for team, by_pos in pool.items():
        for pos, lst in by_pos.items():
            for c in lst:
                info = rst.get(c["pid"])
                now = info[0] if info else team
                out.setdefault(now, {}).setdefault(pos, []).append(_tag_candidate(c, now, team, info, c["pid"] in ov))
    for by_pos in out.values():
        for lst in by_pos.values():
            lst.sort(key=lambda c: (not c.get("manual"), -c["score"], -c["games"]))
    return out


def rehome_qbs(qbs, rst, ov=()):
    if not rst:
        return qbs
    out = {}
    for team, lst in qbs.items():
        for i, q in enumerate(lst):
            info = rst.get(q["pid"])
            now = info[0] if info else team
            q2 = _tag_candidate(q, now, team, info, q["pid"] in ov)
            q2["team"] = now
            q2["order"] = i
            out.setdefault(now, []).append(q2)
    for team in out:
        out[team].sort(key=lambda q: (not q.get("manual"), q["moved_from"] is not None, q["order"], -q["db"]))
    return out


def roster_tag(c):
    t = ""
    if c.get("moved_from"):
        t += f" (joined from {c['moved_from']}{', your manual move' if c.get('manual') else ''})"
    if c.get("rlabel"):
        t += f" [{c['rlabel']}]"
    return t


# =====================================================================
# PLAYER POOLS / RATINGS
# =====================================================================
@st.cache_data(show_spinner="Building player pool...")
def build_pool(_pl, version):
    q = _pl[_pl["position"].isin(["RB", "FB", "WR", "TE"])].copy()
    q["pos2"] = q["position"].replace({"FB": "RB"})
    latest = int(q["season"].max())
    q = q[q["season"] >= latest - 1].sort_values(["season", "week"])
    q["key"] = q["season"].astype(int) * 100 + q["week"].astype(int)
    last_team = q.groupby("player_id")["tm"].last()
    team_keys = {t: sorted(g["key"].unique()) for t, g in q.groupby("tm")}
    pool = {}
    for pid, g in q.groupby("player_id"):
        if len(g) < 3:
            continue
        team = last_team.get(pid)
        if not isinstance(team, str):
            continue
        keys = team_keys.get(team, [])
        last_key = int(g["key"].iloc[-1])
        missed = sum(1 for k in keys if k > last_key)
        if missed > 10:
            continue
        recent = g[g["key"].isin(keys[-6:])]
        tail = g.tail(6)
        pos = g["pos2"].iloc[-1]
        score = float(recent["carries"].sum()) if pos == "RB" else float(recent["targets"].sum())
        pool.setdefault(team, {}).setdefault(pos, []).append({"pid": pid, "name": g["pname"].iloc[-1], "pos": pos, "mean": tail[STATS].mean(), "std": tail[STATS].std().fillna(0), "score": score, "missed": missed, "games": len(tail)})
    for team, by_pos in pool.items():
        for pos, lst in by_pos.items():
            lst.sort(key=lambda c: (-c["score"], -c["games"]))
    return pool


@st.cache_data(show_spinner="Rating quarterbacks...")
def build_qbs(_pl, version):
    q = _pl[(_pl["position"] == "QB") & (_pl["dropbacks"] > 0)]
    window = sorted(q["season"].unique())[-2:]
    q = q[q["season"].isin(window)]
    g = q.groupby("player_id").agg(name=("pname", "last"), db=("dropbacks", "sum"), epa=("pass_epa", "sum"))
    low = g[(g["db"] >= 20) & (g["db"] <= 150)]
    prior = float(np.clip(low["epa"].sum() / low["db"].sum(), -0.25, 0.0)) if len(low) else -0.10
    g["rate"] = (g["epa"] + prior * QB_K) / (g["db"] + QB_K)
    g["team"] = q.sort_values(["season", "week"]).groupby("player_id")["tm"].last()
    g = g.dropna(subset=["team"])
    qbs = {}
    for team in sorted(g["team"].unique()):
        mine = g[g["team"] == team]
        t = q[q["tm"] == team]
        games = t[["season", "week"]].drop_duplicates().sort_values(["season", "week"]).tail(6)
        recent = t.merge(games, on=["season", "week"]).groupby("player_id")["dropbacks"].sum()
        mine = mine.assign(recent=recent.reindex(mine.index).fillna(0)).sort_values(["recent", "db"], ascending=False)
        qbs[team] = [{"pid": pid, "name": r["name"], "team": team, "rate": float(r["rate"]), "db": int(r["db"]), "recent": float(r["recent"])} for pid, r in mine.iterrows()]
    return qbs, prior


def qb_row(q, pl_df):
    x = pl_df[pl_df["player_id"] == q["pid"]].sort_values(["season", "week"]).tail(6)
    if len(x) == 0:
        return None
    return (q["name"], "QB", x[STATS].mean(), x[STATS].std().fillna(0))


def skill_rows(chosen):
    rows = []
    for pos, slots in SLOTS.items():
        sel = chosen.get(pos, [])
        if sel:
            f = min(1.0, slots / len(sel))
            rows += [(c["name"], pos, c["mean"] * f, c["std"] * f) for c in sel]
    return rows


# =====================================================================
# PLAYER STAT SIM
# =====================================================================
PASS_ENV = {"passing_yards", "passing_tds", "receptions", "receiving_yards", "receiving_tds"}
PASS_RHO = 0.10


def sim_players(R, profiles, home, away, game):
    """Simulates each player's stats game by game. A shared 'passing game' factor per team makes a QB and his receivers rise and fall together,
    and the Anytime TD draw is built from the same rushing and receiving TD draws as the TD props, so same-game parlays stay consistent."""
    from scipy.stats import norm, poisson
    cols = ["Player", "Pos"] + [NICE[s] for s in STATS]
    tables, avg_pts, draws = {}, {}, {}
    for team, arr in ((home, game["hs"]), (away, game["as"])):
        pts = np.asarray(arr)[:10000]
        sims = len(pts)
        avg_pts[team] = float(pts.mean())
        f = np.clip(pts / (R["league_avg"] + R["off"][team]), 0.3, 2.0)
        zt = rng.standard_normal(sims)
        rows = []

        def gen(stat, m, s):
            mean = m[stat] * f
            if stat in PASS_ENV:
                z = np.sqrt(PASS_RHO) * zt + np.sqrt(1.0 - PASS_RHO) * rng.standard_normal(sims)
            else:
                z = rng.standard_normal(sims)
            if stat in DISCRETE:
                return poisson.ppf(np.clip(norm.cdf(z), 1e-9, 1 - 1e-9), np.clip(mean, 1e-9, None))
            return np.clip(np.round(mean + s[stat] * z), 0, None)

        for name, pos, m, s in profiles.get(team, []):
            row = {"Player": name, "Pos": pos}
            made = {}
            for stat in SHOW.get(pos, STATS):
                draw = gen(stat, m, s)
                made[stat] = draw
                lo, hi = np.percentile(draw, [10, 90])
                draws[(team, name, NICE[stat])] = np.asarray(draw).astype(np.int16)
                row[NICE[stat]] = f"{draw.mean():.1f} ({lo:.0f}-{hi:.0f})"
            tdm = float(m["rushing_tds"]) + float(m["receiving_tds"])
            if tdm > 0.02:
                rt = made.get("rushing_tds")
                if rt is None:
                    rt = gen("rushing_tds", m, s)
                ct = made.get("receiving_tds")
                if ct is None:
                    ct = gen("receiving_tds", m, s)
                draws[(team, name, "Anytime TD")] = (np.asarray(rt) + np.asarray(ct)).astype(np.int16)
            rows.append(row)
        tables[team] = pd.DataFrame(rows).reindex(columns=cols).fillna("")
    return {"tables": tables, "avg_pts": avg_pts, "draws": draws}


# =====================================================================
# DRIVE-BY-DRIVE ENGINE (team style + game flow)
# =====================================================================
def make_roster(rows):
    qb = next((n for n, p, m, s in rows if p == "QB"), "the QB")
    rush = [(n, float(m["rushing_tds"])) for n, p, m, s in rows if p in ("QB", "RB", "FB")] or [("the RB", 1.0)]
    rec = [(n, float(m["receiving_tds"])) for n, p, m, s in rows if p in ("WR", "TE", "RB")] or [("a receiver", 1.0)]
    ptd = sum(float(m["passing_tds"]) for n, p, m, s in rows if p == "QB")
    pf = ptd / (ptd + sum(x for n, x in rush)) if ptd > 0 else 0.6
    return qb, rush, rec, pf


def pick_one(lst):
    return rnd.choices([n for n, x in lst], weights=[max(x, 0.0) + 0.03 for n, x in lst])[0]


def poisson(lam):
    L, k, p = math.exp(-lam), 0, 1.0
    while True:
        p *= rnd.random()
        if p <= L:
            return k
        k += 1


def pick_code(p):
    u, acc = rnd.random(), 0.0
    for k in CODES:
        acc += p[k]
        if u < acc:
            return k
    return "PUNT"


def flow_ctx(margin, half, clock_left, on):
    """Game flow: how the score and clock change what a team does."""
    ctx = {"u": 0.0, "ctrl": 0.0, "note": ""}
    if not on or half == 3:
        return ctx
    if half == 2:
        ramp = max(0.0, min(1.0, (12.0 - clock_left) / 12.0))
        if margin < 0:
            ctx["u"] = min(1.5, -margin / 8.0) * ramp
        elif margin > 0:
            ctx["ctrl"] = min(1.5, margin / 10.0) * ramp
    elif clock_left <= 2.0:
        ctx["u"] = 0.6
        ctx["note"] = "2-minute drill"
    if not ctx["note"]:
        if ctx["u"] > 0.35:
            ctx["note"] = f"trailing by {-margin}: hurry-up, throwing more"
        elif ctx["ctrl"] > 0.35:
            ctx["note"] = f"leading by {margin}: running the clock"
    return ctx


def apply_flow(p, ctx):
    u, c = min(ctx["u"], 1.2), min(ctx["ctrl"], 1.2)
    q = dict(p)
    if u > 0:
        shift = q["PUNT"] * 0.35 * u          # trailing teams go for it on 4th down instead of punting
        q["PUNT"] -= shift
        q["DOWNS"] += shift * 0.55
        q["TD"] += shift * 0.25
        q["FG"] += shift * 0.20
        q["INT"] *= 1 + 0.35 * u              # forcing throws
        q["FUM"] *= 1 + 0.15 * u
    if c > 0:
        q["TD"] *= 1 - 0.10 * c               # leaders grind it out and settle for field goals / punts
        q["INT"] *= 1 - 0.35 * c
        q["FUM"] *= 1 - 0.10 * c
    s = sum(q.values())
    return {k: v / s for k, v in q.items()}


def make_drive(code, start, m, tmult, ymult):
    ypp = max(3.5, m["ypp"] * ymult)
    if code == "TD":
        end = 100.0
        yds = 100.0 - start
        plays = max(2 if yds >= 40 else 1, int(round(yds / (ypp * 1.45) + rnd.gauss(0, 1.2))))
    elif code == "FG":
        end = min(98.0, max(rnd.gauss(77, 8), start + 3.0, 55.0))
        yds = end - start
        plays = max(2, int(round(yds / (ypp * 1.25) + rnd.gauss(0, 1.2) + 1.0)))
    elif code == "PUNT":
        plays = rnd.choices([3, 4, 5, 6, 7, 8], [.42, .17, .14, .12, .09, .06])[0]
        yds = max(-8.0, min(40.0, rnd.gauss(plays * 2.6, 5)))
        end = min(max(start + yds, 1.0), 78.0)
        yds = end - start
    else:
        plays = 2 + poisson(3)
        yds = max(-6.0, min(60.0, rnd.gauss(plays * 4.8, 9)))
        end = min(max(start + yds, 1.0), 99.0)
        yds = end - start
    plays = max(1, int(round(plays * m["pscale"])))
    mins = float(min(max(plays * m["mpp"] * tmult * rnd.uniform(0.85, 1.15), 0.12), 9.0))
    return plays, yds, end, mins


def prepare(R, S, profiles, home, away, neutral, adj, flow=True):
    mu_h, mu_a = expected_points(R, home, away, neutral, adj)
    n_exp = exp_drives(S, home, away)
    prep = {"home": home, "away": away, "mu": {home: mu_h, away: mu_a}, "n_exp": n_exp, "noise": R.get("noise_drive", R["noise"]),
            "M": {home: make_model(S, home, away, mu_h, n_exp), away: make_model(S, away, home, mu_a, n_exp)},
            "ros": {home: make_roster(profiles.get(home, [])), away: make_roster(profiles.get(away, []))},
            "cast": {home: make_cast(profiles.get(home, [])), away: make_cast(profiles.get(away, []))}}
    # nudge scoring so the drive-by-drive games average out to the same expected score as the ratings say
    for _ in range(2):
        rnd.seed(7)
        games = [run_game(prep, flow) for _ in range(1500)]
        for t in (home, away):
            got = float(np.mean([g["score"][t] for g in games]))
            if got > 1.0:
                prep["M"][t]["cal"] = float(np.clip(prep["M"][t].get("cal", 1.0) * (prep["mu"][t] / got) ** 0.9, 0.7, 1.4))
    rnd.seed()
    return prep


def run_game(prep, flow=True):
    home, away, M, ros = prep["home"], prep["away"], prep["M"], prep["ros"]
    sig = prep["noise"]
    form = {t: math.exp(rnd.gauss(-sig * sig / 2, sig)) for t in (home, away)}
    other = {home: away, away: home}
    score = {home: 0, away: 0}
    drives = []

    def kickoff_start():
        return float(min(max(rnd.gauss(30, 6), 18), 45))

    def one_drive(team, start, clock_left, half):
        opp, m = other[team], M[team]
        margin = score[team] - score[opp]
        if half == 3:
            when = "OT " + mmss(clock_left)
        else:
            q = 2 * (half - 1) + (1 if clock_left > 15 else 2)
            when = f"Q{q} " + mmss(clock_left - 15 if clock_left > 15 else clock_left)
        if flow and half == 2 and margin > 0 and clock_left <= 2.0:
            plays = max(1, min(4, int(clock_left / 0.67) + 1))
            drives.append({"team": team, "when": when, "plays": plays, "yds": -plays, "mins": clock_left, "code": "KNEEL", "text": "Victory formation - kneels out the clock", "pts": 0, "def_pts": 0, "hs": score[home], "as": score[away], "start": start, "end": max(start - plays, 0.0), "note": f"leading by {margin}"})
            return clock_left, opp, kickoff_start()
        ctx = flow_ctx(margin, half, clock_left, flow)
        cal = m.get("cal", 1.0)
        pt = min(m["TD"] * cal * form[team], 0.65)
        pf = min(m["FG"] * cal * form[team], 0.38)
        oth = m["PUNT"] + m["INT"] + m["FUM"] + m["DOWNS"]
        sc = (1 - pt - pf) / oth
        p = {"TD": pt, "FG": pf, "PUNT": m["PUNT"] * sc, "INT": m["INT"] * sc, "FUM": m["FUM"] * sc, "DOWNS": m["DOWNS"] * sc}
        p = apply_flow(p, ctx)
        uu, cc = min(ctx["u"], 1.2), min(ctx["ctrl"], 1.2)
        tmult = max(0.55, 1 - 0.30 * uu + 0.25 * cc)
        ymult = 1 + 0.08 * uu - 0.06 * cc
        code = pick_code(p)
        plays, yds, end, mins = make_drive(code, start, m, tmult, ymult)
        pts, def_pts, text = 0, 0, ""
        info = {}
        if mins > clock_left:
            if rnd.random() < 0.5:
                ratio = clock_left / mins
                plays = max(1, int(plays * ratio))
                yds *= ratio
                end = start + yds
                code, text = "END", "Time expires"
            mins = clock_left
        nxt_team, nxt_start = opp, kickoff_start()
        if code == "TD":
            qb, rush, rec, pfrac = ros[team]
            pfrac = min(max(0.5 * pfrac + 0.5 * m["pass_td"] + 0.20 * uu - 0.15 * cc, 0.15), 0.88)
            reach = max(1, int(100 - start))
            if rnd.random() < pfrac:
                ln = min(reach, int(min(80, 1 + rnd.expovariate(1 / 13.0))))
                rcv = pick_one(rec)
                info = {"kind": "pass", "ln": ln, "who": rcv}
                text = f"TOUCHDOWN - {qb} {ln}-yd pass to {rcv}"
            else:
                ln = min(reach, int(min(50, 1 + rnd.expovariate(1 / 4.0))))
                rsh = pick_one(rush)
                info = {"kind": "run", "ln": ln, "who": rsh}
                text = f"TOUCHDOWN - {rsh} {ln}-yd run"
            pts = 6
            if rnd.random() < 0.05:
                if rnd.random() < 0.48:
                    pts, text = 8, text + " (2-pt good)"
                else:
                    text += " (2-pt failed)"
            elif rnd.random() < 0.94:
                pts = 7
            else:
                text += " (PAT missed)"
        elif code == "FG":
            dist = int(min(max(round(117 - end), 18), 66))
            if rnd.random() < min(max(m["fg_pct"] + 0.0095 * (40 - dist), 0.2), 0.99):
                pts, text = 3, f"Field goal GOOD ({dist} yd)"
            else:
                code, text = "FGX", f"Field goal MISSED ({dist} yd)"
                nxt_team, nxt_start = opp, float(min(max(100 - (end - 7), 20), 80))
        elif code == "PUNT":
            text = "Punt"
            landing = end + rnd.gauss(42, 6.5)
            info = {"land": landing}
            nxt_team, nxt_start = opp, (20.0 if landing >= 100 else float(min(max(100 - landing, 5), 60)))
        elif code in ("INT", "FUM"):
            text = f"INTERCEPTION - thrown by {ros[team][0]}" if code == "INT" else "FUMBLE lost"
            nxt_start = 20.0 if end >= 98 else float(min(max(100 - end + abs(rnd.gauss(5, 6)), 3), 97))
            if rnd.random() < (PS_INT if code == "INT" else PS_FUM):
                def_pts = 7
                text += " - RETURNED FOR A TOUCHDOWN"
                nxt_team, nxt_start = team, kickoff_start()
            else:
                nxt_team = opp
        elif code == "DOWNS":
            text = "Turnover on downs"
            nxt_team, nxt_start = opp, float(min(max(100 - end, 1), 99))
        if code == "END":
            nxt_team, nxt_start = opp, 30.0
        score[team] += pts
        score[opp] += def_pts
        drives.append({"team": team, "when": when, "plays": plays, "yds": int(round(yds)), "mins": mins, "code": code, "text": text, "pts": pts, "def_pts": def_pts, "hs": score[home], "as": score[away], "start": start, "end": end, "note": ctx["note"], "info": info})
        return mins, nxt_team, nxt_start

    first = home if rnd.random() < 0.5 else away
    for half in (1, 2):
        clock = 30.0
        team = first if half == 1 else other[first]
        start = 30.0
        while clock > 0.01:
            mins, team, start = one_drive(team, start, clock, half)
            clock -= mins + DRIVE_GAP
    ot = False
    if score[home] == score[away]:
        ot = True
        clock = 10.0
        team = home if rnd.random() < 0.5 else away
        start = 30.0
        poss = {home: 0, away: 0}
        while clock > 0.01:
            mins, nteam, nstart = one_drive(team, start, clock, 3)
            clock -= mins + DRIVE_GAP
            poss[team] += 1
            last = drives[-1]
            if last["def_pts"] > 0:
                break
            if sum(poss.values()) == 1 and last["pts"] >= 6:
                break
            if min(poss.values()) >= 1 and score[home] != score[away]:
                break
            team, start = nteam, nstart
    return {"home": home, "away": away, "score": dict(score), "drives": drives, "ot": ot}


def tstats(g, team):
    d = [x for x in g["drives"] if x["team"] == team]
    return {"Drives": len(d), "Plays": sum(x["plays"] for x in d), "Yards": sum(x["yds"] for x in d), "TOP": sum(x["mins"] for x in d), "TD": sum(x["code"] == "TD" for x in d), "FG": sum(x["code"] == "FG" for x in d), "Punts": sum(x["code"] == "PUNT" for x in d), "Turnovers": sum(x["code"] in ("INT", "FUM") for x in d)}


def drive_df(g):
    h, a = g["home"], g["away"]
    return pd.DataFrame([{"#": i, "Team": d["team"], "Clock": d["when"], "Start": yl(d["start"]), "Plays": d["plays"], "Yards": d["yds"], "Time": mmss(d["mins"]), "Result": d["text"], "Situation": d["note"], "Score": f"{h} {d['hs']} - {a} {d['as']}"} for i, d in enumerate(g["drives"], 1)])


def summary_df(g):
    rows = []
    for t in (g["home"], g["away"]):
        s = tstats(g, t)
        s["TOP"] = mmss(s["TOP"])
        rows.append({"Team": t, "Score": g["score"][t], **s})
    return pd.DataFrame(rows)


def typical_game(prep, sims, flow=True):
    home, away = prep["home"], prep["away"]
    games = [run_game(prep, flow) for _ in range(sims)]
    hs = np.array([g["score"][home] for g in games])
    as_ = np.array([g["score"][away] for g in games])
    hw = (hs > as_).mean()
    rows = []
    for t, wins in ((home, hw), (away, (as_ > hs).mean())):
        ss = [tstats(g, t) for g in games]
        row = {"Team": t, "Win %": round(wins * 100, 1), "Avg score": round(float(np.mean([g["score"][t] for g in games])), 1)}
        for key in ss[0]:
            avg = float(np.mean([x[key] for x in ss]))
            row[key] = mmss(avg) if key == "TOP" else round(avg, 1)
        rows.append(row)
    pool_g = [g for g in games if g["score"][home] != g["score"][away] and (g["score"][home] > g["score"][away]) == (hw >= 0.5)] or games
    best = min(pool_g, key=lambda g: abs(g["score"][home] - hs.mean()) + abs(g["score"][away] - as_.mean()))
    return best, pd.DataFrame(rows)


# =====================================================================
# PLAY-BY-PLAY ENGINE (expands each simulated drive into individual plays)
# =====================================================================
def make_cast(rows):
    """Who can carry, catch and throw for one team, with usage weights taken from each player's recent averages."""
    qb = next((n for n, p, m, s in rows if p == "QB"), None) or "the QB"
    qb_run = next((float(m["rushing_yards"]) for n, p, m, s in rows if p == "QB"), 12.0)
    runners = [(n, p, max(float(m["rushing_yards"]), 1.0)) for n, p, m, s in rows if p in ("RB", "FB")]
    runners.append((qb, "QB", max(qb_run, 3.0) * 0.55))
    if len(runners) == 1:
        runners.insert(0, ("the RB", "RB", 40.0))
    targets, ypr = [], {}
    for n, p, m, s in rows:
        if p in ("WR", "TE", "RB", "FB"):
            rec = float(m["receptions"])
            targets.append((n, p, max(rec, 0.4) * (0.55 if p in ("RB", "FB") else 1.0)))
            ypr[n] = float(np.clip(float(m["receiving_yards"]) / rec, 5.0, 17.0)) if rec > 0.5 else 10.0
    if not targets:
        targets = [("a receiver", "WR", 1.0)]
    order = {pos: [n for n, p, w in sorted([r for r in (targets + [(a, b, c) for a, b, c in runners]) if r[1] == pos], key=lambda z: -z[2])] for pos in ("RB", "WR", "TE")}
    seen = {}
    for pos in order:
        order[pos] = [n for n in dict.fromkeys(order[pos])]
    return {"qb": qb, "runners": runners, "targets": targets, "ypr": ypr, "order": order}


def _wchoice(lst):
    return rnd.choices(lst, weights=[x[2] for x in lst])[0]


def _gain0():
    u = rnd.random()
    if u < 0.47:
        return 0
    if u < 0.54:
        return -int(min(9, 1 + rnd.expovariate(1 / 3.0)))
    return max(1, int(round(rnd.gauss(4.8, 3.0))))


def _series(L, G, kind, togo, last_fixed=None):
    """Gains for one series of L plays. kind: conv (sums to G and converts on the last play), fail (never converts, sums to G),
    td (last play fixed at last_fixed = the touchdown, earlier plays never convert), part (never converts, no total)."""
    for _ in range(40):
        gains, cum, ok = [], 0, True
        free = L - 1 if kind in ("conv", "fail", "td") else L
        if kind == "td":
            free = L - 1
        for i in range(free):
            g = _gain0()
            cum += g
            gains.append(g)
            if cum >= togo:
                ok = False
                break
        if not ok:
            continue
        if kind == "conv":
            last = G - cum
            if last < togo - cum:
                continue
            gains.append(last)
        elif kind == "fail":
            last = G - cum
            if cum + last >= togo or last < -12:
                continue
            gains.append(last)
        elif kind == "td":
            gains.append(last_fixed)
        return gains
    return None


def _plan(s, Y, kind, start, ln):
    """Plans s scrimmage plays covering Y net yards as a list of series; returns the labeled plays or None."""
    for _ in range(80):
        if kind == "fail3":
            f = 3
        elif kind == "fail4":
            f = 4
        else:
            f = min(s, rnd.choices([1, 2, 3], [0.4, 0.35, 0.25])[0])
        r = s - f
        if r < 0:
            return None
        pre, Yf = [], 0
        if kind == "fail3":
            Yf = max(-8, min(9, int(round(rnd.gauss(3.2, 3.6)))))
        elif kind == "fail4":
            Yf = max(-6, min(8, int(round(rnd.gauss(4.0, 2.8)))))
        elif kind == "td":
            pre = [_gain0() for _ in range(f - 1)]
            if any(sum(pre[:i + 1]) >= 10 for i in range(len(pre))):
                continue
            lnx = ln if ln else int(rnd.expovariate(1 / 9.0)) + 1
            Yf = sum(pre) + lnx
        elif kind == "turn":
            pre = [_gain0() for _ in range(f - 1)] + [0]
            if any(sum(pre[:i + 1]) >= 10 for i in range(len(pre))):
                continue
            Yf = sum(pre)
        else:  # open
            pre = [_gain0() for _ in range(f)]
            if any(sum(pre[:i + 1]) >= 10 for i in range(len(pre))):
                continue
            Yf = sum(pre)
        Yc = Y - Yf
        if r == 0:
            if kind == "td":
                lnx = Y - sum(pre)
                if lnx < 1:
                    continue
                return _label([("td", f, pre + [lnx])], start)
            if kind in ("fail3", "fail4"):
                return _label([("fail", f, Y)], start) or None
            if Yc != 0:
                continue
            return _label([("part", f, pre)], start)
        kmin = -(-r // 3)
        kmax = int(Yc // 10)
        if kmax < kmin:
            continue
        k = min(kmax, r, max(kmin, int(round(Yc / 14.0))))
        lens = [1] * k
        for _i in range(r - k):
            cand = [i for i in range(k) if lens[i] < 3]
            if not cand:
                lens = None
                break
            lens[rnd.choice(cand)] += 1
        if lens is None:
            continue
        extra = max(0, Yc - 10 * k)
        w = [rnd.expovariate(1.0) + 0.05 for _ in range(k)]
        ext = [int(extra * x / sum(w)) for x in w]
        ext[-1] += extra - sum(ext)
        series = [("conv", L, 10 + e) for L, e in zip(lens, ext)]
        if kind in ("fail3", "fail4"):
            series.append(("fail", f, Yf))
        elif kind == "td":
            series.append(("td", f, pre + [lnx]))
        else:
            series.append(("part", f, pre))
        res = _label(series, start)
        if res:
            return res
    return None


def _label(series, start):
    """Turns a series plan into per-play gains with down and distance. Returns None if the plan doesn't fit."""
    out, pos = [], float(start)
    for kind, L, spec in series:
        togo0 = min(10.0, 100.0 - pos)
        if kind == "conv":
            g = _series(L, spec, "conv", togo0)
        elif kind == "fail":
            g = _series(L, spec, "fail", togo0)
        elif kind == "td":
            g = list(spec)
            if g[-1] is None:
                return None
        else:
            g = list(spec)
        if g is None or len(g) != L:
            return None
        cum = 0
        for i, gain in enumerate(g):
            conv = kind in ("conv",) and i == L - 1
            tdp = kind == "td" and i == L - 1
            out.append({"gain": int(gain), "down": i + 1, "togo": int(round(togo0 - cum)), "los": pos + cum, "first": conv, "td": tdp, "goal": togo0 >= 100.0 - pos - 0.01 and 100.0 - pos <= 10})
            cum += gain
        pos += cum
    return out


def _fallback(s, Y, start, ln=None, td=False):
    """If no tidy series fits, spread the yards evenly (down and distance still tracked, with a first down awarded when earned)."""
    gains = [int(Y // s)] * s
    for i in range(int(Y - sum(gains))):
        gains[i % s] += 1
    out, pos, down, togo = [], float(start), 1, min(10.0, 100.0 - start)
    for i, g in enumerate(gains):
        first = g >= togo
        out.append({"gain": int(g), "down": down, "togo": int(round(togo)), "los": pos, "first": first and i < s - 1, "td": td and i == s - 1, "goal": False})
        pos += g
        if first:
            down, togo = 1, min(10.0, 100.0 - pos)
        else:
            down, togo = min(down + 1, 4), togo - g
    return out


def _ord(n):
    return {1: "1st", 2: "2nd", 3: "3rd", 4: "4th"}.get(n, f"{n}th")


def _yardword(y):
    y = int(y)
    return f"{y} yard{'s' if abs(y) != 1 else ''}" if y != 0 else "no gain"


def expand_drive(d, cast, opp_name="the defense"):
    """Turns one simulated drive into a list of individual plays with players, down and distance, and clock."""
    code, start, end = d["code"], float(d["start"]), float(d["end"])
    s = max(1, int(d["plays"]))
    info = d.get("info") or {}
    team = d["team"]
    qb = cast["qb"]
    plays = []
    per, secs = d["when"].split(" ", 1)
    mm, ss = secs.split(":")
    clock = int(mm) * 60 + int(ss)
    total_secs = max(float(d["mins"]) * 60.0, 3.0)

    def add(**kw):
        plays.append(kw)

    if code == "KNEEL":
        pos = start
        for i in range(s):
            add(type="kneel", down=min(i + 1, 3), togo=10, los=pos, to=max(pos - 1, 0), yds=-1, who=qb, tgt=None, text=f"{qb} kneels", first=False, td=False, w=1.0)
            pos -= 1
        kind, special = None, None
    else:
        td_len = None
        if code == "TD":
            kind = "td"
            s = max(1, s)
            td_len = info.get("ln")
        elif code in ("FG", "FGX"):
            kind, s = "fail3", max(3, s)
        elif code == "PUNT":
            kind, s = "fail3", max(3, s)
        elif code == "DOWNS":
            kind, s = "fail4", max(4, s)
        elif code in ("INT", "FUM"):
            kind = "turn"
        else:
            kind = "open"
        Y = int(round(end - start))
        if code == "TD":
            Y = int(round(100.0 - start))
        plan = None
        ss_ = s
        while plan is None and ss_ >= 1:
            plan = _plan(ss_, Y, kind, start, td_len)
            if plan is None:
                ss_ -= 1 if (kind not in ("fail3", "fail4") or ss_ > (3 if kind == "fail3" else 4)) else 0
                if ss_ < 1 or (kind == "fail3" and ss_ <= 3) or (kind == "fail4" and ss_ <= 4):
                    break
        if plan is None:
            s2 = s
            plan = _fallback(s2, Y, start, td=(code == "TD"))
            if kind in ("fail3", "fail4"):
                plan[-1]["first"] = False
        trail = "trailing" in (d.get("note") or "") or "2-minute" in (d.get("note") or "")
        lead = "leading" in (d.get("note") or "")
        for i, p in enumerate(plan):
            gain, down, togo, pos = p["gain"], p["down"], p["togo"], p["los"]
            last = i == len(plan) - 1
            if p["td"] and info.get("kind"):
                ptype = info["kind"]
            elif code == "INT" and last:
                ptype = "pass"
            elif code == "FUM" and last:
                ptype = "run" if rnd.random() < 0.6 else "pass"
            else:
                pp = {1: 0.40, 2: 0.50, 3: 0.76 if togo >= 5 else 0.36, 4: 0.60}.get(down, 0.5)
                pp += 0.18 if trail else 0.0
                pp -= 0.2 if lead else 0.0
                if gain == 0:
                    pp = max(pp, 0.78)
                elif gain < 0:
                    pp = max(pp, 0.5)
                elif gain >= 18:
                    pp = max(pp, 0.82)
                ptype = "pass" if rnd.random() < min(pp, 0.95) else "run"
                if ptype == "run" and gain > 11 and rnd.random() < 0.7:
                    ptype = "pass"
                if ptype == "pass" and gain in (1, 2, 3) and togo > 6 and rnd.random() < 0.25:
                    ptype = "run"
            q = {"down": down, "togo": togo, "los": pos, "to": pos + gain, "first": p["first"], "td": p["td"], "who": qb, "tgt": None, "air": 0, "w": 1.0}
            at = f"{_ord(down)} & {'Goal' if p.get('goal') else togo} at {yl(pos)}"
            q["at"] = at
            if code == "INT" and last:
                q.update(type="int", yds=0, to=pos, text=f"{qb} pass intercepted by {opp_name}", first=False)
                tg = _wchoice(cast["targets"])
                q["tgt"] = tg[0]
                q["w"] = 0.9
            elif code == "FUM" and last:
                if ptype == "run":
                    rn = _wchoice(cast["runners"])
                    q.update(type="fum", yds=0, to=pos, who=rn[0], text=f"{rn[0]} fumbles - recovered by {opp_name}", first=False, w=0.9)
                else:
                    q.update(type="fum", yds=0, to=pos, who=qb, text=f"{qb} is sacked and fumbles - recovered by {opp_name}", first=False, w=1.0)
            elif ptype == "run":
                if p["td"]:
                    rn = next((x for x in cast["runners"] if x[0] == info.get("who")), None) or _wchoice(cast["runners"])
                else:
                    rn = _wchoice(cast["runners"])
                who = rn[0]
                if p["td"]:
                    q.update(type="run", yds=gain, who=who, text=f"{who} runs {gain} yard{'s' if gain != 1 else ''} for a TOUCHDOWN", w=1.0)
                else:
                    tail = " - FIRST DOWN" if p["first"] else ""
                    q.update(type="run", yds=gain, who=who, text=f"{who} rush {'for ' + _yardword(gain) if gain != 0 else 'for no gain'}{tail}", w=1.0)
            else:
                if gain < 0 and not p["td"]:
                    if rnd.random() < 0.8:
                        q.update(type="sack", yds=gain, who=qb, text=f"{qb} sacked for a loss of {-gain}", w=1.1, first=False)
                    else:
                        q.update(type="pass", yds=gain, who=qb, tgt=_wchoice(cast["targets"])[0], air=min(gain, 0), text="", w=0.9)
                        q["text"] = f"{qb} pass complete to {q['tgt']} for a loss of {-gain}"
                elif gain == 0 and not p["td"]:
                    tg = _wchoice(cast["targets"])
                    q.update(type="inc", yds=0, who=qb, tgt=tg[0], air=int(max(2, rnd.gauss(8, 5))), text=f"{qb} pass incomplete, intended for {tg[0]}", w=0.45)
                else:
                    if p["td"] and info.get("who") and info.get("kind") == "pass":
                        tg = next((x for x in cast["targets"] if x[0] == info["who"]), None) or _wchoice(cast["targets"])
                    else:
                        tw = [(n, pos_, w * (1.7 if (gain >= 12 and pos_ == "WR") else 1.0) * (0.6 if (togo <= 4 and gain >= 8 and pos_ in ("RB", "FB")) else 1.0)) for n, pos_, w in cast["targets"]]
                        tg = _wchoice(tw)
                    air = max(-3, min(gain + 1, int(round(rnd.gauss(0.72 * gain, 2.5)))))
                    if p["td"]:
                        air = max(air, min(gain, 1))
                    if tg[1] in ("RB", "FB"):
                        air = min(air, int(rnd.uniform(-2, 4)))
                    tail = " - FIRST DOWN" if p["first"] else ""
                    word = f"for a {gain}-yard TOUCHDOWN" if p["td"] else f"for {_yardword(gain)}{tail}"
                    q.update(type="pass", yds=gain, who=qb, tgt=tg[0], air=air, text=f"{qb} pass complete to {tg[0]} {word}", w=0.85)
            add(**q)
        special = None
    # extra points, field goals, punts
    pre_h = d["hs"] - (d["pts"] if team == d.get("_home") else d["def_pts"])
    base_pos = plays[-1]["to"] if plays else end
    if code == "TD":
        pts_after = d["pts"]
        if pts_after == 8:
            add(type="twopt", down=0, togo=2, los=98, to=100, yds=2, who=qb, tgt=None, text="Two-point try is GOOD", first=False, td=False, good=True, w=0.6, at="Two-point try")
        elif d["text"].endswith("(2-pt failed)"):
            add(type="twopt", down=0, togo=2, los=98, to=98, yds=0, who=qb, tgt=None, text="Two-point try fails", first=False, td=False, good=False, w=0.6, at="Two-point try")
        elif pts_after == 7:
            add(type="xp", down=0, togo=0, los=85, to=100, yds=0, who=None, tgt=None, text="Extra point is good", first=False, td=False, good=True, w=0.6, at="Extra point")
        else:
            add(type="xp", down=0, togo=0, los=85, to=85, yds=0, who=None, tgt=None, text="Extra point is NO GOOD", first=False, td=False, good=False, w=0.6, at="Extra point")
    elif code in ("FG", "FGX"):
        dist = int(min(max(round(117 - plays[-1]["to"]), 18), 66))
        good = code == "FG"
        add(type="fg", down=4, togo=0, los=plays[-1]["to"], to=plays[-1]["to"], yds=0, who=None, tgt=None, dist=dist, good=good, text=f"{dist}-yard field goal is GOOD" if good else f"{dist}-yard field goal is NO GOOD", first=False, td=False, w=0.7, at=f"4th & {max(plays[-1]['togo'] - plays[-1]['yds'], 1)} at {yl(plays[-1]['to'])}")
    elif code == "PUNT":
        spot = plays[-1]["to"]
        land = info.get("land", spot + 42.0)
        ln = int(round(min(land, 100.0) - spot)) if land < 100 else int(round(100 - spot))
        tb = land >= 100
        add(type="punt", down=4, togo=0, los=spot, to=min(land, 100.0), yds=ln, who=None, tgt=None, text=f"Punt of {ln} yards" + (" - touchback" if tb else ""), first=False, td=False, w=0.8, at=f"4th & {max(plays[-1]['togo'] - plays[-1]['yds'], 1)} at {yl(spot)}")
    # clock for every play
    wt = sum(p["w"] for p in plays) or 1.0
    t = clock
    for p in plays:
        p["per"], p["clock"] = per, int(t)
        t = max(0, t - total_secs * p["w"] / wt)
    return plays


def expand_game(g, prep):
    """Expands every drive and fills in running score and a flat play list with drive numbers."""
    home, away = g["home"], g["away"]
    allp = []
    hs = as_ = 0
    for di, d in enumerate(g["drives"]):
        dd = dict(d)
        dd["_home"] = home
        team = d["team"]
        opp = away if team == home else home
        plays = expand_drive(dd, prep["cast"][team], opp_name=f"{opp}")
        # keep the drive table consistent with the plays
        scrim = [p for p in plays if p["type"] in ("run", "pass", "inc", "sack", "int", "fum", "kneel")]
        d["plays"] = len(scrim)
        d["yds"] = int(round(sum(p["yds"] for p in scrim if p["type"] != "xp")))
        for n, p in enumerate(plays, 1):
            p["d"], p["n"], p["team"], p["opp"] = di, n, team, opp
            p["qtr"] = d["when"].split(" ")[0] if False else p["per"]
            p["hs0"], p["as0"] = hs, as_
            pts = 0
            if p["type"] in ("run", "pass") and p.get("td"):
                pts = 6
            elif p["type"] == "xp" and p.get("good"):
                pts = 1
            elif p["type"] == "twopt" and p.get("good"):
                pts = 2
            elif p["type"] == "fg" and p.get("good"):
                pts = 3
            if pts:
                if team == home:
                    hs += pts
                else:
                    as_ += pts
            if p["type"] in ("int", "fum") and d["def_pts"] == 7:
                p["pick6"] = True
                p["text"] += " and RETURNED FOR A TOUCHDOWN"
                if opp == home:
                    hs += 7
                else:
                    as_ += 7
            p["hs"], p["as"] = hs, as_
            p["key"] = bool(p.get("td") or p["type"] in ("int", "fum", "fg", "twopt") or p.get("pick6") or (p["type"] in ("run", "pass") and p["yds"] >= 20) or p["type"] == "sack" and False)
        allp += plays
    for i, p in enumerate(allp):
        p["i"] = i
    return allp


def box_score(plays, home, away):
    """Player and team stats built only from the plays that happened."""
    out = {}
    for t in (home, away):
        pas, rus, rec, kick = {}, {}, {}, {"FG": [0, 0], "XP": [0, 0], "long": 0}
        tm = {"plays": 0, "yards": 0, "pass_yds": 0, "rush_yds": 0, "first": 0, "turn": 0, "third": [0, 0], "fourth": [0, 0], "sacks": 0, "punts": 0, "punt_yds": 0}
        for p in plays:
            if p["team"] != t:
                continue
            ty = p["type"]
            if ty in ("run", "pass", "inc", "sack", "int", "fum"):
                tm["plays"] += 1
                if ty != "inc" and ty != "int":
                    tm["yards"] += p["yds"]
                if p["down"] == 3:
                    tm["third"][1] += 1
                    tm["third"][0] += int(bool(p["first"] or p.get("td")))
                if p["down"] == 4 and ty != "kneel":
                    tm["fourth"][1] += 1
                    tm["fourth"][0] += int(bool(p["first"] or p.get("td")))
                if p["first"] or p.get("td"):
                    tm["first"] += 1
            if ty in ("int", "fum"):
                tm["turn"] += 1
            if ty == "run":
                r = rus.setdefault(p["who"], [0, 0, 0, 0])
                r[0] += 1
                r[1] += p["yds"]
                r[2] += int(bool(p.get("td")))
                r[3] = max(r[3], p["yds"])
                tm["rush_yds"] += p["yds"]
            elif ty == "pass":
                a = pas.setdefault(p["who"], [0, 0, 0, 0, 0, 0])
                a[0] += 1
                a[1] += 1
                a[2] += p["yds"]
                a[3] += int(bool(p.get("td")))
                e = rec.setdefault(p["tgt"], [0, 0, 0, 0, 0])
                e[0] += 1
                e[1] += 1
                e[2] += p["yds"]
                e[3] += int(bool(p.get("td")))
                e[4] = max(e[4], p["yds"])
                tm["pass_yds"] += p["yds"]
            elif ty == "inc":
                a = pas.setdefault(p["who"], [0, 0, 0, 0, 0, 0])
                a[1] += 1
                e = rec.setdefault(p["tgt"], [0, 0, 0, 0, 0])
                e[0] += 1
            elif ty == "int":
                a = pas.setdefault(p["who"], [0, 0, 0, 0, 0, 0])
                a[1] += 1
                a[4] += 1
                e = rec.setdefault(p["tgt"], [0, 0, 0, 0, 0])
                e[0] += 1
            elif ty == "sack":
                a = pas.setdefault(p["who"], [0, 0, 0, 0, 0, 0])
                a[5] += 1
                a[2] += p["yds"]
                tm["sacks"] += 1
                tm["pass_yds"] += p["yds"]
            elif ty == "fg":
                kick["FG"][1] += 1
                kick["FG"][0] += int(bool(p.get("good")))
                if p.get("good"):
                    kick["long"] = max(kick["long"], p["dist"])
            elif ty == "xp":
                kick["XP"][1] += 1
                kick["XP"][0] += int(bool(p.get("good")))
            elif ty == "punt":
                tm["punts"] += 1
                tm["punt_yds"] += p["yds"]
        out[t] = {"pass": pas, "rush": rus, "rec": rec, "kick": kick, "team": tm}
    return out


def box_frames(box, plays, home, away):
    res = {}
    for t in (home, away):
        b = box[t]
        P = pd.DataFrame([{"Player": n, "C/A": f"{a[0]}/{a[1]}", "Yds": a[2], "TD": a[3], "INT": a[4], "Sacked": a[5]} for n, a in b["pass"].items()])
        R = pd.DataFrame([{"Player": n, "Car": r[0], "Yds": r[1], "Avg": round(r[1] / r[0], 1) if r[0] else 0.0, "TD": r[2], "Long": r[3]} for n, r in sorted(b["rush"].items(), key=lambda kv: -kv[1][1]) if r[0]])
        C = pd.DataFrame([{"Player": n, "Tgt": e[0], "Rec": e[1], "Yds": e[2], "TD": e[3], "Long": e[4]} for n, e in sorted(b["rec"].items(), key=lambda kv: (-kv[1][2], -kv[1][0])) if n])
        tm = b["team"]
        T = {"Total yards": tm["yards"], "Passing": tm["pass_yds"], "Rushing": tm["rush_yds"], "Plays": tm["plays"], "Yards per play": round(tm["yards"] / tm["plays"], 1) if tm["plays"] else 0.0,
             "First downs": tm["first"], "3rd down": f"{tm['third'][0]}/{tm['third'][1]}", "4th down": f"{tm['fourth'][0]}/{tm['fourth'][1]}", "Sacks taken": tm["sacks"], "Turnovers": tm["turn"],
             "Field goals": f"{b['kick']['FG'][0]}/{b['kick']['FG'][1]}", "Punts": tm["punts"]}
        res[t] = {"pass": P, "rush": R, "rec": C, "team": T}
    return res


# =====================================================================
# DRIVE ANIMATION (runs in the browser)
# =====================================================================
ANIM_HTML = r"""
<style>
*{box-sizing:border-box}
body{margin:0;font-family:system-ui,'Segoe UI',Arial,sans-serif;color:#e8eaed;background:transparent}
#wrap{background:#14181f;border-radius:10px;padding:12px}
#sb{display:flex;align-items:center;justify-content:space-between;gap:10px;margin-bottom:8px}
.team{display:flex;align-items:center;gap:10px;font-weight:700;font-size:20px}
.chip{width:12px;height:36px;border-radius:3px}
.score{font-size:36px;font-variant-numeric:tabular-nums;min-width:48px;text-align:center}
#mid{text-align:center;font-size:14px;color:#aab;line-height:1.5}
canvas{width:100%;display:block;border-radius:6px;background:#2b6b34}
#ctl{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin:10px 0}
button,select{background:#2a3140;color:#fff;border:1px solid #3b4558;border-radius:6px;padding:6px 12px;font-size:14px;cursor:pointer}
button:hover{background:#364055}
input[type=range]{flex:1;min-width:160px}
#info{font-size:14px;min-height:44px;margin-bottom:8px;line-height:1.45}
#cols{display:flex;gap:12px;flex-wrap:wrap}
#statsbox{flex:1 1 380px}
#listbox{flex:1 1 440px;max-height:240px;overflow-y:auto;border:1px solid #2c3442;border-radius:6px}
table{border-collapse:collapse;width:100%;font-size:13px}
th,td{padding:4px 6px;text-align:right;border-bottom:1px solid #262d3a;white-space:nowrap}
th{position:sticky;top:0;background:#14181f;z-index:1}
th:first-child,td:first-child{text-align:left}
td.res{text-align:left;white-space:normal}
tr.cur td{background:#2a3550}
tr.row{cursor:pointer}
tr.row:hover td{background:#242c3b}
tr.dim td{opacity:.4}
.hint{font-size:12px;color:#8a93a3;margin-top:6px}
#wp{background:#1b212c;margin-top:8px;cursor:pointer}
@keyframes pop{0%{transform:scale(1)}30%{transform:scale(1.5);color:#f5c518}100%{transform:scale(1)}}
.score.pop{animation:pop .9s ease-out}
label.opt{font-size:13px;color:#aab;display:flex;align-items:center;gap:5px}
</style>
<div id="wrap">
  <div id="sb">
    <div class="team"><div class="chip" id="chipA"></div><span id="nameA"></span><span class="score" id="scoreA">0</span></div>
    <div id="mid"></div>
    <div class="team"><span class="score" id="scoreH">0</span><span id="nameH"></span><div class="chip" id="chipH"></div></div>
  </div>
  <canvas id="field" width="1000" height="300"></canvas>
  <canvas id="wp" width="1000" height="170" title="Click to jump to a drive"></canvas>
  <div id="ctl">
    <button id="bRestart" title="Restart">&#9198; Restart</button>
    <button id="bPrev" title="Previous drive">&#9664; Prev</button>
    <button id="bPlay">&#9654; Play</button>
    <button id="bNext" title="Next drive">Next &#9654;</button>
    <label style="font-size:13px;color:#aab">Speed <select id="spd"><option value="0.5">0.5x</option><option value="1">1x</option><option value="2" selected>2x</option><option value="4">4x</option><option value="8">8x</option></select></label>
    <label class="opt"><input type="checkbox" id="cel" checked> Celebrate scores</label>
    <input type="range" id="slider" min="1" value="1">
  </div>
  <div id="info"></div>
  <div id="cols">
    <div id="statsbox"></div>
    <div id="listbox"><table id="list"></table></div>
  </div>
  <div class="hint">Home team attacks to the right, away team to the left. Click any drive in the list, or a point on the win-chance chart, to jump to it. The win-chance line is an estimate from the score, the time left and each team's pre-game rating.</div>
</div>
<script>
const G = __DATA__;
const D = G.drives, N = D.length;
const cv = document.getElementById('field'), cx = cv.getContext('2d');
const W = cv.width, H = cv.height, YP = W / 120;
const SEG_MS = 520, HOLD_MS = 1700;
let cur = 0, seg = 0, segT = 0, phase = 'move', holdT = 0, shown = -1, playing = false, speed = 2, last = null;
let parts = [], pdt = 16, celebOn = true;
const LABEL = {TD:'TOUCHDOWN', FG:'FIELD GOAL IS GOOD', FGX:'FIELD GOAL MISSED', PUNT:'PUNT', INT:'INTERCEPTION', FUM:'FUMBLE', DOWNS:'TURNOVER ON DOWNS', END:'END OF HALF', KNEEL:'KNEEL DOWNS'};
const BCOL = {TD:'#f5c518', FG:'#7bd88f', FGX:'#f59e0b', PUNT:'#9aa4b5', INT:'#ef4444', FUM:'#ef4444', DOWNS:'#f59e0b', END:'#9aa4b5', KNEEL:'#9aa4b5'};
function lite(hex, a){ const n = parseInt(hex.slice(1), 16); let r = n >> 16, g = (n >> 8) & 255, b = n & 255; r = Math.round(r + (255 - r) * a); g = Math.round(g + (255 - g) * a); b = Math.round(b + (255 - b) * a); return 'rgb(' + r + ',' + g + ',' + b + ')'; }
const colOf = t => (t === G.home ? G.hc : G.ac);
function px(x){ return (10 + x) * YP; }
document.getElementById('nameH').textContent = G.home; document.getElementById('nameA').textContent = G.away;
document.getElementById('chipH').style.background = G.hc; document.getElementById('chipA').style.background = G.ac;
const slider = document.getElementById('slider'); slider.max = N;

function drawField(){
  for (let i = 0; i < 24; i++){ cx.fillStyle = (i % 2) ? '#2f7a3a' : '#2b6b34'; cx.fillRect(px(i * 100 / 20 * 0) + 0, 0, 0, 0); }
  cx.fillStyle = '#2b6b34'; cx.fillRect(0, 0, W, H);
  for (let i = 0; i < 20; i++){ cx.fillStyle = (i % 2) ? '#2f7a3a' : '#2a6833'; cx.fillRect(px(i * 5), 0, 5 * YP, H); }
  cx.fillStyle = G.hc; cx.fillRect(0, 0, 10 * YP, H); cx.fillStyle = G.ac; cx.fillRect(W - 10 * YP, 0, 10 * YP, H);
  cx.fillStyle = 'rgba(255,255,255,.85)'; cx.font = 'bold 22px system-ui'; cx.textAlign = 'center';
  cx.save(); cx.translate(5 * YP, H / 2); cx.rotate(-Math.PI / 2); cx.fillText(G.home, 0, 8); cx.restore();
  cx.save(); cx.translate(W - 5 * YP, H / 2); cx.rotate(Math.PI / 2); cx.fillText(G.away, 0, 8); cx.restore();
  cx.strokeStyle = 'rgba(255,255,255,.75)'; cx.lineWidth = 2;
  for (let y = 0; y <= 100; y += 5){ cx.lineWidth = (y % 10 === 0) ? 2 : 1; cx.beginPath(); cx.moveTo(px(y), 0); cx.lineTo(px(y), H); cx.stroke(); }
  cx.fillStyle = 'rgba(255,255,255,.8)'; cx.font = 'bold 16px system-ui';
  for (let y = 10; y <= 90; y += 10){ const lab = y <= 50 ? y : 100 - y; cx.fillText(lab, px(y), 26); cx.fillText(lab, px(y), H - 12); }
  cx.lineWidth = 1;
  for (let y = 1; y < 100; y++){ if (y % 5){ cx.beginPath(); cx.moveTo(px(y), H * 0.36); cx.lineTo(px(y), H * 0.36 + 6); cx.moveTo(px(y), H * 0.64 - 6); cx.lineTo(px(y), H * 0.64); cx.stroke(); } }
}

function curPos(){
  const d = D[cur], xs = d.xs, ys = d.ys;
  const i = Math.min(seg, xs.length - 2), t = (phase === 'hold') ? 1 : segT;
  const e = t < .5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2;
  return { x: xs[i] + (xs[i + 1] - xs[i]) * e, y: ys[i] + (ys[i + 1] - ys[i]) * e, i: i };
}

function draw(){
  drawField();
  const d = D[cur], c = curPos(), col = colOf(d.team);
  const pts = []; for (let k = 0; k <= c.i; k++) pts.push([px(d.xs[k]), d.ys[k] * H]); pts.push([px(c.x), c.y * H]);
  // line of scrimmage at the start of the drive
  cx.setLineDash([6, 5]); cx.strokeStyle = '#4da3ff'; cx.lineWidth = 3; cx.beginPath(); cx.moveTo(px(d.xs[0]), 0); cx.lineTo(px(d.xs[0]), H); cx.stroke(); cx.setLineDash([]);
  cx.lineJoin = 'round'; cx.lineCap = 'round';
  cx.strokeStyle = 'rgba(255,255,255,.95)'; cx.lineWidth = 10; cx.beginPath(); pts.forEach((p, k) => k ? cx.lineTo(p[0], p[1]) : cx.moveTo(p[0], p[1])); cx.stroke();
  cx.strokeStyle = col; cx.lineWidth = 6; cx.beginPath(); pts.forEach((p, k) => k ? cx.lineTo(p[0], p[1]) : cx.moveTo(p[0], p[1])); cx.stroke();
  for (let k = 0; k <= c.i; k++){ cx.fillStyle = '#fff'; cx.beginPath(); cx.arc(px(d.xs[k]), d.ys[k] * H, 4, 0, 7); cx.fill(); }
  const dir = (D[cur].side === 'home') ? 1 : -1;
  cx.save(); cx.translate(px(c.x), c.y * H); cx.scale(dir, 1);
  cx.fillStyle = '#8b4513'; cx.strokeStyle = '#fff'; cx.lineWidth = 2; cx.beginPath(); cx.ellipse(0, 0, 13, 7.5, 0, 0, 7); cx.fill(); cx.stroke();
  cx.beginPath(); cx.moveTo(-5, 0); cx.lineTo(5, 0); cx.stroke(); cx.restore();
  if (phase === 'hold'){
    let lab = LABEL[d.code] || d.code;
    if (d.def_pts > 0) lab = (d.code === 'INT') ? 'PICK-SIX' : 'SCOOP AND SCORE';
    const bc = d.def_pts > 0 ? '#ef4444' : (BCOL[d.code] || '#fff');
    cx.fillStyle = 'rgba(10,12,16,.78)'; const bw = 520, bh = 74, bx = (W - bw) / 2, by = H / 2 - bh / 2;
    cx.beginPath(); cx.roundRect ? cx.roundRect(bx, by, bw, bh, 12) : cx.rect(bx, by, bw, bh); cx.fill();
    cx.textAlign = 'center'; cx.fillStyle = bc; cx.font = 'bold 30px system-ui'; cx.fillText(lab, W / 2, by + 36);
    cx.fillStyle = '#e8eaed'; cx.font = '15px system-ui';
    const sub = d.def_pts > 0 ? ('+' + d.def_pts + ' ' + (d.team === G.home ? G.away : G.home)) : (d.pts > 0 ? ('+' + d.pts + ' ' + d.team) : (d.plays + ' plays, ' + d.yds + ' yds, ' + d.time));
    cx.fillText(sub, W / 2, by + 60);
  }
  drawParts();
  drawWP();
}

function statsFor(upto){
  const out = {}; [G.home, G.away].forEach(t => out[t] = {dr: 0, pl: 0, yd: 0, top: 0, td: 0, fg: 0, pu: 0, to: 0});
  for (let i = 0; i <= upto; i++){ const d = D[i], s = out[d.team]; s.dr++; s.pl += d.plays; s.yd += d.yds; s.top += d.mins; if (d.code === 'TD') s.td++; if (d.code === 'FG') s.fg++; if (d.code === 'PUNT') s.pu++; if (d.code === 'INT' || d.code === 'FUM') s.to++; }
  return out;
}
const mm = m => { const s = Math.round(Math.max(m, 0) * 60); return Math.floor(s / 60) + ':' + String(s % 60).padStart(2, '0'); };

function refreshUI(){
  const d = D[cur];
  document.getElementById('scoreH').textContent = shown >= 0 ? D[shown].hs : 0;
  document.getElementById('scoreA').textContent = shown >= 0 ? D[shown].as : 0;
  document.getElementById('mid').innerHTML = d.when + '<br>Drive ' + (cur + 1) + ' of ' + N;
  let s = '<b style="color:' + lite(colOf(d.team), .35) + '">' + d.team + '</b> ball at <b>' + d.start_lbl + '</b>' + (d.note ? ' &middot; <i>' + d.note + '</i>' : '');
  s += (shown >= cur) ? '<br>' + d.text + ' &mdash; ' + d.plays + ' plays, ' + d.yds + ' yds, ' + d.time : '<br><span style="color:#8a93a3">Driving&hellip;</span>';
  document.getElementById('info').innerHTML = s;
  const st = statsFor(shown);
  let h = '<table><tr><th>Drive stats so far</th><th>Drives</th><th>Plays</th><th>Yards</th><th>TOP</th><th>TD</th><th>FG</th><th>Punts</th><th>TO</th></tr>';
  [G.away, G.home].forEach(t => { const x = st[t]; h += '<tr><td style="color:' + lite(colOf(t), .35) + ';font-weight:700">' + t + '</td><td>' + x.dr + '</td><td>' + x.pl + '</td><td>' + x.yd + '</td><td>' + mm(x.top) + '</td><td>' + x.td + '</td><td>' + x.fg + '</td><td>' + x.pu + '</td><td>' + x.to + '</td></tr>'; });
  document.getElementById('statsbox').innerHTML = h + '</table>';
  const rows = document.querySelectorAll('#list tr.row');
  rows.forEach((r, i) => { r.classList.toggle('cur', i === cur); r.classList.toggle('dim', i > shown && i !== cur); });
  if (rows[cur]){ const box = document.getElementById('listbox'); box.scrollTop = Math.max(0, rows[cur].offsetTop - 60); }
  slider.value = cur + 1;
}

function buildList(){
  let h = '<tr><th>#</th><th>Team</th><th>Clock</th><th>Plays-Yds</th><th style="text-align:left">Result</th><th>Score</th></tr>';
  D.forEach((d, i) => { h += '<tr class="row" data-i="' + i + '"><td>' + (i + 1) + '</td><td style="color:' + lite(colOf(d.team), .35) + ';font-weight:700">' + d.team + '</td><td>' + d.when + '</td><td>' + d.plays + '-' + d.yds + '</td><td class="res">' + d.text + '</td><td>' + G.away + ' ' + d.as + ' - ' + G.home + ' ' + d.hs + '</td></tr>'; });
  const t = document.getElementById('list'); t.innerHTML = h;
  t.querySelectorAll('tr.row').forEach(r => r.addEventListener('click', () => jump(parseInt(r.dataset.i))));
}

function celebrate(){
  const d = D[cur];
  if (!celebOn || !(d.pts > 0 || d.def_pts > 0)) return;
  const scorer = d.def_pts > 0 ? (d.team === G.home ? G.away : G.home) : d.team;
  const big = d.pts >= 6 || d.def_pts > 0, n = big ? 120 : 45;
  const base = colOf(scorer), pal = [lite(base, .15), '#ffffff', '#f5c518', base];
  const ex = px(d.xs[d.xs.length - 1]), ey = H * 0.5;
  for (let i = 0; i < n; i++){
    const a = Math.random() * Math.PI * 2, v = 2 + Math.random() * (big ? 9 : 5);
    parts.push({x: ex, y: ey, vx: Math.cos(a) * v, vy: Math.sin(a) * v - 3, life: 1, col: pal[i % pal.length], s: 3 + Math.random() * 4, r: Math.random() * 6});
  }
  const el = document.getElementById(scorer === G.home ? 'scoreH' : 'scoreA');
  el.classList.remove('pop'); void el.offsetWidth; el.classList.add('pop');
}
function drawParts(){
  if (!parts.length) return;
  const k = pdt / 16;
  parts = parts.filter(p => p.life > 0);
  parts.forEach(p => {
    p.vy += 0.22 * k; p.x += p.vx * k; p.y += p.vy * k; p.vx *= 0.995; p.life -= pdt / 1700; p.r += 0.2 * k;
    cx.globalAlpha = Math.max(p.life, 0); cx.fillStyle = p.col;
    cx.save(); cx.translate(p.x, p.y); cx.rotate(p.r); cx.fillRect(-p.s / 2, -p.s / 4, p.s, p.s / 2); cx.restore();
  });
  cx.globalAlpha = 1;
}
const wc = document.getElementById('wp'), wx = wc.getContext('2d');
const WPL = 46, WPR = 14, WPT = 18, WPB = 22;
function wpX(i){ return WPL + (wc.width - WPL - WPR) * i / N; }
function wpY(p){ return WPT + (wc.height - WPT - WPB) * (1 - p); }
function drawWP(){
  const w = wc.width, h = wc.height, wp = G.wp;
  wx.fillStyle = '#1b212c'; wx.fillRect(0, 0, w, h);
  wx.font = '12px system-ui'; wx.lineWidth = 1;
  [0, .25, .5, .75, 1].forEach(p => {
    wx.strokeStyle = (p === .5) ? '#56627a' : '#2c3442'; wx.setLineDash(p === .5 ? [5, 4] : []);
    wx.beginPath(); wx.moveTo(WPL, wpY(p)); wx.lineTo(w - WPR, wpY(p)); wx.stroke();
    wx.fillStyle = '#8a93a3'; wx.textAlign = 'right'; wx.fillText(Math.round(p * 100) + '%', WPL - 6, wpY(p) + 4);
  });
  wx.setLineDash([]);
  wx.textAlign = 'left'; wx.font = 'bold 12px system-ui';
  wx.fillStyle = lite(G.hc, .35); wx.fillText(G.home + ' win chance', WPL + 8, WPT + 12);
  wx.fillStyle = lite(G.ac, .35); wx.fillText(G.away + ' win chance', WPL + 8, h - WPB - 6);
  const upto = Math.max(shown + 1, 0);
  wx.strokeStyle = 'rgba(255,255,255,.16)'; wx.lineWidth = 2; wx.beginPath();
  wp.forEach((p, i) => i ? wx.lineTo(wpX(i), wpY(p)) : wx.moveTo(wpX(i), wpY(p))); wx.stroke();
  for (let i = 1; i <= upto && i < wp.length; i++){
    const mid = (wp[i] + wp[i - 1]) / 2;
    wx.fillStyle = mid >= .5 ? G.hc : G.ac; wx.globalAlpha = .45;
    wx.beginPath(); wx.moveTo(wpX(i - 1), wpY(.5)); wx.lineTo(wpX(i - 1), wpY(wp[i - 1])); wx.lineTo(wpX(i), wpY(wp[i])); wx.lineTo(wpX(i), wpY(.5)); wx.closePath(); wx.fill();
    wx.globalAlpha = 1;
  }
  wx.strokeStyle = '#ffffff'; wx.lineWidth = 3; wx.beginPath();
  for (let i = 0; i <= upto && i < wp.length; i++) i ? wx.lineTo(wpX(i), wpY(wp[i])) : wx.moveTo(wpX(i), wpY(wp[i]));
  wx.stroke();
  const k = Math.min(upto, wp.length - 1), pv = wp[k];
  wx.fillStyle = '#ffffff'; wx.beginPath(); wx.arc(wpX(k), wpY(pv), 5, 0, 7); wx.fill();
  const lead = pv >= .5 ? G.home : G.away, shownP = Math.round(Math.max(pv, 1 - pv) * 100);
  wx.fillStyle = '#e8eaed'; wx.font = 'bold 13px system-ui'; wx.textAlign = (k > N * 0.8) ? 'right' : 'left';
  wx.fillText(lead + ' ' + shownP + '%', wpX(k) + ((k > N * 0.8) ? -10 : 10), wpY(pv) + (pv >= .5 ? 16 : -8));
  wx.fillStyle = '#8a93a3'; wx.font = '11px system-ui'; wx.textAlign = 'center';
  wx.fillText('Kickoff', wpX(0) + 10, h - 6); wx.fillText('Final', wpX(N) - 6, h - 6);
}
wc.addEventListener('click', e => {
  const r = wc.getBoundingClientRect(), x = (e.clientX - r.left) * wc.width / r.width;
  const i = Math.round((x - WPL) / (wc.width - WPL - WPR) * N);
  jump(Math.max(0, Math.min(N - 1, i - 1)));
});
document.getElementById('cel').onchange = e => { celebOn = e.target.checked; };
function startDrive(){ seg = 0; segT = 0; phase = 'move'; holdT = 0; refreshUI(); }
function jump(i){ cur = Math.max(0, Math.min(N - 1, i)); shown = cur - 1; startDrive(); }
function tick(dt){
  const nseg = D[cur].xs.length - 1;
  if (phase === 'move'){
    segT += dt / SEG_MS;
    while (segT >= 1 && seg < nseg - 1){ segT -= 1; seg++; }
    if (seg >= nseg - 1 && segT >= 1){ segT = 1; phase = 'hold'; holdT = 0; shown = cur; refreshUI(); celebrate(); }
  } else {
    holdT += dt;
    if (holdT >= HOLD_MS){ if (cur < N - 1){ cur++; startDrive(); } else { playing = false; setLabel(); } }
  }
}
function setLabel(){ document.getElementById('bPlay').innerHTML = playing ? '&#9208; Pause' : '&#9654; Play'; }
function loop(now){
  if (last === null) last = now;
  const raw = Math.min(now - last, 100); pdt = raw; const dt = raw * speed; last = now;
  if (playing) tick(dt);
  draw();
  requestAnimationFrame(loop);
}
document.getElementById('bPlay').onclick = () => { if (!playing && cur === N - 1 && shown === N - 1) jump(0); playing = !playing; setLabel(); };
document.getElementById('bRestart').onclick = () => { jump(0); };
document.getElementById('bPrev').onclick = () => jump(cur - 1);
document.getElementById('bNext').onclick = () => { if (cur < N - 1){ shown = cur; jump(cur + 1); shown = cur - 1; refreshUI(); } };
document.getElementById('spd').onchange = e => { speed = parseFloat(e.target.value); };
slider.oninput = () => jump(parseInt(slider.value) - 1);
buildList(); refreshUI(); setLabel(); requestAnimationFrame(loop);
</script>
"""


def _wp_home(margin, pre, rem):
    """Rough home win chance from the score margin, minutes left in regulation, and the pre-game expected margin."""
    f = max(rem, 0.0) / 60.0
    if f <= 0.0:
        return 1.0 if margin > 0 else (0.0 if margin < 0 else 0.5)
    z = (margin + pre * f) / (13.3 * math.sqrt(f))
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def win_curve(drives, pre):
    """Home win chance before the game and after each drive (list of len(drives)+1)."""
    out = [_wp_home(0.0, pre, 60.0)]
    for d in drives:
        try:
            lab, clk = str(d["when"]).split(" ", 1)
            mm_, ss_ = clk.split(":")
            t = int(mm_) + int(ss_) / 60.0
            rem0 = 0.0 if lab == "OT" else (4 - int(lab[1])) * 15 + t
        except Exception:
            rem0 = 0.0
        rem1 = max(rem0 - float(d["mins"]), 0.0)
        out.append(round(_wp_home(float(d["hs"]) - float(d["as"]), pre, rem1), 4))
    return out


def anim_payload(g, pre=0.0):
    h, a = g["home"], g["away"]
    r = random.Random(11)
    drives = []
    for d in g["drives"]:
        is_home = d["team"] == h
        s, e = float(d["start"]), float(d["end"])
        k = max(1, min(int(d["plays"]), 9))
        ws = [r.expovariate(1.0) + 0.15 for _ in range(k)]
        tot = sum(ws)
        pos, acc = [s], 0.0
        for w in ws:
            acc += w / tot
            pos.append(s + (e - s) * acc)
        pos[-1] = e
        pos = [min(max(x, 0.0), 100.0) for x in pos]
        xs = pos if is_home else [100.0 - x for x in pos]
        ys = [0.5] + [r.uniform(0.28, 0.72) for _ in range(len(pos) - 1)]
        drives.append({"team": d["team"], "side": "home" if is_home else "away", "when": d["when"], "plays": int(d["plays"]), "yds": int(d["yds"]), "time": mmss(d["mins"]), "mins": float(d["mins"]), "code": d["code"], "text": d["text"], "pts": int(d["pts"]), "def_pts": int(d["def_pts"]), "hs": int(d["hs"]), "as": int(d["as"]), "start_lbl": yl(d["start"]), "note": d["note"], "xs": [round(x, 2) for x in xs], "ys": [round(y, 3) for y in ys]})
    return {"home": h, "away": a, "hc": COLORS.get(h, "#555555"), "ac": COLORS.get(a, "#888888"), "drives": drives, "wp": win_curve(g["drives"], pre)}


def show_html(html, height):
    if hasattr(st, "iframe"):
        st.iframe(html.strip(), height=height)
    else:
        components.html(html, height=height, scrolling=False)


def build_anim_html(g, pre=0.0):
    data = json.dumps(anim_payload(g, pre)).replace("</", "<\\/")
    return ANIM_HTML.replace("__DATA__", data)


# =====================================================================
# INTERACTIVE FIELD (plays on the field, runs in the browser)
# =====================================================================
FIELD_HTML = r"""
<style>
*{box-sizing:border-box}
html,body{margin:0;padding:0}
body{font-family:system-ui,-apple-system,'Segoe UI',Roboto,Arial,sans-serif;color:#e8eaed;background:transparent;-webkit-text-size-adjust:100%}
#wrap{background:#14181f;border-radius:12px;padding:10px;max-width:1120px;margin:0 auto}
#sb{display:flex;align-items:center;justify-content:space-between;gap:8px;margin-bottom:8px}
.team{display:flex;align-items:center;gap:8px;font-weight:700;font-size:18px;min-width:0}
.team span.nm{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.chip{width:10px;height:32px;border-radius:3px;flex:none}
.score{font-size:32px;font-variant-numeric:tabular-nums;min-width:38px;text-align:center;line-height:1}
#mid{text-align:center;font-size:13px;color:#aab;line-height:1.35;flex:none}
#mid b{color:#f1f3f6;font-size:15px}
#fieldbox{position:relative;width:100%}
canvas#field{display:block;width:100%;border-radius:8px;background:#2b6b34;touch-action:pan-y}
#banner{position:absolute;left:50%;top:50%;transform:translate(-50%,-50%);pointer-events:none;text-align:center;opacity:0;transition:opacity .25s;background:rgba(10,12,16,.82);border-radius:12px;padding:10px 22px;white-space:nowrap}
#banner b{display:block;font-size:26px;letter-spacing:.5px}
#banner span{font-size:13px;color:#d6dbe3}
#strip{width:100%;height:46px;display:block;margin-top:6px;border-radius:6px;background:#1b212c}
#ctl{display:flex;flex-wrap:wrap;gap:6px;align-items:center;margin:8px 0}
button,select{background:#2a3140;color:#fff;border:1px solid #3b4558;border-radius:8px;padding:9px 12px;font-size:14px;cursor:pointer;min-height:40px;font-family:inherit}
button:hover{background:#364055}
button.on{background:#3a5fcd;border-color:#5b7fe8}
button.big{background:#2f7d45;border-color:#43a35f;font-weight:700;min-width:96px}
input[type=range]{flex:1 1 100%;min-width:120px;height:28px}
label.opt{font-size:13px;color:#aab;display:flex;align-items:center;gap:5px}
#info{font-size:15px;line-height:1.4;margin:6px 0;min-height:46px}
#info .at{color:#9fb0cc;font-size:13px}
#card{display:none;background:#1f2634;border:1px solid #3b4558;border-radius:10px;padding:8px 12px;margin:6px 0;font-size:14px;line-height:1.45}
#card b{font-size:15px}
.cols{display:flex;gap:10px;flex-wrap:wrap}
.cols>div{flex:1 1 420px;min-width:0}
canvas#wp{width:100%;display:block;background:#1b212c;border-radius:8px;cursor:pointer;margin-top:6px}
table{border-collapse:collapse;width:100%;font-size:13px}
th,td{padding:5px 6px;text-align:right;border-bottom:1px solid #262d3a;white-space:nowrap}
th{position:sticky;top:0;background:#14181f;z-index:1;font-weight:600;color:#9aa4b5}
th:first-child,td:first-child{text-align:left}
td.tx{text-align:left;white-space:normal;line-height:1.3}
#listbox{max-height:300px;overflow-y:auto;border:1px solid #2c3442;border-radius:8px;margin-top:6px}
tr.row{cursor:pointer}
tr.row:hover td{background:#242c3b}
tr.cur td{background:#2a3550}
tr.dim td{opacity:.42}
tr.key td.tx{font-weight:600}
.flt{display:flex;gap:6px;flex-wrap:wrap;margin-top:6px}
.flt button{padding:5px 10px;min-height:32px;font-size:13px}
.hint{font-size:12px;color:#8a93a3;margin-top:8px;line-height:1.4}
@keyframes pop{0%{transform:scale(1)}30%{transform:scale(1.5);color:#f5c518}100%{transform:scale(1)}}
.score.pop{animation:pop .9s ease-out}
#wxline{display:none;align-items:center;gap:8px;flex-wrap:wrap;font-size:12px;color:#aab;margin:0 0 6px}
#wxarrow{display:inline-block;color:#8fb3ff;font-size:14px}
@media (pointer:coarse){button,select{min-height:46px;font-size:15px;padding:10px 13px}.flt button{min-height:38px}input[type=range]{height:38px}label.opt{font-size:14px;gap:7px}label.opt input{width:20px;height:20px}}
html.fsmode,html.fsmode body{background:#0b1220;overscroll-behavior:contain}
#wrap.fs{max-width:none;border-radius:0;min-height:100vh}
@media (max-height:520px) and (orientation:landscape){#wrap.fs{padding:6px}#wrap.fs .cols,#wrap.fs .hint{display:none}#wrap.fs #info{min-height:30px;font-size:14px}#wrap.fs #ctl{margin:4px 0}}
@media (max-width:640px){th,td{padding:5px 4px;font-size:12px}.team{font-size:15px}.score{font-size:28px}button,select{padding:8px 9px;font-size:13px}#banner b{font-size:20px}}
/* v16 look: team-colored scoreboard, round main controls, tidy options panel, nicer banner */
#sb{padding:8px 12px;border-radius:12px;background:#1b202b;background:linear-gradient(90deg,color-mix(in srgb,var(--hc,#555) 78%,#10141c) 0%,#151a25 40%,#151a25 60%,color-mix(in srgb,var(--ac,#888) 78%,#10141c) 100%);border:1px solid rgba(255,255,255,.12);box-shadow:0 6px 18px rgba(0,0,0,.3)}
.score{text-shadow:0 1px 6px rgba(0,0,0,.45)}
#ctl{gap:8px}
#ctl button.rnd{border-radius:50%;width:44px;height:44px;min-width:44px;min-height:44px;padding:0;font-size:16px;display:inline-grid;place-items:center}
#ctl button.big{width:54px;height:54px;min-width:54px;min-height:54px;font-size:20px}
#ctl select#spd{border-radius:999px;padding:8px 14px}
#more{display:none;flex:1 1 100%;flex-wrap:wrap;gap:8px 12px;align-items:center;padding:10px 12px;border:1px solid #2c3442;border-radius:12px;background:#10141b}
#more.open{display:flex}
#more button{padding:7px 11px;min-height:38px;font-size:13px}
#banner{background:linear-gradient(90deg,rgba(10,12,16,.9),rgba(10,12,16,.82));border:1px solid rgba(255,255,255,.22);box-shadow:0 12px 34px rgba(0,0,0,.55);border-radius:14px}
#banner.show{animation:bslide .45s cubic-bezier(.2,1,.3,1)}
@keyframes bslide{from{transform:translate(-50%,-30%) scale(.88);opacity:0}to{transform:translate(-50%,-50%) scale(1);opacity:1}}
</style>
<div id="wrap">
  <div id="sb">
    <div class="team"><div class="chip" id="chipH"></div><span class="nm" id="nameH"></span><span class="score" id="scoreH">0</span></div>
    <div id="mid"></div>
    <div class="team"><span class="score" id="scoreA">0</span><span class="nm" id="nameA"></span><div class="chip" id="chipA"></div></div>
  </div>
  <div id="wxline"></div>
  <div id="fieldbox"><canvas id="field"></canvas><div id="banner"></div></div>
  <canvas id="strip"></canvas>
  <div id="info"></div>
  <div id="card"></div>
  <div id="ctl">
    <button id="bPlay" class="big rnd" title="Play or pause (space bar)" aria-label="Play or pause">&#9654;</button>
    <button id="bPrev" class="rnd" title="Previous play" aria-label="Previous play">&#9664;</button>
    <button id="bNext" class="rnd" title="Next play" aria-label="Next play">&#9654;</button>
    <select id="spd" title="Speed"><option value="0.5">0.5x</option><option value="1">1x</option><option value="2" selected>2x</option><option value="4">4x</option><option value="8">8x</option></select>
    <button id="bMore" class="rnd" title="More options" aria-label="More options">&#8943;</button>
    <input type="range" id="slider" min="1" value="1">
    <div id="more">
      <button id="bDPrev" title="Previous drive">&#9664;&#9664; Drive</button>
      <button id="bDNext" title="Next drive">Drive &#9654;&#9654;</button>
      <button id="bKey" title="Jump to the next big play">&#11088; Key play</button>
      <button id="bRep" title="Replay this play">&#8635; Replay</button>
      <label class="opt"><input type="checkbox" id="rts" checked> Routes</label>
      <label class="opt"><input type="checkbox" id="cel" checked> Celebrate</label>
      <label class="opt"><input type="checkbox" id="bat"> Battery saver</label>
      <select id="lk" title="Field look"><option value="day">Look: day</option><option value="night">Look: night</option></select>
      <select id="wxsel" title="Weather (just for looks, it does not change the game)"><option value="auto">Weather: auto</option><option value="clear">Weather: clear</option><option value="rain">Weather: rain</option><option value="snow">Weather: snow</option><option value="windy">Weather: windy</option></select>
      <button id="bFs" title="Fill the screen (rotate your phone for a wider field)">&#9974; Expand</button>
    </div>
  </div>
  <div class="cols">
    <div><canvas id="wp"></canvas><div id="stats" style="overflow-x:auto"></div></div>
    <div>
      <div class="flt" id="flt"></div>
      <div id="listbox"><table id="list"></table></div>
    </div>
  </div>
  <div class="hint">Tap or click any player for his stats so far. Tap the field to pause or resume. On a phone, swipe the field left or right to step plays, and use Expand to fill the screen (rotate for a wider field). Click the win-chance chart, a play in the list, or drag the slider to jump around. Keys: space = play/pause, arrows = step plays. Home team attacks to the right (or up on a phone).</div>
</div>
<script>
const G = __DATA__;
const P = G.plays, NP = P.length, HOME = G.home, AWAY = G.away;
const FW = 53.3, CY = FW / 2;
const $ = id => document.getElementById(id);
const cv = $('field'), cx = cv.getContext('2d'), sc = $('strip'), sx = sc.getContext('2d');
const wc = $('wp'), wx = wc.getContext('2d');
let lastW = 0, lastH = 0, fsOn = false, batOn = false, visible = true, dirty = 8, lastDraw = 0, swiped = 0, wxMode = 'auto', wxP = [], wxS = [];
const poke = () => { dirty = 8; };
let vertical = false, cssW = 1000, cssH = 444, ppy = 8.3, dpr = 1, VIEW = 42, camX = 50, camTarget = 50;
let pi = 0, t = 0, playing = false, speed = 2, last = null, cur = null, phase = 'play', holdT = 0, parts = [], pdt = 16;
let celebOn = true, routesOn = true, filt = 'all', selected = null, celebrated = -1;
let lookNight = false, trail = [], arcTrail = [], lastTrailT = -1, noiseTile = null;
function hexA(hex, a){ const n = parseInt(hex.slice(1), 16); return 'rgba(' + (n >> 16) + ',' + ((n >> 8) & 255) + ',' + (n & 255) + ',' + a + ')'; }
function txtOn(hex){ const n = parseInt(hex.slice(1), 16), l = .299 * (n >> 16) + .587 * ((n >> 8) & 255) + .114 * (n & 255); return l > 150 ? '#12161d' : '#ffffff'; }
function getNoise(){
  if (noiseTile) return noiseTile;
  const c = document.createElement('canvas'); c.width = c.height = 160; const g = c.getContext('2d'), r = rs(11);
  for (let i = 0; i < 1500; i++){ g.fillStyle = r() < .5 ? 'rgba(255,255,255,.05)' : 'rgba(0,0,0,.07)'; g.fillRect(r() * 160, r() * 160, 1.3, 1 + r() * 2.2); }
  noiseTile = cx.createPattern(c, 'repeat'); return noiseTile;
}
const colOf = t => (t === HOME ? G.hc : G.ac);
function lite(hex, a){ const n = parseInt(hex.slice(1), 16); let r = n >> 16, g = (n >> 8) & 255, b = n & 255; r = Math.round(r + (255 - r) * a); g = Math.round(g + (255 - g) * a); b = Math.round(b + (255 - b) * a); return 'rgb(' + r + ',' + g + ',' + b + ')'; }
function rs(seed){ let s = (seed * 9301 + 49297) % 233280; return () => { s = (s * 9301 + 49297) % 233280; return s / 233280; }; }
const ease = u => u < .5 ? 2 * u * u : 1 - Math.pow(-2 * u + 2, 2) / 2;
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
$('nameH').textContent = HOME; $('nameA').textContent = AWAY; $('chipH').style.background = G.hc; $('chipA').style.background = G.ac; $('wrap').style.setProperty('--hc', G.hc); $('wrap').style.setProperty('--ac', G.ac);
$('slider').max = NP;

// ---------- layout ----------
function resize(){
  poke(); const box = $('fieldbox'); let w = Math.floor(box.clientWidth || 600); lastW = w;
  vertical = w < 640; dpr = Math.min(window.devicePixelRatio || 1, batOn ? 1.5 : 2.5);
  VIEW = vertical ? 44 : 120;
  if (vertical){ ppy = w / FW; cssH = Math.round(ppy * VIEW); } else { ppy = w / VIEW; cssH = Math.round(ppy * FW); }
  cssW = w; cv.style.height = cssH + 'px'; cv.width = Math.round(w * dpr); cv.height = Math.round(cssH * dpr);
  const sw = $('strip').clientWidth || w; sc.width = Math.round(sw * dpr); sc.height = Math.round(46 * dpr);
  const ww = wc.clientWidth || w; wc.style.height = (vertical ? 150 : 170) + 'px'; wc.width = Math.round(ww * dpr); wc.height = Math.round((vertical ? 150 : 170) * dpr);
  wxInit();
  fit();
}
function fit(){ if (fsOn) return; try { const h = Math.ceil($('wrap').getBoundingClientRect().height) + 8; if (Math.abs(h - lastH) > 2){ lastH = h; if (window.frameElement) window.frameElement.style.height = h + 'px'; } } catch (e) {} }   // measure the content itself, never the frame, so the frame can't keep growing
function S(X, Y){ return vertical ? [Y * ppy, cssH / 2 - (X - camX) * ppy] : [(X + 10) * ppy, Y * ppy]; }

// ---------- field drawing ----------
function rect(X0, X1, Y0, Y1){ const a = S(X0, Y0), b = S(X1, Y1); cx.fillRect(Math.min(a[0], b[0]), Math.min(a[1], b[1]), Math.abs(b[0] - a[0]), Math.abs(b[1] - a[1])); }
function line(X0, Y0, X1, Y1){ const a = S(X0, Y0), b = S(X1, Y1); cx.beginPath(); cx.moveTo(a[0], a[1]); cx.lineTo(b[0], b[1]); cx.stroke(); }
function drawField(){
  cx.setTransform(dpr, 0, 0, dpr, 0, 0);
  const fxOn = !batOn, ng = lookNight;
  const gr = vertical ? cx.createLinearGradient(0, 0, cssW, 0) : cx.createLinearGradient(0, 0, 0, cssH);
  gr.addColorStop(0, ng ? '#14502a' : '#2c8a3c'); gr.addColorStop(.5, ng ? '#1d6a31' : '#39a049'); gr.addColorStop(1, ng ? '#134a26' : '#297f37');
  cx.fillStyle = gr; cx.fillRect(0, 0, cssW, cssH);
  for (let i = -2; i < 22; i++){ cx.fillStyle = (i % 2) ? 'rgba(0,0,0,.055)' : 'rgba(255,255,255,.05)'; rect(i * 5, i * 5 + 5, 0, FW); }
  if (fxOn){ cx.fillStyle = getNoise(); cx.fillRect(0, 0, cssW, cssH); }
  // end zones: team color, light hatching, spaced team letters
  const ez = (X0, X1, col, nm, sgn) => {
    const a = S(X0, 0), b = S(X1, FW), x0 = Math.min(a[0], b[0]), y0 = Math.min(a[1], b[1]), w = Math.abs(b[0] - a[0]), h = Math.abs(b[1] - a[1]);
    cx.globalAlpha = .93; cx.fillStyle = col; cx.fillRect(x0, y0, w, h); cx.globalAlpha = 1;
    cx.save(); cx.beginPath(); cx.rect(x0, y0, w, h); cx.clip(); cx.strokeStyle = 'rgba(255,255,255,.07)'; cx.lineWidth = 2;
    for (let k = -h; k < w + h; k += 14){ cx.beginPath(); cx.moveTo(x0 + k, y0); cx.lineTo(x0 + k + h, y0 + h); cx.stroke(); }
    cx.restore();
    const p = S((X0 + X1) / 2, CY); cx.save(); cx.translate(p[0], p[1]); if (!vertical) cx.rotate(sgn * Math.PI / 2);
    const fs = vertical ? Math.min(10 * ppy * .6, cssW * .2) : Math.min(cssH * .2, 10 * ppy * .62);
    cx.fillStyle = txtOn(col); cx.globalAlpha = .92; cx.font = '900 ' + Math.round(Math.max(13, fs)) + 'px system-ui'; cx.textAlign = 'center'; cx.textBaseline = 'middle';
    cx.fillText(String(nm).split('').join(' '), 0, 0); cx.restore(); cx.globalAlpha = 1;
  };
  ez(-10, 0, G.hc, HOME, -1); ez(100, 110, G.ac, AWAY, 1);
  cx.strokeStyle = 'rgba(255,255,255,.85)';
  for (let X = 0; X <= 100; X += 5){ cx.lineWidth = (X % 10 === 0) ? 2 : 1.2; line(X, 0, X, FW); }
  cx.lineWidth = 1;
  for (let X = 1; X < 100; X++){ if (X % 5){ line(X, CY - 3.6, X, CY - 2.9); line(X, CY + 2.9, X, CY + 3.6); line(X, 0.6, X, 1.4); line(X, FW - 1.4, X, FW - 0.6); } }
  cx.fillStyle = 'rgba(255,255,255,.82)'; cx.font = '800 ' + Math.round(Math.max(12, ppy * 2.6)) + 'px system-ui'; cx.textAlign = 'center'; cx.textBaseline = 'middle';
  for (let X = 10; X <= 90; X += 10){
    const lab = X <= 50 ? X : 100 - X, a = S(X, 8), b = S(X, FW - 8);
    if (vertical){ cx.fillText(lab, a[0], a[1]); cx.fillText(lab, b[0], b[1]); }
    else { cx.save(); cx.translate(a[0], a[1]); cx.rotate(Math.PI); cx.fillText(lab, 0, 0); cx.restore(); cx.fillText(lab, b[0], b[1]); }
  }
  // midfield logo (home team)
  { const p = S(50, CY), r = ppy * 6; cx.save(); cx.translate(p[0], p[1]); cx.globalAlpha = .55; cx.fillStyle = G.hc; cx.beginPath(); cx.arc(0, 0, r, 0, 7); cx.fill();
    cx.globalAlpha = .9; cx.strokeStyle = 'rgba(255,255,255,.85)'; cx.lineWidth = 2.2; cx.beginPath(); cx.arc(0, 0, r * .84, 0, 7); cx.stroke();
    cx.fillStyle = txtOn(G.hc); cx.font = '900 ' + Math.round(r * .52) + 'px system-ui'; cx.textAlign = 'center'; cx.textBaseline = 'middle'; cx.fillText(HOME, 0, 1); cx.restore(); }
  cx.strokeStyle = '#f5c518'; cx.lineWidth = 3;
  [-10, 110].forEach(X => { line(X, CY - 3.1, X, CY + 3.1); });
  cx.lineWidth = 1;
  // lighting: vignette, and the night look with stadium-light glow
  const mn = Math.min(cssW, cssH), mx = Math.max(cssW, cssH);
  if (ng){
    cx.fillStyle = fxOn ? 'rgba(6,14,40,.42)' : 'rgba(0,0,30,.35)'; cx.fillRect(0, 0, cssW, cssH);
    if (fxOn) [[.28, .1], [.72, .1], [.28, .95], [.72, .95]].forEach(([fx, fy]) => { const rg = cx.createRadialGradient(cssW * fx, cssH * fy, 0, cssW * fx, cssH * fy, mx * .3); rg.addColorStop(0, 'rgba(255,250,225,.20)'); rg.addColorStop(1, 'rgba(255,250,225,0)'); cx.fillStyle = rg; cx.fillRect(0, 0, cssW, cssH); });
  }
  if (fxOn){ const vg = cx.createRadialGradient(cssW / 2, cssH / 2, mn * .35, cssW / 2, cssH / 2, mx * .62); vg.addColorStop(0, 'rgba(0,0,0,0)'); vg.addColorStop(1, ng ? 'rgba(0,0,0,.5)' : 'rgba(0,0,0,.3)'); cx.fillStyle = vg; cx.fillRect(0, 0, cssW, cssH); }
}

// ---------- entities and tracks ----------
function Ent(side, role, name, x, y){ return {side, role, name, x0: x, y0: y, tr: []}; }
function go(e, a, b, x, y){ const L = e.tr.length ? e.tr[e.tr.length - 1] : null; e.tr.push({t0: a, t1: Math.max(b, a + 1), x0: L ? L.x1 : e.x0, y0: L ? L.y1 : e.y0, x1: x, y1: y}); return e; }
function epos(e, tm){
  const tr = e.tr; if (!tr.length) return [e.x0, e.y0];
  for (let i = 0; i < tr.length; i++){ const s = tr[i]; if (tm < s.t0) return [s.x0, s.y0]; if (tm <= s.t1){ const u = ease((tm - s.t0) / (s.t1 - s.t0)); return [s.x0 + (s.x1 - s.x0) * u, s.y0 + (s.y1 - s.y0) * u]; } }
  const L = tr[tr.length - 1]; return [L.x1, L.y1];
}
function Ball(x, y){ return {x0: x, y0: y, tr: [], att: []}; }
function bgo(b, a, c, x, y, arc){ const L = b.tr.length ? b.tr[b.tr.length - 1] : null; b.tr.push({t0: a, t1: Math.max(c, a + 1), x0: L ? L.x1 : b.x0, y0: L ? L.y1 : b.y0, x1: x, y1: y, arc: arc || 0}); }
function battach(b, a, c, ent){ b.att.push({t0: a, t1: c, e: ent}); const p = epos(ent, c); const L = b.tr.length ? b.tr[b.tr.length - 1] : null; b.tr.push({t0: c, t1: c + 1, x0: p[0], y0: p[1], x1: p[0], y1: p[1], arc: 0}); }
function bpos(b, tm){
  for (const a of b.att){ if (tm >= a.t0 && tm <= a.t1){ const p = epos(a.e, tm); return [p[0], p[1], 0]; } }
  const tr = b.tr; if (!tr.length) return [b.x0, b.y0, 0];
  for (let i = 0; i < tr.length; i++){ const s = tr[i]; if (tm < s.t0) return [s.x0, s.y0, 0]; if (tm <= s.t1){ const u = (tm - s.t0) / (s.t1 - s.t0); return [s.x0 + (s.x1 - s.x0) * u, s.y0 + (s.y1 - s.y0) * u, (s.arc || 0) * 4 * u * (1 - u)]; } }
  const L = tr[tr.length - 1]; return [L.x1, L.y1, 0];
}

// ---------- real defenders (v17) ----------
const DGRP = {DE: 'DL', DT: 'DL', NT: 'DL', DL: 'DL', LB: 'LB', ILB: 'LB', OLB: 'LB', MLB: 'LB', CB: 'CB', DB: 'CB', S: 'S', FS: 'S', SS: 'S'};
const DPOS = {DE: 'Defensive end', DT: 'Defensive tackle', NT: 'Nose tackle', DL: 'Defensive lineman', LB: 'Linebacker', ILB: 'Inside linebacker', OLB: 'Outside linebacker', MLB: 'Middle linebacker', CB: 'Cornerback', DB: 'Defensive back', S: 'Safety', FS: 'Free safety', SS: 'Strong safety'};
const DSLOTS = {DL: ['DL1', 'DL2', 'DL3', 'DL4'], LB: ['LB1', 'LB2', 'LB3'], CB: ['CB1', 'CB2'], S: ['S1', 'S2']};
function lastN(n){ const w = String(n || '').trim().split(/\s+/).filter(x => !/^(jr\.?|sr\.?|ii|iii|iv|v)$/i.test(x)); return w.length ? w[w.length - 1] : String(n || ''); }
function creditNames(p){
  const k = p.dk; if (!k) return []; const out = []; const add = n => { if (n && out.indexOf(n) < 0) out.push(n); };
  (k.tk || []).forEach(x => add(x[0])); (k.sk || []).forEach(x => add(x[0])); (k.tfl || []).forEach(add); (k.qbh || []).forEach(add); (k.pd || []).forEach(add); add(k.int); (k.ff || []).forEach(add);
  return out;
}
function defNames(p){
  const base = Object.assign({}, (G.dcast || {})[p.opp] || {}), cn = creditNames(p), used = new Set(cn);
  cn.forEach(n => {
    if (Object.values(base).indexOf(n) >= 0) return;
    const g = DGRP[(G.dpos || {})[n]]; if (!g) return;
    const sl = DSLOTS[g].find(s => !used.has(base[s])); if (sl) base[sl] = n;
  });
  return base;
}
function defAgg(upto){
  const A = {};
  for (let i = 0; i <= upto && i < NP; i++){
    const p = P[i], k = p.dk; if (!k) continue;
    const o = A[p.opp] = A[p.opp] || {}, g = n => o[n] = o[n] || [0, 0, 0, 0, 0, 0, 0, 0];
    (k.tk || []).forEach(x => { const a = g(x[0]); a[0]++; if (x[1]) a[1]++; });
    (k.sk || []).forEach(x => { g(x[0])[2] += x[1]; });
    (k.tfl || []).forEach(n => g(n)[3]++); (k.qbh || []).forEach(n => g(n)[4]++); (k.pd || []).forEach(n => g(n)[5]++);
    if (k.int) g(k.int)[6]++; (k.ff || []).forEach(n => g(n)[7]++);
  }
  return A;
}
const dScore = a => a[0] + 2 * a[2] + 2 * a[3] + a[4] + 2 * a[5] + 3 * a[6] + 2 * a[7];
const num1 = x => String(Math.round(x * 10) / 10);
function defLines(name, team, upto){
  const a = (defAgg(upto)[team] || {})[name], out = [];
  if (G.real){
    if (!a) out.push('<span style="color:#8a93a3">No tackles or big plays yet this game</span>');
    else {
      const b = [];
      if (a[0]) b.push(a[0] + ' tackle' + (a[0] > 1 ? 's' : '') + ' (' + a[1] + ' solo)'); if (a[2]) b.push(num1(a[2]) + ' sack' + (a[2] !== 1 ? 's' : '')); if (a[3]) b.push(a[3] + ' TFL');
      if (a[4]) b.push(a[4] + ' QB hit' + (a[4] > 1 ? 's' : '')); if (a[5]) b.push(a[5] + ' PD'); if (a[6]) b.push(a[6] + ' INT'); if (a[7]) b.push(a[7] + ' forced fumble' + (a[7] > 1 ? 's' : ''));
      out.push('This game: ' + (b.length ? b.join(', ') : 'no stats yet'));
    }
  }
  const s = ((G.dstat || {})[team] || {})[name];
  if (s){
    const b = [(s[0] + s[1]) + ' tackles (' + s[0] + ' solo)'];
    if (s[2]) b.push(num1(s[2]) + ' sacks'); if (s[3]) b.push(s[3] + ' TFL'); if (s[4]) b.push(s[4] + ' QB hits'); if (s[6]) b.push(s[6] + ' PD'); if (s[5]) b.push(s[5] + ' INT'); if (s[7]) b.push(s[7] + ' FF');
    out.push((G.dlbl || 'Season') + ': ' + b.join(', '));
  } else if (!G.real) out.push('<span style="color:#8a93a3">No season stats found for him</span>');
  return out;
}
function defTable(upto){
  const A = defAgg(upto); let rows = '';
  [AWAY, HOME].forEach(tm => {
    const o = A[tm] || {};
    Object.keys(o).sort((x, y) => dScore(o[y]) - dScore(o[x])).slice(0, 3).forEach(n => { const a = o[n];
      rows += '<tr><td style="color:' + lite(colOf(tm), .35) + ';font-weight:700;text-align:left">' + lastN(n) + ' <span style="color:#8a93a3;font-weight:400">' + tm + '</span></td><td>' + a[0] + '</td><td>' + num1(a[2]) + '</td><td>' + a[3] + '</td><td>' + a[5] + '</td><td>' + a[6] + '</td></tr>'; });
  });
  return rows ? '<table style="margin-top:6px"><tr><th style="text-align:left">Defense so far</th><th>Tkl</th><th>Sack</th><th>TFL</th><th>PD</th><th>INT</th></tr>' + rows + '</table>' : '';
}

function nameSlots(p){
  const ro = G.rost[p.team] || {qb: 'QB', rb: [], wr: [], te: [], pos: {}};
  const isQ = n => !!n && (n === ro.qb || (ro.qbs || []).indexOf(n) >= 0);
  const nm = {QB: isQ(p.who) ? p.who : ro.qb, RB: ro.rb[0] || 'RB', WR1: ro.wr[0] || 'WR', WR2: ro.wr[1] || 'WR', WR3: ro.wr[2] || 'WR', TE: ro.te[0] || 'TE'};
  function place(n){
    if (!n || isQ(n)) return null;
    const pos = ro.pos[n];
    if (pos === 'RB' || pos === 'FB'){ nm.RB = n; return 'RB'; }
    if (pos === 'TE'){ nm.TE = n; return 'TE'; }
    for (const k of ['WR1', 'WR2', 'WR3']) if (nm[k] === n) return k;
    nm.WR3 = n; return 'WR3';
  }
  const sw = place(p.who), st = place(p.tgt);
  return {nm, slotWho: isQ(p.who) ? 'QB' : sw, slotTgt: st};
}

function formation(p, X0, d, kick){
  const sl = nameSlots(p), nm = sl.nm, c = CY;
  const o = {};
  const back = (k, y) => [X0 - d * k, y];
  const place = (role, name, pos) => { o[role] = Ent('o', role, name, pos[0], pos[1]); return o[role]; };
  [-4.2, -2.1, 0, 2.1, 4.2].forEach((dy, i) => place('OL' + (i + 1), 'Offensive line', back(0.9, c + dy)));
  place('TE', nm.TE, back(0.9, c + 7));
  place('WR1', nm.WR1, back(0.9, 5)); place('WR2', nm.WR2, back(0.9, FW - 5)); place('WR3', nm.WR3, back(1.9, c + 13));
  place('QB', nm.QB, back(4.6, c)); place('RB', nm.RB, back(5.6, c + 3.2));
  const def = {};
  const fwd = (k, y) => [X0 + d * k, y];
  const dn = defNames(p), dE = (k, role, generic, x, y) => { const e = Ent('d', role, dn[k] || generic, x, y); e.named = !!dn[k]; def[k] = e; return e; };
  [-4.8, -1.6, 1.6, 4.8].forEach((dy, i) => dE('DL' + (i + 1), 'DL', 'Defensive line', ...fwd(1.2, c + dy)));
  [-7.5, 0, 7.5].forEach((dy, i) => dE('LB' + (i + 1), 'LB', 'Linebacker', ...fwd(4.6, c + dy)));
  dE('CB1', 'CB', 'Cornerback', ...fwd(6.5, 5.5)); dE('CB2', 'CB', 'Cornerback', ...fwd(6.5, FW - 5.5));
  dE('S1', 'S', 'Safety', ...fwd(13, c - 9)); dE('S2', 'S', 'Safety', ...fwd(13, c + 9));
  return {o, d: def, sl};
}

// ---------- play choreography ----------
function buildPlay(p){
  const off = p.team, d = off === HOME ? 1 : -1, ab = v => off === HOME ? v : 100 - v, c = CY, r = rs(p.i + 3);
  const X0 = ab(clamp(p.los, 0, 100)), X1 = ab(clamp(p.to, 0, 100));
  const F = formation(p, X0, d), O = F.o, D = F.d, sl = F.sl;
  const DN = defNames(p), N2S = {}; Object.keys(DN).forEach(k => N2S[DN[k]] = k); const dEnt = n => (n && N2S[n]) ? D[N2S[n]] : null;
  const ball = Ball(X0, c); const ev = {}; let T = 2600, tackle = null, route = null, carrier = null, pdPt = null;
  const snap = 450;
  const endZ = off === HOME ? 100 : 0;
  function lineWork(tEnd, push){ ['OL1', 'OL2', 'OL3', 'OL4', 'OL5', 'TE'].forEach(k => { const e = O[k]; go(e, snap, snap + 500, e.x0 + d * push, e.y0 + (r() - .5)); }); ['DL1', 'DL2', 'DL3', 'DL4'].forEach(k => { const e = D[k]; go(e, snap, snap + 500, e.x0 - d * push * .5, e.y0 + (r() - .5) * 1.2); }); }
  const ty = p.type;
  if (ty === 'run' || ty === 'fum' || ty === 'twopt'){
    const qbCarry = p.who === G.rost[off].qb || (G.rost[off].qbs || []).indexOf(p.who) >= 0;
    const car = qbCarry ? O.QB : O.RB; carrier = car;
    const g = (ty === 'twopt') ? (p.good ? 2 : 0) : p.yds;
    let xe = (ty === 'fum') ? X0 + d * clamp(r() * 4, 0, 4) : X1; if (p.td) xe = endZ + d * 3.5;
    const run = clamp(550 + Math.abs(xe - X0) * 55, 650, 2000);
    const t0 = snap + 380, t1 = t0 + run;
    bgo(ball, snap, snap + 180, O.QB.x0, O.QB.y0, 0);
    if (!qbCarry){ go(O.QB, snap + 180, t0, X0 - d * 3.8, c - .4); go(car, snap, t0, X0 - d * 3.4, c + 1.3); battach(ball, snap + 180, t0, O.QB); bgo(ball, t0 - 200, t0, X0 - d * 3.4, c + 1.3, .6); battach(ball, t0, t1, car); }
    else { battach(ball, snap + 180, t1, car); }
    const ye = clamp(c + (r() - .5) * 16, 6, FW - 6), ym = clamp((car.y0 + ye) / 2 + (r() - .5) * 5, 4, FW - 4);
    go(car, t0, t0 + run * .45, X0 + (xe - X0) * .35, ym); go(car, t0 + run * .45, t1, xe, ye);
    lineWork(t1, 1.8);
    O.WR1.tr = []; go(O.WR1, snap, snap + 900, X0 + d * 5, O.WR1.y0 + 3); go(O.WR2, snap, snap + 900, X0 + d * 5, O.WR2.y0 - 3); go(O.WR3, snap, snap + 900, X0 + d * 4, O.WR3.y0 - 2);
    ['LB1', 'LB2', 'LB3'].forEach((k, i) => go(D[k], snap + 250, t1, xe + d * (.7 + i * .5), ye + (i - 1) * 1.6));
    ['S1', 'S2'].forEach((k, i) => go(D[k], snap + 450, t1 + 100, xe + d * (1.4 + i * .6), ye + (i ? 1.8 : -1.8)));
    ['DL1', 'DL2', 'DL3', 'DL4'].forEach((k, i) => go(D[k], snap + 500, t1, xe + d * (.2 + i * .2), ye + (i - 1.5) * 1.3));
    go(D.CB1, snap, snap + 900, X0 + d * 8, 7); go(D.CB2, snap, snap + 900, X0 + d * 8, FW - 7);
    T = t1 + 700; tackle = {t: t1, x: xe, y: ye};
    if (ty === 'fum'){
      const tf = t0 + run * .8; const pf = epos(car, tf);
      ball.att = []; bgo(ball, 0, 1, X0, c, 0); ball.tr = []; battach(ball, snap + 180, tf, car);
      const ex = pf[0] + d * 1.5, ey = pf[1] + 1.5; bgo(ball, tf, tf + 350, ex, ey, 1.2);
      go(D.LB2, tf, tf + 450, ex, ey); battach(ball, tf + 450, tf + 1400, D.LB2); go(D.LB2, tf + 450, tf + 1400, ex - d * (p.pick6 ? 40 : 3), ey);
      T = tf + 2000; tackle = null; ev.shake = tf;
    }
    ev.carrier = car; if (ty === 'twopt') T = Math.max(T, 2400);
  } else if (ty === 'pass' || ty === 'inc' || ty === 'int' || ty === 'sack'){
    const qb = O.QB; bgo(ball, snap, snap + 200, qb.x0, qb.y0, 0); battach(ball, snap + 200, snap + 1100, qb);
    const drop = (ty === 'sack') ? 5.6 : 5.0 + r() * 1.5;
    go(qb, snap + 150, snap + 800, X0 - d * drop, c);
    lineWork(0, .2);
    ['OL1', 'OL2', 'OL3', 'OL4', 'OL5'].forEach(k => { const e = O[k]; go(e, snap + 500, snap + 900, e.x0 - d * .9, e.y0); });
    if (ty === 'sack'){
      const xe = X1, ye = c + (r() - .5) * 3; const tEnd = snap + 1300;
      go(qb, snap + 800, tEnd, xe, ye); battach(ball, snap + 1100, tEnd, qb);
      const rusher = D.DL2; go(rusher, snap + 300, tEnd, xe + d * .9, ye + .6); go(D.DL3, snap + 300, tEnd, xe + d * 1.3, ye - .9);
      ['LB1', 'LB2', 'LB3'].forEach((k, i) => go(D[k], snap + 200, snap + 900, X0 + d * 3.2, D[k].y0 * .8 + c * .2));
      [['WR1', 11], ['WR2', 11], ['WR3', 9], ['TE', 7], ['RB', 6]].forEach(([k, dd], i) => go(O[k], snap + 100, snap + 1100, X0 + d * dd, O[k].y0 + (i % 2 ? 2 : -2)));
      T = tEnd + 800; tackle = {t: tEnd, x: xe, y: ye}; carrier = qb;
    } else {
      const slotT = sl.slotTgt || 'WR1', tg = O[slotT], tgName = p.tgt;
      const air = (ty === 'inc') ? p.air : p.air;
      const xc = ab(clamp(p.los + (ty === 'pass' ? p.air : p.air), 0, 100));
      const yc = clamp(tg.y0 + (r() - .5) * 10 + (tg.y0 < c ? 3 : -3), 5, FW - 5);
      const tCatch = 1250 + Math.abs(air) * 38, tRel = tCatch - (300 + Math.abs(air) * 30);
      route = [];
      go(tg, snap, snap + (tCatch - snap) * .55, X0 + d * Math.max(air * .85, 1.5), tg.y0 + (yc - tg.y0) * .2); go(tg, snap + (tCatch - snap) * .55, tCatch, xc, yc);
      route = {ent: tg, pts: [[tg.x0, tg.y0], [X0 + d * Math.max(air * .85, 1.5), tg.y0 + (yc - tg.y0) * .2], [xc, yc]]};
      const oth = ['WR1', 'WR2', 'WR3', 'TE', 'RB'].filter(k => k !== slotT);
      oth.forEach((k, i) => { const dd = k === 'RB' ? 4 : 9 + i * 2.5; go(O[k], snap, tCatch + 200, X0 + d * dd, O[k].y0 + (i % 2 ? 4 : -4)); });
      const cbNear = (tg.y0 < c) ? 'CB1' : 'CB2', cbFar = cbNear === 'CB1' ? 'CB2' : 'CB1';
      const covers = [cbNear, 'S1', 'LB2'];
      const dbs = {};
      if (slotT === 'TE' || slotT === 'RB') dbs.main = 'LB' + (slotT === 'TE' ? 3 : 2); else dbs.main = cbNear;
      go(D[dbs.main], snap, tCatch, xc + d * 1.4, yc + (tg.y0 < c ? -1.4 : 1.4));
      [cbFar, 'S2', 'S1'].forEach((k, i) => go(D[k], snap, tCatch, X0 + d * (8 + i * 3), D[k].y0 + (i ? (i === 1 ? -4 : 4) : 0)));
      ['LB1', 'LB2', 'LB3'].filter(k => k !== dbs.main).forEach((k, i) => go(D[k], snap, tCatch, X0 + d * (5 + i), D[k].y0 * .9 + c * .1));
      ['DL1', 'DL2', 'DL3', 'DL4'].forEach((k, i) => go(D[k], snap + 100, snap + 1000, X0 - d * 2.8, c + (i - 1.5) * 2.2));
      const qp = epos(qb, tRel);
      if (ty === 'pass'){
        bgo(ball, tRel, tCatch, xc, yc, 2 + Math.abs(air) * .1); battach(ball, tCatch, tCatch + 3000, tg); ball.att = ball.att.filter(a => a.e !== qb || a.t1 <= tRel); ball.att[0].t1 = tRel;
        const xe = p.td ? endZ + d * 3.2 : X1, ye = clamp(yc + (r() - .5) * 8, 5, FW - 5), run = clamp(250 + Math.abs(xe - xc) * 60, 250, 1700);
        go(tg, tCatch, tCatch + run, xe, ye);
        go(D[dbs.main], tCatch, tCatch + run, xe + d * .9, ye + .9); go(D.S1, tCatch, tCatch + run, xe + d * 2, ye - 2); go(D.S2, tCatch, tCatch + run, xe + d * 2.5, ye + 2.5);
        ['LB1', 'LB2', 'LB3'].forEach((k, i) => go(D[k], tCatch, tCatch + run + 200, xe + d * (2 + i), ye + (i - 1) * 2));
        T = tCatch + run + 800; tackle = {t: tCatch + run, x: xe, y: ye}; carrier = tg; ev.catchT = tCatch;
      } else if (ty === 'inc'){
        ball.att[0].t1 = tRel;
        const over = d * (1 + r() * 3);
        bgo(ball, tRel, tCatch, xc + (r() < .5 ? over : -over * .7), yc + (r() - .5) * 4, 2 + Math.abs(air) * .12);
        const bp = bpos(ball, tCatch); bgo(ball, tCatch, tCatch + 450, bp[0] + d * 2, bp[1] + (r() - .5) * 2, .8);
        T = tCatch + 1500; ev.dropT = tCatch; pdPt = {t: tCatch, x: xc, y: yc};
      } else {
        ball.att[0].t1 = tRel; const D1 = (p.dk && dEnt(p.dk.int)) || D[dbs.main];
        if (D1 !== D[dbs.main]){ D1.tr = []; go(D1, snap, tCatch, xc + d * .7, yc); }
        bgo(ball, tRel, tCatch, xc + d * .7, yc, 2 + Math.abs(air) * .1); battach(ball, tCatch, tCatch + 2500, D1);
        const xr = p.pick6 ? (off === HOME ? 0 : 100) - d * 3 : xc - d * (6 + r() * 8);
        go(D1, tCatch, tCatch + clamp(Math.abs(xr - xc) * 60, 500, 2300), xr, clamp(yc + (r() - .5) * 14, 5, FW - 5));
        go(tg, tCatch, tCatch + 900, xc - d * 6, yc + 2); go(qb, tCatch, tCatch + 1500, X0 - d * 3, c);
        T = tCatch + clamp(Math.abs(xr - xc) * 60, 500, 2300) + 800; ev.turnover = tCatch; carrier = D1;
      }
    }
  } else if (ty === 'punt'){
    const pnt = O.QB, hold = O.RB, land = ab(clamp(p.to, 0, 100));
    pnt.tag = 'P'; pnt.name = 'Punter';
    go(pnt, snap, snap + 400, X0 - d * 14.5, c); go(hold, snap, snap + 300, X0 - d * 2.5, c - 4);
    O.WR1.tr = []; go(O.WR1, snap, snap + 400, X0 - d * .9, 3); go(O.WR2, snap, snap + 400, X0 - d * .9, FW - 3);
    bgo(ball, snap, snap + 380, X0 - d * 14.5, c, 0.8);
    const kick = snap + 700, fl = 1500 + Math.abs(land - X0) * 14;
    battach(ball, snap + 380, kick, pnt); bgo(ball, kick, kick + fl, land, c + (r() - .5) * 8, 14 + Math.abs(land - X0) * .12);
    const ret = D.S1; go(ret, snap, kick + fl, land + d * .6, c + (r() - .5) * 6);
    ['OL1', 'OL2', 'OL3', 'OL4', 'OL5', 'TE'].forEach(k => go(O[k], kick, kick + fl, X0 + d * (Math.abs(land - X0) * .8), O[k].y0 + (r() - .5) * 8));
    go(O.RB, kick, kick + fl, X0 + d * (Math.abs(land - X0) * .8), c); go(O.WR3, kick, kick + fl, land - d * 2, c + 3);
    battach(ball, kick + fl, kick + fl + 1400, ret); T = kick + fl + 1400;
    ev.kickT = kick;
  } else if (ty === 'fg' || ty === 'xp'){
    const kicker = O.QB, holder = O.RB, post = off === HOME ? 110 : -10;
    kicker.tag = 'K'; kicker.name = 'Kicker'; holder.tag = 'H'; holder.name = 'Holder';
    go(kicker, snap, snap + 350, X0 - d * 9.6, c + 1.6); go(holder, snap, snap + 250, X0 - d * 6.8, c - .2);
    ['WR1', 'WR2'].forEach((k, i) => go(O[k], snap, snap + 300, X0 - d * .9, i ? c + 9 : c - 9)); go(O.WR3, snap, snap + 300, X0 - d * .9, c - 11);
    ['DL1', 'DL2', 'DL3', 'DL4'].forEach((k, i) => go(D[k], snap + 350, snap + 1100, X0 + d * .4, D[k].y0 * .9 + c * .1));
    D.S1.tr = []; D.S2.tr = []; go(D.S1, snap, snap + 400, post - d * 2, c - 3); go(D.S2, snap, snap + 400, post - d * 2, c + 3);
    bgo(ball, snap, snap + 280, X0 - d * 6.8, c - .2, .6); battach(ball, snap + 280, snap + 750, holder);
    const kick = snap + 800; go(kicker, kick - 150, kick + 150, X0 - d * 8.2, c + .4);
    const wide = p.good ? 0 : (r() < .5 ? 5 : -5) * (r() < .5 ? 1 : .7);
    const dist = Math.abs(post - X0), fl = 700 + dist * 15;
    bgo(ball, kick, kick + fl, post, c + (p.good ? (r() - .5) * 1.8 : wide + (wide > 0 ? 1 : -1)), 7 + dist * .08);
    T = kick + fl + 1100; ev.kickT = kick; ev.fg = true;
  } else {  // kneel
    const qb = O.QB; bgo(ball, snap, snap + 200, qb.x0, qb.y0, 0); battach(ball, snap + 200, snap + 1500, qb); go(qb, snap + 200, snap + 700, X0 - d * 4.2, c); ev.kneel = snap + 700; carrier = qb; T = 1900;
  }
  // the players the play-by-play credits: send them to the ball and tag them
  const dchips = [];
  if (p.dk){
    const pt = tackle;
    const hit = (ty === 'sack' ? (p.dk.sk || []) : (p.dk.tk || []));
    if (pt) hit.slice(0, 3).forEach((h, i) => {
      const e = dEnt(h[0]); if (!e) return;
      e.tr = []; go(e, snap + 250 + i * 40, pt.t, pt.x + d * (.6 + i * .5), pt.y + (i === 0 ? .3 : (i % 2 ? 1.4 : -1.4)));
      if (i < 2) dchips.push({e, t: pt.t, row: i, txt: ty === 'sack' ? (h[1] < 1 ? 'HALF SACK' : 'SACK') : (h[1] ? 'TKL' : 'AST')});
    });
    if (ty === 'inc' && pdPt) (p.dk.pd || []).slice(0, 1).forEach(n => { const e = dEnt(n); if (!e) return; e.tr = []; go(e, snap, pdPt.t, pdPt.x + d * 1.2, pdPt.y + 1.2); dchips.push({e, t: pdPt.t, txt: 'PD'}); });
    if (ty === 'int' && p.dk.int){ const e = dEnt(p.dk.int); if (e) dchips.push({e, t: ev.turnover || 1500, txt: 'INT'}); }
    (p.dk.ff || []).slice(0, 1).forEach(n => { const e = dEnt(n); if (e) dchips.push({e, t: pt ? pt.t : T * .4, txt: 'FF'}); });
  }
  return {p, d, X0, X1, O, D, ball, T, tackle, route, ev, carrier, endZ, dchips};
}
const allEnts = () => Object.values(cur.O).concat(Object.values(cur.D));

// ---------- stats so far ----------
const CUM = [];
(function(){
  const base = () => ({plays: 0, yds: 0, pass: 0, rush: 0, to: 0, first: 0});
  let s = {}; s[HOME] = base(); s[AWAY] = base(); CUM.push(JSON.parse(JSON.stringify(s)));
  P.forEach(p => {
    const o = s[p.team];
    if (['run', 'pass', 'inc', 'sack', 'int', 'fum'].includes(p.type)){ o.plays++; if (p.type !== 'inc' && p.type !== 'int') o.yds += p.yds; if (p.type === 'run') o.rush += p.yds; if (p.type === 'pass' || p.type === 'sack') o.pass += p.yds; if (p.first || p.td) o.first++; }
    if (p.type === 'int' || p.type === 'fum') o.to++;
    CUM.push(JSON.parse(JSON.stringify(s)));
  });
})();
function lineFor(name, team, upto){
  let pa = [0, 0, 0, 0, 0], ru = [0, 0, 0], rc = [0, 0, 0, 0];
  for (let i = 0; i <= upto && i < NP; i++){
    const p = P[i]; if (p.team !== team) continue;
    if (p.who === name){
      if (p.type === 'run' || p.type === 'fum' && p.who === name && false){ ru[0]++; ru[1] += p.yds; if (p.td) ru[2]++; }
      if (p.type === 'pass'){ pa[0]++; pa[1]++; pa[2] += p.yds; if (p.td) pa[3]++; }
      if (p.type === 'inc'){ pa[1]++; } if (p.type === 'int'){ pa[1]++; pa[4]++; } if (p.type === 'sack'){ pa[2] += p.yds; }
    }
    if (p.tgt === name){ if (p.type === 'pass'){ rc[0]++; rc[1]++; rc[2] += p.yds; if (p.td) rc[3]++; } else if (p.type === 'inc' || p.type === 'int'){ rc[0]++; } }
  }
  const out = [];
  if (pa[1]) out.push('Passing: ' + pa[0] + '/' + pa[1] + ', ' + pa[2] + ' yds' + (pa[3] ? ', ' + pa[3] + ' TD' : '') + (pa[4] ? ', ' + pa[4] + ' INT' : ''));
  if (ru[0]) out.push('Rushing: ' + ru[0] + ' car, ' + ru[1] + ' yds' + (ru[2] ? ', ' + ru[2] + ' TD' : ''));
  if (rc[0]) out.push('Receiving: ' + rc[1] + ' rec on ' + rc[0] + ' tgt, ' + rc[2] + ' yds' + (rc[3] ? ', ' + rc[3] + ' TD' : ''));
  return out;
}
function showCard(e){ poke();
  const el = $('card'); if (!e){ el.style.display = 'none'; selected = null; return; }
  selected = e;
  const team = e.side === 'o' ? cur.p.team : cur.p.opp, upto = (t >= cur.T * .85) ? pi : pi - 1;
  let h = '<b style="color:' + lite(colOf(team), .35) + '">' + e.name + '</b> &middot; ' + team + ' &middot; ' + (e.tag ? e.name : (e.named && DPOS[(G.dpos || {})[e.name]]) || {QB: 'Quarterback', RB: 'Running back', WR1: 'Wide receiver', WR2: 'Wide receiver', WR3: 'Wide receiver', TE: 'Tight end', DL: 'Defensive line', LB: 'Linebacker', CB: 'Cornerback', S: 'Safety'}[e.role] || (e.role.startsWith('OL') ? 'Offensive line' : e.role));
  if (e.side === 'o' && !e.role.startsWith('OL')){ const L = lineFor(e.name, team, upto); h += L.length ? '<br>' + L.join('<br>') : '<br><span style="color:#8a93a3">No stats yet this game</span>'; }
  if (e.side === 'd' && e.named){ const L = defLines(e.name, team, upto); if (L.length) h += '<br>' + L.join('<br>'); }
  el.innerHTML = h; el.style.display = 'block'; fit();
}

// ---------- drawing the action ----------
function drawAction(tm){
  const p = cur.p, d = cur.d;
  // line of scrimmage and first-down line
  cx.lineWidth = 3; cx.setLineDash([7, 5]); cx.strokeStyle = '#4da3ff'; cx.shadowColor = '#4da3ff'; cx.shadowBlur = batOn ? 0 : 10; line(cur.X0, 0, cur.X0, FW);
  if (p.togo > 0 && p.down > 0 && p.type !== 'kneel'){ const fx = clamp(cur.X0 + d * p.togo, -0.2, 100.2); cx.setLineDash([]); cx.strokeStyle = '#f5c518'; cx.lineWidth = 4; cx.shadowColor = '#f5c518'; line(fx, 0, fx, FW); }
  cx.setLineDash([]); cx.lineWidth = 1; cx.shadowBlur = 0;
  if (routesOn && cur.route && tm < cur.T * .8){ cx.strokeStyle = 'rgba(255,255,255,.55)'; cx.setLineDash([5, 5]); cx.lineWidth = 2; cx.beginPath(); cur.route.pts.forEach((q, k) => { const a = S(q[0], q[1]); k ? cx.lineTo(a[0], a[1]) : cx.moveTo(a[0], a[1]); }); cx.stroke(); cx.setLineDash([]); cx.lineWidth = 1; }
  const R = Math.max(6.5, ppy * 1.25), ents = allEnts();
  const bp = bpos(cur.ball, tm), holder = cur.ball.att.find(a => tm >= a.t0 && tm <= a.t1);
  // motion trail behind the ball carrier, and the dashed arc of a pass in the air
  if (tm !== lastTrailT){
    if (holder && holder.e.role !== 'QB'){ const q0 = epos(holder.e, tm); trail.push([q0[0], q0[1]]); if (trail.length > 28) trail.shift(); }
    if (bp[2] > 0.05){ arcTrail.push([bp[0], bp[1], bp[2]]); if (arcTrail.length > 60) arcTrail.shift(); }
    lastTrailT = tm;
  }
  if (trail.length > 2){
    cx.lineCap = 'round';
    for (let k = 1; k < trail.length; k++){ const al = k / trail.length, u0 = S(trail[k - 1][0], trail[k - 1][1]), u1 = S(trail[k][0], trail[k][1]); cx.strokeStyle = 'rgba(245,197,24,' + (al * .75) + ')'; cx.lineWidth = 1 + al * 5; cx.beginPath(); cx.moveTo(u0[0], u0[1]); cx.lineTo(u1[0], u1[1]); cx.stroke(); }
    cx.lineCap = 'butt';
  }
  if (arcTrail.length > 2){
    cx.save(); cx.setLineDash([3, 4]); cx.strokeStyle = 'rgba(255,255,255,.7)'; cx.lineWidth = 1.5; cx.beginPath();
    arcTrail.forEach((q, k) => { const u0 = S(q[0], q[1]); k ? cx.lineTo(u0[0], u0[1] - q[2] * ppy * .9) : cx.moveTo(u0[0], u0[1] - q[2] * ppy * .9); }); cx.stroke(); cx.restore();
  }
  // players: helmet-and-shoulder shapes that turn the way they run
  const fxOn = !batOn, nowMs = performance.now();
  const hx = S(1, 0)[0] - S(0, 0)[0], hy = S(1, 0)[1] - S(0, 0)[1], dirAng = Math.atan2(hy, hx), offAng = d > 0 ? dirAng : dirAng + Math.PI;
  ents.sort((a, b) => (a.side === 'd') - (b.side === 'd'));
  ents.forEach(e => {
    const q = epos(e, tm), a = S(q[0], q[1]);
    const isO = e.side === 'o', team = isO ? p.team : p.opp, col = colOf(team), isH = !!(holder && holder.e === e);
    let tgt = e._ang !== undefined ? e._ang : (isO ? offAng : offAng + Math.PI);
    if (e._px !== undefined && Math.hypot(a[0] - e._px, a[1] - e._py) > .6) tgt = Math.atan2(a[1] - e._py, a[0] - e._px);
    if (e._ang === undefined) e._ang = tgt;
    let dd = tgt - e._ang; while (dd > Math.PI) dd -= 2 * Math.PI; while (dd < -Math.PI) dd += 2 * Math.PI; e._ang += dd * .25;
    e._px = a[0]; e._py = a[1]; e._sx = a[0]; e._sy = a[1];
    const sw = R * 2.1, sd = sw * .62;
    if (fxOn){ cx.fillStyle = 'rgba(0,0,0,.3)'; cx.beginPath(); cx.ellipse(a[0] + sd * .4, a[1] + sd * .55, sd * .78, sw * .55, 0, 0, 7); cx.fill(); }
    if (isH){ const rr = R * (1.65 + .1 * Math.sin(nowMs / 160)); cx.strokeStyle = '#f5c518'; cx.lineWidth = 2.5; cx.shadowColor = '#f5c518'; cx.shadowBlur = fxOn ? 12 : 0; cx.beginPath(); cx.arc(a[0], a[1], rr, 0, 7); cx.stroke(); cx.shadowBlur = 0; }
    cx.save(); cx.translate(a[0], a[1]); cx.rotate(e._ang);
    cx.fillStyle = col; cx.strokeStyle = isO ? 'rgba(255,255,255,.88)' : 'rgba(0,0,0,.6)'; cx.lineWidth = 1.4;
    cx.beginPath(); cx.ellipse(0, 0, sd * .6, sw * .52, 0, 0, 7); cx.fill(); cx.stroke();
    cx.fillStyle = lite(col, .38); cx.strokeStyle = 'rgba(0,0,0,.55)'; cx.lineWidth = 1; cx.beginPath(); cx.arc(sd * .24, 0, sd * .42, 0, 7); cx.fill(); cx.stroke();
    cx.strokeStyle = 'rgba(255,255,255,.75)'; cx.lineWidth = Math.max(1, sw * .06); cx.beginPath(); cx.arc(sd * .24, 0, sd * .42, -.7, .7); cx.stroke();
    cx.restore();
    const jn = (G.nums && G.nums[e.name]) || (G.dnums && G.dnums[e.name]) || null;
    const lab = e.tag || (jn ? String(jn) : (isO ? (e.role.startsWith('OL') ? '' : e.role.replace(/[0-9]/g, '')) : e.role));
    if (lab){ cx.font = 'bold ' + Math.round(R * .8) + 'px system-ui'; cx.textAlign = 'center'; cx.textBaseline = 'middle'; cx.lineWidth = 3; cx.strokeStyle = 'rgba(0,0,0,.7)'; cx.strokeText(lab, a[0], a[1] + .5); cx.fillStyle = '#fff'; cx.fillText(lab, a[0], a[1] + .5); }
    if (selected === e){ cx.strokeStyle = '#4da3ff'; cx.lineWidth = 3; cx.beginPath(); cx.arc(a[0], a[1], R + 5, 0, 7); cx.stroke(); }
  });
  // name tags on the players involved
  const tag = (e) => { if (!e || !e.name || e.name.length < 4 || e.side !== 'o' && false) return; const last = e.name.split(' ').slice(-1)[0]; cx.font = 'bold ' + Math.round(Math.max(11, R * .95)) + 'px system-ui'; cx.textAlign = 'center'; cx.textBaseline = 'alphabetic'; const w = cx.measureText(last).width + 8; cx.fillStyle = 'rgba(10,12,16,.8)'; cx.fillRect(e._sx - w / 2, e._sy - R - 17, w, 15); cx.fillStyle = '#fff'; cx.fillText(last, e._sx, e._sy - R - 5); };
  [cur.O.QB, cur.carrier && cur.carrier.side === 'o' ? cur.carrier : null, cur.route ? cur.route.ent : null].forEach(tag);
  (cur.dchips || []).forEach(c => {
    if (tm < c.t - 150 || c.e._sx === undefined) return;
    const lab = c.txt + ' ' + lastN(c.e.name); cx.font = 'bold ' + Math.round(Math.max(11, R * .9)) + 'px system-ui'; cx.textAlign = 'center'; cx.textBaseline = 'alphabetic';
    const w = cx.measureText(lab).width + 10, yy = c.e._sy + R + 4 + (c.row || 0) * 17;
    cx.fillStyle = 'rgba(10,12,16,.88)'; cx.fillRect(c.e._sx - w / 2, yy, w, 16); cx.strokeStyle = colOf(cur.p.opp); cx.lineWidth = 1.5; cx.strokeRect(c.e._sx - w / 2, yy, w, 16);
    cx.fillStyle = '#fff'; cx.fillText(lab, c.e._sx, yy + 12);
  });
  // ball
  const b = S(bp[0], bp[1]), lift = bp[2] * ppy * .9;
  if (bp[2] > 0.05 || fxOn){ cx.fillStyle = 'rgba(0,0,0,.28)'; cx.beginPath(); cx.ellipse(b[0] + 2, b[1] + 2, R * .7, R * .38, 0, 0, 7); cx.fill(); }
  cx.save(); cx.translate(b[0], b[1] - lift); cx.rotate((vertical ? Math.PI / 2 : 0) + (bp[2] > 0.05 && !batOn ? nowMs / 90 : 0)); const bs = 1 + bp[2] * .035;
  cx.fillStyle = '#8b4513'; cx.strokeStyle = '#fff'; cx.lineWidth = 1.6; cx.beginPath(); cx.ellipse(0, 0, R * .78 * bs, R * .46 * bs, 0, 0, 7); cx.fill(); cx.stroke(); cx.beginPath(); cx.moveTo(-R * .3, 0); cx.lineTo(R * .3, 0); cx.stroke(); cx.restore();
  // tackle burst
  if (cur.tackle && tm >= cur.tackle.t && tm < cur.tackle.t + 500){ const a = S(cur.tackle.x, cur.tackle.y), u = (tm - cur.tackle.t) / 500; cx.strokeStyle = 'rgba(255,255,255,' + (1 - u) + ')'; cx.lineWidth = 3; cx.beginPath(); cx.arc(a[0], a[1], R * (1 + u * 2.2), 0, 7); cx.stroke(); }
}

// ---------- info, banner, lists ----------
const KIND = {td: 'TOUCHDOWN', fg: 'FIELD GOAL', int: 'INTERCEPTION', fum: 'FUMBLE', twopt: 'TWO-POINT TRY', sack: 'SACK', punt: 'PUNT', xp: 'EXTRA POINT'};
function bannerFor(p){
  if (p.pick6) return [p.type === 'int' ? 'PICK-SIX' : 'SCOOP AND SCORE', '#ef4444'];
  if (p.td) return ['TOUCHDOWN', '#f5c518'];
  if (p.type === 'fg') return [p.good ? 'FIELD GOAL IS GOOD' : 'FIELD GOAL NO GOOD', p.good ? '#7bd88f' : '#f59e0b'];
  if (p.type === 'int') return ['INTERCEPTED', '#ef4444'];
  if (p.type === 'fum') return ['FUMBLE - TURNOVER', '#ef4444'];
  if (p.type === 'xp') return [p.good ? 'EXTRA POINT GOOD' : 'EXTRA POINT MISSED', p.good ? '#7bd88f' : '#f59e0b'];
  if (p.type === 'twopt') return [p.good ? 'TWO-POINT GOOD' : 'TWO-POINT NO GOOD', p.good ? '#7bd88f' : '#f59e0b'];
  if (p.type === 'sack') return ['SACK', '#f59e0b'];
  if (p.first && p.yds >= 15) return ['BIG GAIN - FIRST DOWN', '#7bd88f'];
  return null;
}
function qtrLabel(p){ const m = Math.floor(p.clock / 60), s = p.clock % 60; return p.per + ' ' + m + ':' + String(s).padStart(2, '0'); }
function refresh(){
  const p = P[pi], done = (t >= cur.T * .85), tail = done ? p.text + (p.dt ? '<br><span style="color:#9fb4d8">' + p.dt + '.</span>' : '') : '...';
  $('scoreH').textContent = done ? p.hs : p.hs0; $('scoreA').textContent = done ? p.as : p.as0;
  $('mid').innerHTML = '<b>' + qtrLabel(p) + '</b><br>Play ' + (pi + 1) + ' of ' + NP;
  let sit = (p.at || '') + (p.type === 'kneel' ? ' - victory formation' : '');
  $('info').innerHTML = '<span class="at"><b style="color:' + lite(colOf(p.team), .35) + '">' + p.team + '</b> ball &middot; ' + sit + '</span><br>' + tail;
  const c = CUM[done ? pi + 1 : pi];
  let h = '<table><tr><th>Team stats so far</th><th>Plays</th><th>Yards</th><th>Pass</th><th>Rush</th><th>1st dn</th><th>TO</th></tr>';
  [AWAY, HOME].forEach(tm => { const x = c[tm]; h += '<tr><td style="color:' + lite(colOf(tm), .35) + ';font-weight:700">' + tm + '</td><td>' + x.plays + '</td><td>' + x.yds + '</td><td>' + x.pass + '</td><td>' + x.rush + '</td><td>' + x.first + '</td><td>' + x.to + '</td></tr>'; });
  $('stats').innerHTML = h + '</table>' + (G.real ? defTable(done ? pi : pi - 1) : '');
  $('slider').value = pi + 1;
  document.querySelectorAll('#list tr.row').forEach(r => { const i = +r.dataset.i; r.classList.toggle('cur', i === pi); r.classList.toggle('dim', i > pi); });
  const row = document.querySelector('#list tr.cur'); if (row){ const box = $('listbox'); const top = row.offsetTop, bot = top + row.offsetHeight; if (top < box.scrollTop + 30 || bot > box.scrollTop + box.clientHeight - 10) box.scrollTop = Math.max(0, top - 80); }
}
function buildList(){
  let h = '<tr><th>#</th><th>Clock</th><th>Team</th><th>Down</th><th style="text-align:left">Play</th><th>Score</th></tr>';
  P.forEach((p, i) => {
    const show = filt === 'all' || (filt === 'key' && p.key) || (filt === 'score' && (p.td || p.pick6 || (p.type === 'fg' && p.good) || (p.type === 'xp' && p.good) || (p.type === 'twopt' && p.good)));
    if (!show) return;
    h += '<tr class="row' + (p.key ? ' key' : '') + '" data-i="' + i + '"><td>' + (i + 1) + '</td><td>' + qtrLabel(p) + '</td><td style="color:' + lite(colOf(p.team), .35) + ';font-weight:700">' + p.team + '</td><td>' + (p.down ? p.down + '&amp;' + (p.togo || 'G') : '-') + '</td><td class="tx">' + p.text + '</td><td>' + p.as + '-' + p.hs + '</td></tr>';
  });
  $('list').innerHTML = h;
  $('list').querySelectorAll('tr.row').forEach(r => r.addEventListener('click', () => jumpTo(+r.dataset.i)));
  const f = $('flt'); f.innerHTML = '';
  [['all', 'All plays'], ['key', 'Key plays'], ['score', 'Scoring']].forEach(([k, lab]) => { const b = document.createElement('button'); b.textContent = lab; b.className = filt === k ? 'on' : ''; b.onclick = () => { filt = k; buildList(); refresh(); }; f.appendChild(b); });
}

// ---------- win chance and drive strip ----------
const WPL = 40, WPR = 10, WPT = 14, WPB = 18;
function wpX(i){ return WPL + (wc.clientWidth - WPL - WPR) * i / NP; }
function wpY(p){ return WPT + (wc.clientHeight - WPT - WPB) * (1 - p); }
function drawWP(){
  wx.setTransform(dpr, 0, 0, dpr, 0, 0); const w = wc.clientWidth, h = wc.clientHeight, wp = G.wp;
  wx.fillStyle = '#1b212c'; wx.fillRect(0, 0, w, h); wx.font = '11px system-ui'; wx.lineWidth = 1;
  [0, .25, .5, .75, 1].forEach(q => { wx.strokeStyle = (q === .5) ? '#56627a' : '#2c3442'; wx.setLineDash(q === .5 ? [5, 4] : []); wx.beginPath(); wx.moveTo(WPL, wpY(q)); wx.lineTo(w - WPR, wpY(q)); wx.stroke(); wx.fillStyle = '#8a93a3'; wx.textAlign = 'right'; wx.fillText(Math.round(q * 100) + '%', WPL - 5, wpY(q) + 4); });
  wx.setLineDash([]); wx.textAlign = 'left'; wx.font = 'bold 11px system-ui';
  wx.fillStyle = lite(G.hc, .35); wx.fillText(HOME + ' win chance', WPL + 6, WPT + 11); wx.fillStyle = lite(G.ac, .35); wx.fillText(AWAY + ' win chance', WPL + 6, h - WPB - 5);
  const upto = Math.max((t >= cur.T * .85 ? pi + 1 : pi), 0);
  wx.strokeStyle = 'rgba(255,255,255,.16)'; wx.lineWidth = 2; wx.beginPath(); wp.forEach((q, i) => i ? wx.lineTo(wpX(i), wpY(q)) : wx.moveTo(wpX(i), wpY(q))); wx.stroke();
  for (let i = 1; i <= upto && i < wp.length; i++){ const mid = (wp[i] + wp[i - 1]) / 2; wx.fillStyle = mid >= .5 ? G.hc : G.ac; wx.globalAlpha = .45; wx.beginPath(); wx.moveTo(wpX(i - 1), wpY(.5)); wx.lineTo(wpX(i - 1), wpY(wp[i - 1])); wx.lineTo(wpX(i), wpY(wp[i])); wx.lineTo(wpX(i), wpY(.5)); wx.closePath(); wx.fill(); wx.globalAlpha = 1; }
  wx.strokeStyle = '#fff'; wx.lineWidth = 2.5; wx.beginPath(); for (let i = 0; i <= upto && i < wp.length; i++) i ? wx.lineTo(wpX(i), wpY(wp[i])) : wx.moveTo(wpX(i), wpY(wp[i])); wx.stroke();
  const k = Math.min(upto, wp.length - 1), pv = wp[k]; wx.fillStyle = '#fff'; wx.beginPath(); wx.arc(wpX(k), wpY(pv), 4.5, 0, 7); wx.fill();
  const lead = pv >= .5 ? HOME : AWAY, shownP = Math.round(Math.max(pv, 1 - pv) * 100);
  wx.fillStyle = '#e8eaed'; wx.font = 'bold 12px system-ui'; const rightSide = k > NP * .75; wx.textAlign = rightSide ? 'right' : 'left'; wx.fillText(lead + ' ' + shownP + '%', wpX(k) + (rightSide ? -9 : 9), wpY(pv) + (pv >= .5 ? 15 : -7));
  P.forEach((p, i) => { if (p.td || p.pick6){ wx.fillStyle = '#f5c518'; wx.beginPath(); wx.arc(wpX(i + 1), h - WPB + 6, 2.6, 0, 7); wx.fill(); } });
  wx.fillStyle = '#8a93a3'; wx.font = '10px system-ui'; wx.textAlign = 'center'; wx.fillText('Kickoff', wpX(0) + 14, h - 3); wx.fillText('Final', wpX(NP) - 8, h - 3);
}
wc.addEventListener('click', e => { const r = wc.getBoundingClientRect(), x = e.clientX - r.left; jumpTo(clamp(Math.round((x - WPL) / (r.width - WPL - WPR) * NP) - 1, 0, NP - 1)); });
function drawStrip(tm){
  sx.setTransform(dpr, 0, 0, dpr, 0, 0); const w = sc.clientWidth, h = 46, L = 28, Wd = w - 56;
  sx.fillStyle = '#1b212c'; sx.fillRect(0, 0, w, h);
  sx.fillStyle = G.hc; sx.fillRect(4, 8, 22, 26); sx.fillStyle = G.ac; sx.fillRect(w - 26, 8, 22, 26);
  sx.fillStyle = '#2a6833'; sx.fillRect(L, 8, Wd, 26); sx.strokeStyle = 'rgba(255,255,255,.35)'; sx.lineWidth = 1;
  for (let i = 1; i < 10; i++){ sx.beginPath(); sx.moveTo(L + Wd * i / 10, 8); sx.lineTo(L + Wd * i / 10, 34); sx.stroke(); }
  const X = v => L + Wd * v / 100, p = cur.p, d = cur.d;
  // drive so far
  let first = pi; while (first > 0 && P[first - 1].d === p.d) first--;
  const sxs = (P[first].team === HOME ? P[first].los : 100 - P[first].los), bp = bpos(cur.ball, tm);
  sx.fillStyle = colOf(p.team); sx.globalAlpha = .55; sx.fillRect(Math.min(X(sxs), X(clamp(bp[0], 0, 100))), 17, Math.abs(X(clamp(bp[0], 0, 100)) - X(sxs)), 8); sx.globalAlpha = 1;
  sx.strokeStyle = '#4da3ff'; sx.lineWidth = 2; sx.beginPath(); sx.moveTo(X(cur.X0), 6); sx.lineTo(X(cur.X0), 36); sx.stroke();
  if (p.togo > 0 && p.down > 0){ sx.strokeStyle = '#f5c518'; sx.beginPath(); sx.moveTo(X(clamp(cur.X0 + d * p.togo, 0, 100)), 6); sx.lineTo(X(clamp(cur.X0 + d * p.togo, 0, 100)), 36); sx.stroke(); }
  sx.fillStyle = '#8b4513'; sx.strokeStyle = '#fff'; sx.lineWidth = 1.5; sx.beginPath(); sx.ellipse(X(clamp(bp[0], 0, 100)), 21, 6, 3.6, 0, 0, 7); sx.fill(); sx.stroke();
  sx.fillStyle = '#9aa4b5'; sx.font = '10px system-ui'; sx.textAlign = 'center'; sx.fillText(HOME + ' end zone', 15, 44); sx.fillText(AWAY + ' end zone', w - 15, 44); sx.fillText('Drive ' + (p.d + 1) + (d > 0 ? '  ▶' : '  ◀'), w / 2, 44);
}

// ---------- celebration ----------
function celebrate(p){
  if (!celebOn) return;
  const scorer = p.pick6 ? p.opp : p.team, big = p.td || p.pick6, n = big ? 130 : 40, base = colOf(scorer), pal = [lite(base, .2), '#ffffff', '#f5c518', base];
  const a = S(cur.endZ + (cur.d > 0 ? 3 : -3) * (p.pick6 ? -1 : 1), CY);
  for (let i = 0; i < n; i++){ const an = Math.random() * 6.28, v = 2 + Math.random() * (big ? 9 : 5); parts.push({x: a[0], y: a[1], vx: Math.cos(an) * v, vy: Math.sin(an) * v - 3, life: 1, col: pal[i % 4], s: 3 + Math.random() * 4, r: Math.random() * 6}); }
  if (big && !batOn) for (let i = 0; i < 90; i++) parts.push({x: Math.random() * cssW, y: -10 - Math.random() * cssH * .5, vx: (Math.random() - .5) * 2.2, vy: .6 + Math.random() * 2, life: 1.5, col: pal[i % 4], s: 4 + Math.random() * 4, r: Math.random() * 6});
  const el = $(scorer === HOME ? 'scoreH' : 'scoreA'); el.classList.remove('pop'); void el.offsetWidth; el.classList.add('pop');
}
function drawParts(){
  if (!parts.length) return; const k = pdt / 16; parts = parts.filter(q => q.life > 0);
  parts.forEach(q => { q.vy += .22 * k; q.x += q.vx * k; q.y += q.vy * k; q.vx *= .995; q.life -= pdt / 1700; q.r += .2 * k; cx.globalAlpha = Math.max(q.life, 0); cx.fillStyle = q.col; cx.save(); cx.translate(q.x, q.y); cx.rotate(q.r); cx.fillRect(-q.s / 2, -q.s / 4, q.s, q.s / 2); cx.restore(); });
  cx.globalAlpha = 1;
}

// ---------- control ----------
function load(i){ poke(); trail = []; arcTrail = []; lastTrailT = -1; pi = clamp(i, 0, NP - 1); cur = buildPlay(P[pi]); t = 0; phase = 'play'; holdT = 0; celebrated = -1; showCard(null); const b = $('banner'); b.style.opacity = 0; camTarget = clamp(cur.X0 + cur.d * 8, 22, 78); if (!vertical) camTarget = 50; refresh(); }
function jumpTo(i){ load(i); camX = camTarget; }
function setLabel(){ poke(); $('bPlay').innerHTML = playing ? '&#10074;&#10074;' : '&#9654;'; }
function holdFor(p){ return (p.td || p.pick6 || p.type === 'fg' && p.good) ? 2100 : (p.key ? 1300 : 450); }
function tick(dt){
  if (phase === 'play'){
    t += dt;
    if (t >= cur.T){ t = cur.T; phase = 'hold'; holdT = 0; refresh(); const bn = bannerFor(cur.p); if (bn){ const b = $('banner'); b.innerHTML = '<b style="color:' + bn[1] + '">' + bn[0] + '</b><span>' + cur.p.text + '</span>'; b.style.background = 'linear-gradient(90deg,' + hexA(colOf(cur.p.pick6 ? cur.p.opp : cur.p.team), .9) + ',rgba(10,12,16,.92) 78%)'; b.className = ''; void b.offsetWidth; b.className = 'show'; b.style.opacity = 1; } if ((cur.p.td || cur.p.pick6) || (cur.p.type === 'fg' && cur.p.good) || (cur.p.type === 'twopt' && cur.p.good)){ if (celebrated !== pi){ celebrated = pi; celebrate(cur.p); } } }
    else if (t >= cur.T * .85 && celebrated === -1) refresh();
  } else {
    holdT += dt;
    if (holdT >= holdFor(cur.p)){ if (pi < NP - 1){ load(pi + 1); } else { playing = false; setLabel(); } }
  }
}
// ---------- weather (looks only) ----------
const WX0 = G.wx || null;
function wxCondNow(){ return wxMode === 'auto' ? (WX0 ? WX0.cond : 'clear') : (wxMode === 'windy' ? 'clear' : wxMode); }
function wxWind(){ if (wxMode === 'windy') return 24; if (wxMode === 'auto') return (WX0 && WX0.wind) || 0; return wxCondNow() === 'rain' ? 12 : 6; }
function wxOn(){ const c = wxCondNow(); return c === 'rain' || c === 'snow' || (c !== 'dome' && wxWind() >= 14); }
function wxInit(){
  wxP = []; wxS = []; const c = wxCondNow(); if (c === 'dome') return;
  const dens = Math.min(1, (cssW * cssH) / 450000) * (batOn ? 0.55 : 1);
  const n = c === 'rain' ? Math.round(170 * dens + 30) : c === 'snow' ? Math.round(130 * dens + 25) : 0;
  for (let i = 0; i < n; i++) wxP.push({x: Math.random() * cssW, y: Math.random() * cssH, v: c === 'rain' ? 9 + Math.random() * 5 : .6 + Math.random() * 1.1, s: c === 'snow' ? 1 + Math.random() * 2.2 : 0, ph: Math.random() * 6.28});
  const m = wxWind(); const ns = m >= 14 ? Math.round(m / 2.5) : 0;
  for (let i = 0; i < ns; i++) wxS.push({x: Math.random() * cssW, y: Math.random() * cssH, l: 18 + Math.random() * 40, v: 3 + m / 5 + Math.random() * 2});
}
function drawWeather(dt){
  const c = wxCondNow(); if (c === 'dome' || !wxOn()) return;
  const k = dt / 16, lean = Math.min(wxWind(), 30) / 30 * 5;
  cx.save();
  if (c === 'rain'){
    cx.fillStyle = 'rgba(12,22,40,.17)'; cx.fillRect(0, 0, cssW, cssH);
    cx.strokeStyle = 'rgba(200,218,255,.55)'; cx.lineWidth = 1; cx.beginPath();
    for (const d of wxP){ d.y += d.v * k; d.x += lean * k * .5; if (d.y > cssH){ d.y = -12; d.x = Math.random() * cssW; } if (d.x > cssW) d.x = 0; cx.moveTo(d.x, d.y); cx.lineTo(d.x - lean * .9, d.y - d.v * 1.5); }
    cx.stroke();
  } else if (c === 'snow'){
    cx.fillStyle = 'rgba(235,242,255,.07)'; cx.fillRect(0, 0, cssW, cssH); cx.fillStyle = 'rgba(255,255,255,.9)';
    for (const d of wxP){ d.y += d.v * k; d.ph += .03 * k; d.x += (Math.sin(d.ph) * .5 + lean * .25) * k; if (d.y > cssH){ d.y = -4; d.x = Math.random() * cssW; } if (d.x > cssW) d.x = 0; if (d.x < 0) d.x = cssW; cx.beginPath(); cx.arc(d.x, d.y, d.s, 0, 6.28); cx.fill(); }
  }
  if (wxS.length){
    cx.strokeStyle = 'rgba(255,255,255,.16)'; cx.lineWidth = 1; cx.beginPath();
    for (const s of wxS){ s.x += s.v * k; if (s.x - s.l > cssW){ s.x = -4; s.y = Math.random() * cssH; } cx.moveTo(s.x - s.l, s.y); cx.lineTo(s.x, s.y); }
    cx.stroke();
  }
  cx.restore();
}
function wxBadge(){
  const el = $('wxline'), bits = [];
  if (G.real) bits.push('<b style="color:#f5c518">REAL GAME</b> ' + G.real.date);
  if (wxMode === 'auto'){
    if (WX0 && WX0.known){
      const ic = {rain: '&#127783;', snow: '&#10052;&#65039;', dome: '&#127967;', clear: '&#9728;&#65039;'}[WX0.cond] || '';
      if (WX0.cond === 'dome') bits.push(ic + ' Indoors');
      else {
        let s = ic + ' ' + (WX0.sky ? WX0.sky.replace(/[<>&]/g, '') : (WX0.cond === 'clear' ? 'Outdoors' : WX0.cond));
        if (WX0.temp !== null && WX0.temp !== undefined) s += ' &middot; ' + WX0.temp + '&deg;F';
        if (WX0.wind) s += ' &middot; wind ' + (WX0.dir || '') + ' ' + WX0.wind + ' mph' + (WX0.bearing !== null && WX0.bearing !== undefined ? ' <span id="wxarrow" style="transform:rotate(' + (WX0.bearing - 90) + 'deg)" title="blowing toward this direction (north is up)">&#10148;</span>' : '');
        bits.push(s);
      }
    }
  } else bits.push('Weather: ' + wxMode + ' (just for looks, it does not change the game)');
  el.innerHTML = bits.join(' &middot; '); el.style.display = bits.length ? 'flex' : 'none';
}
$('wxsel').onchange = e => { wxMode = e.target.value; wxInit(); wxBadge(); poke(); };
if (WX0 && WX0.known) wxBadge(); else if (G.real) wxBadge();

// ---------- battery saver, off-screen pause ----------
try { batOn = window.matchMedia('(pointer:coarse)').matches; } catch (e) {}
$('bat').checked = batOn;
$('bat').onchange = e => { batOn = e.target.checked; resize(); camX = camTarget; poke(); };
try { new IntersectionObserver(es => { visible = es[0].isIntersecting; if (visible){ last = null; poke(); } }, {threshold: 0.02}).observe($('fieldbox')); } catch (e) {}

// ---------- phone controls: swipe and expand ----------
let tx0 = 0, ty0 = 0, tt0 = 0;
cv.addEventListener('touchstart', e => { const q = e.changedTouches[0]; tx0 = q.clientX; ty0 = q.clientY; tt0 = performance.now(); }, {passive: true});
cv.addEventListener('touchend', e => { const q = e.changedTouches[0], dx = q.clientX - tx0, dy = q.clientY - ty0; if (Math.abs(dx) > 45 && Math.abs(dx) > 1.6 * Math.abs(dy) && performance.now() - tt0 < 700){ swiped = performance.now(); jumpTo(dx < 0 ? pi + 1 : pi - 1); } }, {passive: true});
let fsSaved = '';
function setExpand(on){
  let fe = null; try { fe = window.frameElement; } catch (e) {}
  if (!fe) return;
  if (on){ fsSaved = fe.getAttribute('style') || ''; fe.style.cssText = fsSaved + ';position:fixed;top:0;left:0;width:100vw;height:100vh;height:100dvh;z-index:999999;background:#0b1220;border:0;overflow:auto'; fsOn = true; $('wrap').classList.add('fs'); document.documentElement.classList.add('fsmode'); $('bFs').innerHTML = '&#10006; Close'; }
  else { fsOn = false; fe.style.cssText = fsSaved; $('wrap').classList.remove('fs'); document.documentElement.classList.remove('fsmode'); $('bFs').innerHTML = '&#9974; Expand'; lastH = 0; }
  setTimeout(() => { resize(); camX = camTarget; poke(); if (!fsOn) fit(); }, 150);
}
{ let ok = false; try { ok = !!window.frameElement; } catch (e) {} if (!ok) $('bFs').style.display = 'none'; }
$('bFs').onclick = () => setExpand(!fsOn);
document.addEventListener('keydown', e => { if (e.code === 'Escape' && fsOn) setExpand(false); });

function loop(now){
  if (!visible || document.hidden){ last = null; setTimeout(() => requestAnimationFrame(loop), 300); return; }     // off-screen or hidden tab: sleep
  if (batOn && lastDraw && now - lastDraw < 30){ requestAnimationFrame(loop); return; }                              // battery saver: about 30 frames a second
  if (last === null) last = now; const raw = Math.min(now - last, 100); pdt = raw; last = now; lastDraw = now;
  if (playing) tick(raw * speed);
  const camBefore = camX;
  if (vertical){ const bp = bpos(cur.ball, t); const target = clamp(Math.abs(bp[0] - cur.X0) > 0 ? (cur.X0 + bp[0]) / 2 : cur.X0, 0, 100); camX += (clamp(target + cur.d * 6, VIEW / 2 - 15, 110 - VIEW / 2 + 15) - camX) * Math.min(1, raw / 220); }
  const busy = playing || dirty > 0 || parts.length > 0 || wxOn() || Math.abs(camX - camBefore) > 0.002;
  if (!busy){ last = null; lastDraw = 0; setTimeout(() => requestAnimationFrame(loop), 120); return; }               // nothing is moving: stop redrawing
  if (dirty > 0) dirty--;
  drawField(); drawAction(t); drawParts(); drawWeather(raw); drawStrip(t); drawWP();
  requestAnimationFrame(loop);
}
cv.addEventListener('click', e => {
  if (performance.now() - swiped < 400) return;
  const r = cv.getBoundingClientRect(), mx = (e.clientX - r.left) * cssW / r.width, my = (e.clientY - r.top) * cssH / r.height; let best = null, bd = 1e9;
  allEnts().forEach(en => { const dd = Math.hypot(en._sx - mx, en._sy - my); if (dd < bd){ bd = dd; best = en; } });
  if (best && bd < Math.max(18, ppy * 2.4)) showCard(best === selected ? null : best); else { showCard(null); playing = !playing; setLabel(); }
});
$('bPlay').onclick = () => { if (!playing && pi === NP - 1 && phase === 'hold') jumpTo(0); playing = !playing; setLabel(); };
$('bPrev').onclick = () => jumpTo(pi - 1); $('bNext').onclick = () => jumpTo(pi + 1);
$('bDPrev').onclick = () => { let i = pi; const dd = P[pi].d; while (i > 0 && P[i - 1].d === dd) i--; if (i === pi && i > 0){ i = pi - 1; while (i > 0 && P[i - 1].d === P[pi - 1].d) i--; } jumpTo(i); };
$('bDNext').onclick = () => { let i = pi; const dd = P[pi].d; while (i < NP - 1 && P[i].d === dd) i++; jumpTo(i); };
$('bKey').onclick = () => { let i = pi + 1; while (i < NP && !P[i].key) i++; jumpTo(i >= NP ? 0 : i); };
$('bRep').onclick = () => { const q = playing; jumpTo(pi); playing = true; setLabel(); };
$('spd').onchange = e => { speed = parseFloat(e.target.value); };
$('cel').onchange = e => { celebOn = e.target.checked; poke(); }; $('rts').onchange = e => { routesOn = e.target.checked; poke(); };
$('slider').oninput = () => jumpTo(parseInt($('slider').value) - 1);
document.addEventListener('keydown', e => { if (e.code === 'Space'){ e.preventDefault(); playing = !playing; setLabel(); } else if (e.code === 'ArrowRight') jumpTo(pi + 1); else if (e.code === 'ArrowLeft') jumpTo(pi - 1); });
$('bMore').onclick = () => { $('more').classList.toggle('open'); fit(); };
$('lk').onchange = e => { lookNight = e.target.value === 'night'; poke(); };
let rzT = null; window.addEventListener('resize', () => { clearTimeout(rzT); rzT = setTimeout(() => { if (Math.abs(Math.floor($('fieldbox').clientWidth || 600) - lastW) < 2) return; resize(); camX = camTarget; }, 120); });   // only a real width change redraws the field
resize(); load(Math.min(Math.max(G.start || 0, 0), NP - 1)); camX = camTarget; buildList(); refresh(); setLabel(); fit(); requestAnimationFrame(loop);
if (G.start){ playing = true; setLabel(); setTimeout(() => { try { window.frameElement.scrollIntoView({behavior: 'smooth', block: 'start'}); } catch (e) {} }, 450); }
setTimeout(fit, 400);
</script>
"""


def field_payload(g, plays, prep, pre=0.0):
    h, a = g["home"], g["away"]
    hc, ac = COLORS.get(h, "#555555"), COLORS.get(a, "#888888")

    def rgb(x):
        n = int(x[1:], 16)
        return (n >> 16, (n >> 8) & 255, n & 255)
    if sum(abs(p - q) for p, q in zip(rgb(hc), rgb(ac))) < 140:
        ac = "#d9dde3" if sum(rgb(hc)) < 600 else "#26303f"
    wp = [round(_wp_home(0.0, pre, 60.0), 4)]
    for p in plays:
        try:
            per = p["per"]
            rem = 0.0 if per == "OT" else (4 - int(per[1])) * 15 + p["clock"] / 60.0
        except Exception:
            rem = 0.0
        wp.append(round(_wp_home(float(p["hs"] - p["as"]), pre, max(rem - 0.2, 0.0)), 4))
    rost = {}
    for t in (h, a):
        c = prep["cast"][t]
        posmap = {n: p for n, p, w in c["targets"]}
        posmap.update({n: p for n, p, w in c["runners"]})
        rost[t] = {"qb": c["qb"], "rb": c["order"].get("RB", []), "wr": c["order"].get("WR", []), "te": c["order"].get("TE", []), "pos": posmap}
    keep = ("i", "d", "n", "team", "opp", "type", "down", "togo", "los", "to", "yds", "who", "tgt", "air", "first", "td", "key", "pick6", "per", "clock", "hs", "as", "hs0", "as0", "text", "at", "good", "dist", "dk", "dt")
    out = []
    for p in plays:
        q = {k: p.get(k) for k in keep}
        for k in ("first", "td", "key", "pick6", "good"):
            q[k] = bool(q.get(k))
        for k in ("who", "tgt", "air", "dist", "at", "down", "togo"):
            if q.get(k) is None:
                q[k] = "" if k in ("at",) else 0 if k in ("air", "dist", "down", "togo") else None
        q["los"], q["to"] = round(float(q["los"]), 2), round(float(q["to"]), 2)
        out.append(q)
    return {"home": h, "away": a, "hc": hc, "ac": ac, "plays": out, "wp": wp, "rost": rost}


def build_field_html(g, prep, pre=0.0, plays=None, nums=None, season=None):
    plays = plays if plays is not None else expand_game(g, prep)
    _pl = field_payload(g, plays, prep, pre)
    _pl["nums"] = dict(nums or {})
    try:
        if season:
            _dp = def_pack(g["home"], g["away"], int(season), 0, None, _nfin_for(season))
            if _dp:
                for _k, _v in _dp.items():
                    _pl[_k] = _v
                for _n, _v in _dp.get("dnums", {}).items():
                    _pl["nums"].setdefault(_n, _v)
    except Exception:
        pass
    data = json.dumps(_pl).replace("</", "<\\/")
    return FIELD_HTML.replace("__DATA__", data)


# =====================================================================
# TEAM STYLE TABLE
# =====================================================================
def style_table(S, home, away):
    L = S["league"]
    def pct(x):
        return f"{x * 100:.1f}%"
    cols = {"League avg": None}
    rows = [("Touchdown %", "TD"), ("Field goal attempt %", "FG"), ("Punt %", "PUNT"), ("Turnover %", "TO"), ("Turnover on downs %", "DOWNS")]
    out = []
    for lab, key in rows:
        row = {"Per drive": lab, "League": pct(L["rates"][key])}
        for t in (home, away):
            T = S["teams"].get(t)
            row[f"{t} offense"] = pct(T["off"]["rates"][key]) if T else "-"
            row[f"{t} defense (allowed)"] = pct(T["def"]["rates"][key]) if T else "-"
        out.append(row)
    for lab, fn in [("Plays per drive", lambda x: f"{x['plays_pd']:.1f}"), ("Yards per play", lambda x: f"{x['ypp']:.2f}"), ("Minutes per drive", lambda x: f"{x['tpd']:.2f}"), ("Share of TDs by pass", lambda x: pct(x["pass_td_share"]))]:
        row = {"Per drive": lab, "League": fn(L)}
        for t in (home, away):
            T = S["teams"].get(t)
            row[f"{t} offense"] = fn(T["off"]) if T else "-"
            row[f"{t} defense (allowed)"] = fn(T["def"]) if (T and lab in ("Yards per play", "Plays per drive", "Minutes per drive")) else "-"
        out.append(row)
    return pd.DataFrame(out)


# =====================================================================
# BETTING LINES, WEEK SLATE, BACKTEST
# =====================================================================
def _num(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(v) else v


def ml_implied(ml):
    ml = _num(ml)
    if ml is None or ml == 0:
        return None
    return -ml / (-ml + 100.0) if ml < 0 else 100.0 / (ml + 100.0)


def devig(ml_home, ml_away):
    a, b = ml_implied(ml_home), ml_implied(ml_away)
    if a is None or b is None:
        return None
    return a / (a + b)


def market_from_row(r):
    """Betting line for a scheduled game. spread = points the HOME team is favored by (negative = away favored)."""
    if r is None:
        return None
    sp, tot = _num(r["spread_line"]), _num(r["total_line"])
    mlh, mla = _num(r.get("home_moneyline")), _num(r.get("away_moneyline"))
    if sp is None and tot is None and mlh is None:
        return None
    return {"spread": sp, "total": tot, "p_home": devig(mlh, mla), "ml_home": mlh, "ml_away": mla, "week": int(r["week"]), "date": str(r.get("gameday", ""))}


def find_game(sched, season, home, away):
    x = sched[(sched["season"] == season) & sched["home_score"].isna() & (sched["home_team"] == home) & (sched["away_team"] == away)].sort_values("week")
    return x.iloc[0] if len(x) else None


def spread_label(home, away, s):
    if s is None:
        return "-"
    if abs(s) < 0.25:
        return "Pick'em"
    return f"{home} -{abs(s):g}" if s > 0 else f"{away} -{abs(s):g}"


def line_probs(hs, as_, spread, total):
    m, t = hs - as_, hs + as_
    out = {}
    if spread is not None:
        out["home_cover"], out["away_cover"], out["push_spread"] = float((m > spread).mean()), float((m < spread).mean()), float((m == spread).mean())
    if total is not None:
        out["over"], out["under"], out["push_total"] = float((t > total).mean()), float((t < total).mean()), float((t == total).mean())
    return out


def show_line_box(res):
    h, a = res["home"], res["away"]
    hs, as_ = res["game"]["hs"], res["game"]["as"]
    mk = res.get("line")
    st.subheader("Versus the betting market")
    manual = False
    if mk is None:
        st.caption(f"No posted line was found for {a} @ {h} in the schedule data (lines usually appear a few days before kickoff, and only for games where {h} is the listed home team). You can type one in.")
        with st.expander("Compare to a line I type in"):
            st.caption("Spread = points the home team is favored by (use a negative number if the away team is favored).")
            c1, c2 = st.columns(2)
            ms = c1.number_input("Spread", value=0.0, step=0.5, key="man_spread")
            mt = c2.number_input("Total points", value=44.5, step=0.5, key="man_total")
            manual = st.checkbox("Use my line", key="man_use")
        if not manual:
            return
        mk = {"spread": float(ms), "total": float(mt), "p_home": None, "ml_home": None, "ml_away": None, "week": None, "date": "your line"}
    sim_m, sim_t, sim_p = float((hs - as_).mean()), float((hs + as_).mean()), float((hs > as_).mean())
    rows = []
    if mk["spread"] is not None:
        rows.append({"": "Spread", "Market": spread_label(h, a, mk["spread"]), "Simulator": spread_label(h, a, sim_m), f"Difference ({h} margin)": f"{sim_m - mk['spread']:+.1f} pts"})
    if mk["total"] is not None:
        rows.append({"": "Total points", "Market": f"{mk['total']:g}", "Simulator": f"{sim_t:.1f}", f"Difference ({h} margin)": f"{sim_t - mk['total']:+.1f} pts"})
    if mk["p_home"] is not None:
        rows.append({"": f"{h} win chance", "Market": f"{mk['p_home'] * 100:.1f}%", "Simulator": f"{sim_p * 100:.1f}%", f"Difference ({h} margin)": f"{(sim_p - mk['p_home']) * 100:+.1f} pts"})
    if rows:
        df = pd.DataFrame(rows).rename(columns={f"Difference ({h} margin)": "Sim minus market"})
        st.dataframe(df, hide_index=True)
    pr = line_probs(hs, as_, mk["spread"], mk["total"])
    bits = []
    if "home_cover" in pr:
        bits.append(f"{h} covers {pr['home_cover'] * 100:.1f}% | {a} covers {pr['away_cover'] * 100:.1f}%" + (f" | push {pr['push_spread'] * 100:.1f}%" if pr["push_spread"] > 0.005 else ""))
    if "over" in pr:
        bits.append(f"Over {pr['over'] * 100:.1f}% | Under {pr['under'] * 100:.1f}%" + (f" | push {pr['push_total'] * 100:.1f}%" if pr["push_total"] > 0.005 else ""))
    if bits:
        st.write("  \n".join(bits))
    st.caption("A cover or over needs a profit margin: at standard -110 pricing a bet has to win about 52.4% of the time to break even. The simulator doesn't see late lineup news, weather or betting-market information, so read differences as a starting point, not a pick. The backtest tab shows how the model has done against past lines.")


def default_qb(team, qbs_use, qbs_base, inj_map, use_ros):
    """The QB the lineup picker would choose by default, and the QB the team ratings were built around."""
    mine = qbs_use.get(team, [])
    base_list = qbs_base.get(team, []) if use_ros else mine
    s0 = base_list[0] if base_list else (mine[0] if mine else None)
    pick = None
    for q in mine:
        if not unavailable(inj_map.get(q["pid"], {}).get("status")) and not q.get("blocked"):
            pick = q
            break
    if pick is None and mine:
        pick = mine[0]
    adj = (pick["rate"] - s0["rate"]) * DROPBACKS * QB_WEIGHT if (pick is not None and s0 is not None) else 0.0
    return pick, s0, adj


def run_slate(R, S_use, sched, season, week, sims, qbs_use, qbs_base, use_ros, inj_df, use_inj, inj_weeks, situ=None):
    g = sched[(sched["season"] == season) & (sched["week"] == week) & sched["home_score"].isna()].sort_values(["gameday", "home_team"])
    rows = []
    for r in g.to_dict("records"):
        h, a = r["home_team"], r["away_team"]
        if h not in R["off"] or a not in R["off"]:
            continue
        neutral = str(r.get("location", "")).lower() == "neutral"
        have_inj = use_inj and week in inj_weeks
        im = {t: (inj_lookup(inj_df, t, week) if have_inj else {}) for t in (h, a)}
        qh, s0h, ah = default_qb(h, qbs_use, qbs_base, im[h], use_ros)
        qa, s0a, aa = default_qb(a, qbs_use, qbs_base, im[a], use_ros)
        sa, sn = situ_adj(situ, r, h, a, neutral)
        game = simulate_game(R, S_use, h, a, sims, neutral, {h: ah + sa.get(h, 0.0), a: aa + sa.get(a, 0.0)})
        hs, as_ = game["hs"], game["as"]
        mk = market_from_row(r)
        sim_m, sim_t, sim_p = float((hs - as_).mean()), float((hs + as_).mean()), float((hs > as_).mean())
        row = {"Date": str(r.get("gameday", ""))[5:], "Game": f"{a} @ {h}", "Sim favorite": h if sim_p >= 0.5 else a, "Home win %": sim_p * 100, "Sim score (away-home)": f"{as_.mean():.1f} - {hs.mean():.1f}", "Sim margin (home)": sim_m, "Sim total": sim_t}
        if mk:
            pr = line_probs(hs, as_, mk["spread"], mk["total"])
            row.update({"Line (home margin)": mk["spread"], "Sim minus line": (sim_m - mk["spread"]) if mk["spread"] is not None else None, "Home covers %": pr.get("home_cover", float("nan")) * 100,
                        "Total line": mk["total"], "Over %": pr.get("over", float("nan")) * 100, "Market home win %": (mk["p_home"] * 100) if mk["p_home"] is not None else None,
                        "Win % vs market": ((sim_p - mk["p_home"]) * 100) if mk["p_home"] is not None else None})
        def qtxt(t, q, s0, adj):
            if q is None:
                return f"{t}: ?"
            return f"{t}: {q['name']}" + (f" ({adj:+.1f})" if (s0 is not None and q['pid'] != s0['pid']) else "")
        row["QBs used"] = qtxt(a, qa, s0a, aa) + "  |  " + qtxt(h, qh, s0h, ah)
        row["Rest & travel"] = "; ".join(sn)
        pr0 = line_probs(hs, as_, mk["spread"] if mk else None, mk["total"] if mk else None)
        row.update({"_home": h, "_away": a, "_gameday": str(r.get("gameday", "")), "_p_home": sim_p, "_sim_m": sim_m, "_sim_t": sim_t, "_spread": mk["spread"] if mk else None, "_total": mk["total"] if mk else None,
                    "_ml_h": mk["ml_home"] if mk else None, "_ml_a": mk["ml_away"] if mk else None, "_mkt_p": mk["p_home"] if mk else None,
                    "_sp_h_odds": _num(r.get("home_spread_odds")), "_sp_a_odds": _num(r.get("away_spread_odds")), "_over_odds": _num(r.get("over_odds")), "_under_odds": _num(r.get("under_odds")),
                    "_p_hcov": pr0.get("home_cover"), "_p_acov": pr0.get("away_cover"), "_p_over": pr0.get("over"), "_p_under": pr0.get("under"),
                    "_qb_h": (qh["name"] if qh else None), "_qb_a": (qa["name"] if qa else None)})
        row["Injury report"] = "used" if have_inj else "not posted yet"
        rows.append(row)
    return pd.DataFrame(rows)


def _phi(x):
    return 0.5 * (1.0 + np.vectorize(math.erf)(np.asarray(x, dtype=float) / math.sqrt(2.0)))


@st.cache_data(show_spinner="Replaying games week by week...")
def backtest(_sched, decay, alpha, scope, version):
    """Walk-forward test of the team ratings: for every week, refit using only earlier games and predict that week."""
    s = _sched.dropna(subset=["home_score", "away_score"]).copy()
    s = s.sort_values(["season", "week"]).reset_index(drop=True)
    teams = sorted(set(s["home_team"]) | set(s["away_team"]))
    tidx = {t: i for i, t in enumerate(teams)}
    n, m = len(teams), len(s)
    hi, ai = s["home_team"].map(tidx).values, s["away_team"].map(tidx).values
    hfa = np.where(s["location"].astype(str).str.lower().eq("neutral"), 0, 1) if "location" in s.columns else np.ones(m)
    r = np.arange(m)
    X = np.zeros((2 * m, 2 * n + 1))
    X[r, hi] = 1
    X[r, n + ai] = 1
    X[r, -1] = hfa
    X[m + r, ai] = 1
    X[m + r, n + hi] = 1
    X[m + r, -1] = -hfa
    y = np.concatenate([s["home_score"].values, s["away_score"].values]).astype(float)
    key = (s["season"].astype(int) * 100 + s["week"].astype(int)).values
    latest_s = int(s["season"].max())
    targets = [latest_s] if scope == "cur" else [latest_s - 1, latest_s]
    out = []
    for (sea, wk), g in s[s["season"].isin(targets)].groupby(["season", "week"]):
        k = int(sea) * 100 + int(wk)
        train = key < k
        if train.sum() < 300:
            continue
        w = np.where(train, decay ** (int(sea) - s["season"].values), 0.0)
        model = Ridge(alpha=alpha).fit(X, y, sample_weight=np.tile(w, 2))
        c, b0 = model.coef_, float(model.intercept_)
        for i in g.index:
            ha = c[-1] * hfa[i]
            mu_h = b0 + c[hi[i]] + c[n + ai[i]] + ha
            mu_a = b0 + c[ai[i]] + c[n + hi[i]] - ha
            row = s.loc[i]
            out.append({"Season": int(sea), "Week": int(wk), "Home": row["home_team"], "Away": row["away_team"], "mu_h": mu_h, "mu_a": mu_a, "hs": row["home_score"], "as": row["away_score"],
                        "spread": _num(row.get("spread_line")), "total": _num(row.get("total_line")), "p_mkt": devig(row.get("home_moneyline"), row.get("away_moneyline"))})
    df = pd.DataFrame(out)
    if df.empty:
        return df, 13.5
    df["pred_m"] = df["mu_h"] - df["mu_a"]
    df["act_m"] = df["hs"] - df["as"]
    sigma = float(np.sqrt(np.mean((df["act_m"] - df["pred_m"]) ** 2)))
    df["p_home"] = _phi(df["pred_m"] / sigma)
    return df, sigma


def bt_summary(df):
    d = df[df["act_m"] != 0]
    y = (d["act_m"] > 0).astype(float)
    res = {"n": len(df), "acc": float(((d["pred_m"] > 0) == (d["act_m"] > 0)).mean()), "brier": float(((d["p_home"] - y) ** 2).mean()), "mae": float((df["act_m"] - df["pred_m"]).abs().mean())}
    return res


def bt_market(df):
    d = df[df["spread"].notna()].copy()
    if d.empty:
        return None
    nz = d[d["act_m"] != 0]
    out = {"n": len(d), "mae_model": float((d["act_m"] - d["pred_m"]).abs().mean()), "mae_mkt": float((d["act_m"] - d["spread"]).abs().mean())}
    nz2 = nz[nz["spread"] != 0]
    out["acc_model"] = float(((nz2["pred_m"] > 0) == (nz2["act_m"] > 0)).mean()) if len(nz2) else None
    out["acc_mkt"] = float(((nz2["spread"] > 0) == (nz2["act_m"] > 0)).mean()) if len(nz2) else None
    pm = nz[nz["p_mkt"].notna()]
    if len(pm):
        yy = (pm["act_m"] > 0).astype(float)
        out["brier_model"] = float(((pm["p_home"] - yy) ** 2).mean())
        out["brier_mkt"] = float(((pm["p_mkt"] - yy) ** 2).mean())
    # against the spread
    ats = []
    for label, thr in (("Every game", 0.0), ("Model differs from line by 2+ pts", 2.0), ("3+ pts", 3.0), ("5+ pts", 5.0)):
        z = d[(d["pred_m"] - d["spread"]).abs() >= thr]
        z = z[z["act_m"] != z["spread"]]
        if len(z) == 0:
            continue
        pick_home = z["pred_m"] > z["spread"]
        home_cov = z["act_m"] > z["spread"]
        win = (pick_home == home_cov)
        ats.append({"Games": label, "Bets": len(z), "Model right": int(win.sum()), "Hit rate": f"{win.mean() * 100:.1f}%"})
    out["ats"] = pd.DataFrame(ats)
    return out


def bt_calibration(df):
    d = df[df["act_m"] != 0].copy()
    fav = np.maximum(d["p_home"], 1 - d["p_home"])
    won = np.where(d["p_home"] >= 0.5, d["act_m"] > 0, d["act_m"] < 0)
    d["fav"], d["won"] = fav, won
    bins = [0.5, 0.6, 0.7, 0.8, 1.01]
    labs = ["50-60%", "60-70%", "70-80%", "80%+"]
    d["bin"] = pd.cut(d["fav"], bins=bins, labels=labs, right=False)
    g = d.groupby("bin", observed=True).agg(Games=("won", "size"), Predicted=("fav", "mean"), Actual=("won", "mean")).reset_index()
    g["Predicted"] = (g["Predicted"] * 100).round(1)
    g["Actual"] = (g["Actual"] * 100).round(1)
    return g.rename(columns={"bin": "Favorite predicted chance"})


def tune_grid(_sched, scope, version):
    rows = []
    for dec in (0.5, 0.65, 0.75, 0.9, 1.0):
        for al in (5.0, 10.0, 20.0, 40.0, 80.0):
            df, _ = backtest(_sched, dec, al, scope, version)
            if df.empty:
                continue
            sm = bt_summary(df)
            rows.append({"decay": dec, "alpha": al, "brier": sm["brier"], "mae": sm["mae"], "acc": sm["acc"]})
    return pd.DataFrame(rows)


# =====================================================================
# SEASON + PLAYOFF SIMULATOR
# =====================================================================
DIVS = {
    "AFC East": ["BUF", "MIA", "NE", "NYJ"], "AFC North": ["BAL", "CIN", "CLE", "PIT"], "AFC South": ["HOU", "IND", "JAX", "TEN"], "AFC West": ["DEN", "KC", "LAC", "LV"],
    "NFC East": ["DAL", "NYG", "PHI", "WAS"], "NFC North": ["CHI", "DET", "GB", "MIN"], "NFC South": ["ATL", "CAR", "NO", "TB"], "NFC West": ["ARI", "LA", "SEA", "SF"],
}
CONFS = {"AFC": [t for d, ts in DIVS.items() if d.startswith("AFC") for t in ts], "NFC": [t for d, ts in DIVS.items() if d.startswith("NFC") for t in ts]}
TEAM_DIV = {t: d for d, ts in DIVS.items() for t in ts}


def _phi_arr(x):
    return 0.5 * (1.0 + np.vectorize(math.erf)(np.asarray(x, dtype=float) / math.sqrt(2.0)))


def margin_tables(R):
    """Expected home margin for every home/away pair (with home field) and at a neutral site."""
    teams = R["teams"]
    n = len(teams)
    MU, MUN = np.zeros((n, n)), np.zeros((n, n))
    for i, h in enumerate(teams):
        for j, a in enumerate(teams):
            if i == j:
                continue
            x, y = expected_points(R, h, a, False)
            MU[i, j] = x - y
            x, y = expected_points(R, h, a, True)
            MUN[i, j] = x - y
    return MU, MUN


def _play(h, a, MU, sig, rg):
    p = _phi_arr(MU[h, a] / sig)
    return np.where(rg.random(h.shape) < p, h, a)


def seed_conference(key, div_cols):
    """key: (sims, 16) strength of each conference team in each simulated season; returns (sims, 7) team columns by seed."""
    win_idx = np.stack([cols[np.argmax(key[:, cols], axis=1)] for cols in div_cols], axis=1)
    wk = np.take_along_axis(key, win_idx, axis=1)
    order = np.argsort(-wk, axis=1)
    top4 = np.take_along_axis(win_idx, order, axis=1)
    k2 = key.copy()
    np.put_along_axis(k2, win_idx, -1e9, axis=1)
    wc = np.argsort(-k2, axis=1)[:, :3]
    return np.concatenate([top4, wc], axis=1)


def playoff_rounds(seeds, MU, sig, rg):
    """seeds: (sims, 7) GLOBAL team indices ordered by seed. Returns dict of arrays of team indices per round."""
    s = seeds
    w27 = _play(s[:, 1], s[:, 6], MU, sig, rg)
    w36 = _play(s[:, 2], s[:, 5], MU, sig, rg)
    w45 = _play(s[:, 3], s[:, 4], MU, sig, rg)
    n27 = np.where(w27 == s[:, 1], 2, 7)
    n36 = np.where(w36 == s[:, 2], 3, 6)
    n45 = np.where(w45 == s[:, 3], 4, 5)
    T4 = np.stack([s[:, 0], w27, w36, w45], axis=1)
    S4 = np.stack([np.ones_like(n27), n27, n36, n45], axis=1)
    o = np.argsort(S4, axis=1)
    T = np.take_along_axis(T4, o, axis=1)
    Sn = np.take_along_axis(S4, o, axis=1)
    d1 = _play(T[:, 0], T[:, 3], MU, sig, rg)
    sd1 = np.where(d1 == T[:, 0], Sn[:, 0], Sn[:, 3])
    d2 = _play(T[:, 1], T[:, 2], MU, sig, rg)
    sd2 = np.where(d2 == T[:, 1], Sn[:, 1], Sn[:, 2])
    host = np.where(sd1 < sd2, d1, d2)
    vis = np.where(sd1 < sd2, d2, d1)
    champ = _play(host, vis, MU, sig, rg)
    return {"divisional": T4, "conf_final": np.stack([d1, d2], axis=1), "champ": champ}


@st.cache_data(show_spinner="Simulating the rest of the season...")
def sim_season(_R, _sched, season, sims, seed, version, decay, alpha):
    R = _R
    teams = R["teams"]
    n = len(teams)
    tidx = {t: i for i, t in enumerate(teams)}
    reg = _sched[_sched["season"] == season]
    if "game_type" in reg.columns:
        reg = reg[reg["game_type"] == "REG"]
    done = reg.dropna(subset=["home_score", "away_score"])
    rest = reg[reg["home_score"].isna() | reg["away_score"].isna()]
    W0, L0, T0, PD0 = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    for r in done.itertuples(index=False):
        h, a = tidx.get(r.home_team), tidx.get(r.away_team)
        if h is None or a is None:
            continue
        d = float(r.home_score) - float(r.away_score)
        PD0[h] += d
        PD0[a] -= d
        if d > 0:
            W0[h] += 1
            L0[a] += 1
        elif d < 0:
            W0[a] += 1
            L0[h] += 1
        else:
            T0[h] += 1
            T0[a] += 1
    rg = np.random.default_rng(seed)
    G = len(rest)
    hi = rest["home_team"].map(tidx).values.astype(int)
    ai = rest["away_team"].map(tidx).values.astype(int)
    neutral = rest["location"].astype(str).str.lower().eq("neutral").values if "location" in rest.columns else np.zeros(G, dtype=bool)
    MU, MUN = margin_tables(R)
    mu = np.where(neutral, MUN[hi, ai], MU[hi, ai])
    sig = math.sqrt(2.0) * R["sd"]
    M = np.round(mu[None, :] + sig * rg.standard_normal((sims, G)))
    M = np.where(M == 0, np.where(rg.random((sims, G)) < 0.5, 1.0, -1.0), M)
    hw = (M > 0).astype(float)
    H = np.zeros((G, n))
    A = np.zeros((G, n))
    H[np.arange(G), hi] = 1
    A[np.arange(G), ai] = 1
    wins = W0 + 0.5 * T0 + hw @ H + (1 - hw) @ A
    pdiff = PD0 + M @ H - M @ A
    key_all = wins + pdiff / 1000.0 + rg.random((sims, n)) * 1e-6
    res = {"teams": teams, "W0": W0, "L0": L0, "T0": T0, "games_left": G, "exp_wins": wins.mean(0)}
    conf_seeds = {}
    stat = {k: np.zeros(n) for k in ("playoffs", "division", "seed1", "divisional", "conf_final", "super_bowl", "champion")}
    seedcount = np.zeros((n, 7))
    for conf, tl in CONFS.items():
        cols = np.array([tidx[t] for t in tl])
        div_cols = [np.array([tl.index(t) for t in ts]) for d, ts in DIVS.items() if d.startswith(conf)]
        local = seed_conference(key_all[:, cols], div_cols)
        gl = cols[local]
        conf_seeds[conf] = gl
        for k in range(7):
            seedcount[:, k] += np.bincount(gl[:, k], minlength=n)
        stat["playoffs"] += np.bincount(gl.ravel(), minlength=n)
        stat["division"] += np.bincount(gl[:, :4].ravel(), minlength=n)
        stat["seed1"] += np.bincount(gl[:, 0], minlength=n)
    champs = {}
    for conf in CONFS:
        pr = playoff_rounds(conf_seeds[conf], MU, sig, rg)
        stat["divisional"] += np.bincount(pr["divisional"].ravel(), minlength=n)
        stat["conf_final"] += np.bincount(pr["conf_final"].ravel(), minlength=n)
        champs[conf] = pr["champ"]
        stat["super_bowl"] += np.bincount(pr["champ"], minlength=n)
    sb = _play(champs["AFC"], champs["NFC"], MUN, sig, rg)
    stat["champion"] += np.bincount(sb, minlength=n)
    res["stat"] = {k: v / sims for k, v in stat.items()}
    res["seedprob"] = seedcount / sims
    ta = np.array(teams)
    res["sb_pairs"] = pd.Series([f"{a} vs {b}" for a, b in zip(ta[champs["AFC"]], ta[champs["NFC"]])]).value_counts(normalize=True).head(8)
    res["sims"] = sims
    return res


def projected_seeds(res):
    """Most likely team for each seed slot in each conference, assigned greedily without repeats."""
    teams = res["teams"]
    out = {}
    for conf, tl in CONFS.items():
        idx = [teams.index(t) for t in tl]
        used = set()
        row = []
        for k in range(7):
            best = max((res["seedprob"][i, k], i) for i in idx if i not in used)[1]
            used.add(best)
            row.append(teams[best])
        out[conf] = row
    return out


def run_bracket(R, bracket, sims, seed):
    """bracket: {conf: [7 teams by seed]}. Simulates the playoffs from fixed seeds."""
    teams = R["teams"]
    tidx = {t: i for i, t in enumerate(teams)}
    MU, MUN = margin_tables(R)
    sig = math.sqrt(2.0) * R["sd"]
    rg = np.random.default_rng(seed)
    n = len(teams)
    stat = {k: np.zeros(n) for k in ("divisional", "conf_final", "super_bowl", "champion")}
    champs = {}
    for conf in ("AFC", "NFC"):
        sd = np.tile(np.array([tidx[t] for t in bracket[conf]]), (sims, 1))
        pr = playoff_rounds(sd, MU, sig, rg)
        stat["divisional"] += np.bincount(pr["divisional"].ravel(), minlength=n)
        stat["conf_final"] += np.bincount(pr["conf_final"].ravel(), minlength=n)
        stat["super_bowl"] += np.bincount(pr["champ"], minlength=n)
        champs[conf] = pr["champ"]
    sb = _play(champs["AFC"], champs["NFC"], MUN, sig, rg)
    stat["champion"] += np.bincount(sb, minlength=n)
    games = []
    for conf in ("AFC", "NFC"):
        b = bracket[conf]
        for hs_, as_ in ((2, 7), (3, 6), (4, 5)):
            h, a = tidx[b[hs_ - 1]], tidx[b[as_ - 1]]
            p = float(_phi_arr(MU[h, a] / sig))
            games.append({"Conference": conf, "Wild card game": f"({as_}) {b[as_ - 1]} at ({hs_}) {b[hs_ - 1]}", "Home win chance": f"{p * 100:.1f}%"})
    return {k: v / sims for k, v in stat.items()}, pd.DataFrame(games)


# =====================================================================
# BETTING MATH
# =====================================================================
def american_to_dec(o):
    o = float(o)
    return 1.0 + o / 100.0 if o > 0 else 1.0 + 100.0 / (-o)


def make_bets(sdf, bankroll, kelly_frac):
    """Every moneyline / spread / total bet implied by the slate sims, with edge, expected value and a fractional-Kelly stake."""
    rows = []
    for r in sdf.to_dict("records"):
        h, a = r["_home"], r["_away"]
        legs = []
        mlh, mla = _num(r.get("_ml_h")), _num(r.get("_ml_a"))
        if mlh is not None and mla is not None:
            legs.append((f"{h} moneyline", mlh, r["_p_home"], 1 - r["_p_home"]))
            legs.append((f"{a} moneyline", mla, 1 - r["_p_home"], r["_p_home"]))
        sp = _num(r.get("_spread"))
        if sp is not None and _num(r.get("_p_hcov")) is not None:
            oh = _num(r.get("_sp_h_odds")) or -110.0
            oa = _num(r.get("_sp_a_odds")) or -110.0
            legs.append((f"{h} {-sp:+g}" if sp != 0 else f"{h} pick'em", oh, r["_p_hcov"], r["_p_acov"]))
            legs.append((f"{a} {sp:+g}" if sp != 0 else f"{a} pick'em", oa, r["_p_acov"], r["_p_hcov"]))
        tl = _num(r.get("_total"))
        if tl is not None and _num(r.get("_p_over")) is not None:
            oo = _num(r.get("_over_odds")) or -110.0
            ou = _num(r.get("_under_odds")) or -110.0
            legs.append((f"Over {tl:g}", oo, r["_p_over"], r["_p_under"]))
            legs.append((f"Under {tl:g}", ou, r["_p_under"], r["_p_over"]))
        for name, odds, pw, pl in legs:
            dec = american_to_dec(odds)
            b = dec - 1.0
            if pw + pl <= 0:
                continue
            ev = pw * b - pl
            cond = pw / (pw + pl)
            kelly = max(0.0, (pw * b - pl) / (b * (pw + pl)))
            rows.append({"Game": r["Game"], "Bet": name, "Price": f"{odds:+.0f}", "Sim win %": pw * 100, "Needed to break even %": 100.0 / dec, "Edge (pts)": (cond - 1.0 / dec) * 100,
                         "Expected profit per $100": ev * 100, "Stake ($)": bankroll * kelly * kelly_frac, "_ev": ev})
    out = pd.DataFrame(rows)
    if len(out):
        out = out.sort_values("_ev", ascending=False).reset_index(drop=True)
    return out


# =====================================================================
# PREDICTION TRACKER
# =====================================================================
PRED_COLS = ["saved_at", "season", "week", "home", "away", "gameday", "p_home", "sim_margin", "sim_total", "line_spread", "line_total", "market_p_home", "qb_home", "qb_away", "late"]


def pred_path():
    try:
        base = os.path.dirname(os.path.abspath(__file__))
    except Exception:
        base = os.getcwd()
    return os.path.join(base, "nfl_predictions.csv")


def _clean_preds(df):
    df = df.copy()
    for c in PRED_COLS:
        if c not in df.columns:
            df[c] = None
    df = df[PRED_COLS].copy()
    df["season"] = pd.to_numeric(df["season"], errors="coerce")
    df["week"] = pd.to_numeric(df["week"], errors="coerce")
    for c in ("p_home", "sim_margin", "sim_total", "line_spread", "line_total", "market_p_home"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["late"] = df["late"].astype(str).str.lower().isin(["true", "1", "yes"])
    return df.dropna(subset=["season", "week", "home", "away"]).reset_index(drop=True)


PRED_REMOTE = "nfl_predictions_app.csv"      # picks saved inside the app, kept on the GitHub data branch when a token is set
PRED_KEY = ["season", "week", "home", "away"]


def _pred_key(d):
    return d["season"].astype(int).astype(str) + "|" + d["week"].astype(int).astype(str) + "|" + d["home"].astype(str) + "|" + d["away"].astype(str)


def _merge_preds(frames):
    """One row per game: a pick saved before the game beats one saved after; among those, the newest save wins."""
    frames = [_clean_preds(f) for f in frames if f is not None and len(f)]
    if not frames:
        return _clean_preds(pd.DataFrame(columns=PRED_COLS))
    d = pd.concat(frames, ignore_index=True)
    d["saved_at"] = d["saved_at"].fillna("").astype(str)
    d["_k"] = _pred_key(d)
    d = d.sort_values(["late", "saved_at"], ascending=[False, True], kind="stable").drop_duplicates("_k", keep="last").drop(columns="_k")
    return d.sort_values(["season", "week", "home"]).reset_index(drop=True)


def load_preds():
    frames = []
    p = pred_path()
    if os.path.exists(p):                      # the file in your repo (the daily robot's picks) or the local file
        try:
            frames.append(pd.read_csv(p))
        except Exception:
            pass
    if _gh_cfg():                              # picks saved inside the app
        frames.append(store_read(PRED_REMOTE, tuple(PRED_COLS), "github"))
    mem = st.session_state.get("preds_mem")
    if mem is not None:
        frames.append(mem)
    return _merge_preds(frames)


def add_preds(new):
    old = load_preds()
    new = _clean_preds(new)
    if len(old) and len(new):
        # a pick saved before the game must not be overwritten by one saved after it started
        keep_old = set(_pred_key(old[~old["late"].astype(bool)]))
        new = new[~(new["late"].astype(bool) & _pred_key(new).isin(keep_old))]
    ok = True
    if len(new):
        if _gh_cfg():
            ok, where = store_append(PRED_REMOTE, PRED_COLS, new, PRED_KEY, "Save picks")
            st.session_state["pred_where"] = where
        else:
            try:
                _merge_preds([old, new]).to_csv(pred_path(), index=False)
                st.session_state["pred_where"] = "local"
            except Exception:
                ok = False
    allp = _merge_preds([old, new])
    st.session_state["preds_mem"] = allp
    return allp, ok


def clear_preds():
    st.session_state["preds_mem"] = _clean_preds(pd.DataFrame(columns=PRED_COLS))
    if _gh_cfg():
        _store_modify(PRED_REMOTE, PRED_COLS, lambda cur: cur.iloc[0:0], "Clear picks")
    try:
        pd.DataFrame(columns=PRED_COLS).to_csv(pred_path(), index=False)
    except Exception:
        pass


def slate_to_preds(sl, season):
    now = pd.Timestamp.now(tz="UTC")
    rows = []
    for r in sl["df"].to_dict("records"):
        gd = pd.Timestamp(r["_gameday"], tz="UTC") if r.get("_gameday") else None
        late = bool(gd is not None and now >= gd + pd.Timedelta(days=1))
        rows.append({"saved_at": now.strftime("%Y-%m-%d %H:%M"), "season": season, "week": sl["week"], "home": r["_home"], "away": r["_away"], "gameday": r.get("_gameday"), "p_home": r["_p_home"],
                     "sim_margin": r["_sim_m"], "sim_total": r["_sim_t"], "line_spread": r.get("_spread"), "line_total": r.get("_total"), "market_p_home": r.get("_mkt_p"),
                     "qb_home": r.get("_qb_h"), "qb_away": r.get("_qb_a"), "late": late})
    return pd.DataFrame(rows)


def grade_preds(preds, sched, include_late=False):
    p = preds if include_late else preds[~preds["late"]]
    s = sched[["season", "week", "home_team", "away_team", "home_score", "away_score"]].rename(columns={"home_team": "home", "away_team": "away"})
    m = p.merge(s, on=["season", "week", "home", "away"], how="left")
    m["done"] = m["home_score"].notna() & m["away_score"].notna()
    m["act_m"] = m["home_score"] - m["away_score"]
    m["act_t"] = m["home_score"] + m["away_score"]
    return m


def tracker_summary(m):
    d = m[m["done"] & (m["act_m"] != 0)]
    out = {"n": int(m["done"].sum())}
    if len(d):
        y = (d["act_m"] > 0).astype(float)
        out["acc"] = float(((d["p_home"] > 0.5) == (d["act_m"] > 0)).mean())
        out["brier"] = float(((d["p_home"] - y) ** 2).mean())
        dm = d[d["market_p_home"].notna()]
        if len(dm):
            ym = (dm["act_m"] > 0).astype(float)
            out["n_m"] = len(dm)
            out["brier_model_m"] = float(((dm["p_home"] - ym) ** 2).mean())
            out["brier_mkt_m"] = float(((dm["market_p_home"] - ym) ** 2).mean())
            out["acc_model_m"] = float(((dm["p_home"] > 0.5) == (dm["act_m"] > 0)).mean())
            out["acc_mkt_m"] = float(((dm["market_p_home"] > 0.5) == (dm["act_m"] > 0)).mean())
    ats = m[m["done"] & m["line_spread"].notna()]
    if len(ats):
        pick_home = ats["sim_margin"] > ats["line_spread"]
        w = int(((pick_home & (ats["act_m"] > ats["line_spread"])) | (~pick_home & (ats["act_m"] < ats["line_spread"]))).sum())
        pu = int((ats["act_m"] == ats["line_spread"]).sum())
        out["ats"] = (w, len(ats) - w - pu, pu)
    ou = m[m["done"] & m["line_total"].notna()]
    if len(ou):
        pick_over = ou["sim_total"] > ou["line_total"]
        w = int(((pick_over & (ou["act_t"] > ou["line_total"])) | (~pick_over & (ou["act_t"] < ou["line_total"]))).sum())
        pu = int((ou["act_t"] == ou["line_total"]).sum())
        out["ou"] = (w, len(ou) - w - pu, pu)
    return out


def units_110(rec):
    return rec[0] * (100.0 / 110.0) - rec[1]


def compute_slate(week, sims):
    S_sl = S_all if (use_style and S_all) else None
    sl = {"week": week, "sims": sims, "df": run_slate(R, S_sl, sched, latest, week, sims, qbs, qbs0, bool((use_ros and not ros_df.empty) or use_depth), inj_df, use_inj, set(weeks), dict(SITU, apply=use_situ)), "ros": bool(use_ros and not ros_df.empty), "ov": len(ov_eff)}
    st.session_state["slate"] = sl
    return sl


# =====================================================================
# BETS: model probabilities, prop board, bet slip, and a per-profile tracker that grades itself
# =====================================================================
import re as _re

STAT_COL = {"Pass yds": ["passing_yards"], "Pass TD": ["passing_tds"], "INT": ["interceptions"], "Rush yds": ["rushing_yards"], "Rush TD": ["rushing_tds"],
            "Rec": ["receptions"], "Rec yds": ["receiving_yards"], "Rec TD": ["receiving_tds"], "Anytime TD": ["rushing_tds", "receiving_tds"]}
BET_COLS = ["id", "profile", "placed_at", "kind", "season", "week", "home", "away", "gameday", "desc", "market", "pick", "line", "odds", "stake", "model_p", "ev", "player", "team", "stat", "status", "pnl", "settled_at", "legs"]


def safe_profile(name):
    s = _re.sub(r"[^A-Za-z0-9_-]", "", str(name or "").strip())[:24]
    return s or "me"


def bets_path(profile):
    try:
        base = os.path.dirname(os.path.abspath(__file__))
    except Exception:
        base = os.getcwd()
    return os.path.join(base, f"nfl_bets_{safe_profile(profile)}.csv")


def _clean_bets(df):
    df = df.copy()
    for c in BET_COLS:
        if c not in df.columns:
            df[c] = None
    df = df[BET_COLS].copy()
    for c in ("season", "week", "line", "odds", "stake", "model_p", "ev", "pnl"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["status"] = df["status"].fillna("open").replace("", "open")
    df = df.dropna(subset=["id"]).copy()
    df["id"] = df["id"].astype(str)
    return df.reset_index(drop=True)


def bets_file(profile):
    return f"nfl_bets_{safe_profile(profile)}.csv"


def load_bets(profile):
    if _gh_cfg():
        return _clean_bets(store_read(bets_file(profile), tuple(BET_COLS), "github"))
    p = bets_path(profile)
    df = None
    if os.path.exists(p):
        try:
            df = pd.read_csv(p)
        except Exception:
            df = None
    if df is None:
        df = st.session_state.get(f"bets_mem_{safe_profile(profile)}")
    if df is None:
        df = pd.DataFrame(columns=BET_COLS)
    return _clean_bets(df)


def _save_bets_local(df, profile):
    df = _clean_bets(df)
    st.session_state[f"bets_mem_{safe_profile(profile)}"] = df
    try:
        df.to_csv(bets_path(profile), index=False)
        return True
    except Exception:
        return False


def upsert_bets(rows, profile):
    """Adds new bets or replaces changed ones (matched by id). Only the rows you pass are touched, so two devices can't wipe each other's bets."""
    rows = _clean_bets(rows)
    if rows.empty:
        return True
    if _gh_cfg():
        ok, where = store_append(bets_file(profile), BET_COLS, rows, ["id"], "Update bets")
        st.session_state["bet_where"] = where
        return ok
    cur = load_bets(profile)
    return _save_bets_local(pd.concat([cur, rows], ignore_index=True).drop_duplicates("id", keep="last"), profile)


def delete_bet(cid, profile):
    if _gh_cfg():
        return _store_modify(bets_file(profile), BET_COLS, lambda cur: cur[cur["id"].astype(str) != str(cid)], "Delete bet")
    cur = load_bets(profile)
    return _save_bets_local(cur[cur["id"].astype(str) != str(cid)], profile)


def add_bet(profile, row):
    row = dict(row)
    row.update({"id": f"{pd.Timestamp.now(tz='UTC').strftime('%Y%m%d%H%M%S%f')}", "profile": safe_profile(profile), "placed_at": pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d %H:%M"), "status": "open", "pnl": None})
    return upsert_bets(pd.DataFrame([row]), profile)


def split_probs(win, push, loss=None):
    return float(win), float(push), float(1.0 - win - push if loss is None else loss)


def p_from_draws(d, line, side):
    d = np.asarray(d)
    if side == "Over":
        return split_probs((d > line).mean(), (d == line).mean())
    return split_probs((d < line).mean(), (d == line).mean())


def p_game(hs, as_, market, pick, line, home, away):
    """Win, push and loss chances for a game bet. Spread lines are written the way a sportsbook shows them for the team you pick (e.g. -3.5 or +7)."""
    hs, as_ = np.asarray(hs), np.asarray(as_)
    if market == "Moneyline":
        a, b = (hs, as_) if pick == home else (as_, hs)
        return split_probs((a > b).mean(), (a == b).mean())
    if market == "Spread":
        a, b = (hs, as_) if pick == home else (as_, hs)
        x = a - b + line
        return split_probs((x > 0).mean(), (x == 0).mean())
    t = hs + as_
    return split_probs((t > line).mean(), (t == line).mean()) if pick == "Over" else split_probs((t < line).mean(), (t == line).mean())


def bet_math(pw, pp, pl, odds, stake=0.0, bankroll=1000.0, frac=0.25):
    dec = american_to_dec(odds)
    b = dec - 1.0
    ev = pw * b - pl
    be = 1.0 / dec
    kelly = max(0.0, (pw * b - pl) / (b * (pw + pl))) if (pw + pl) > 0 else 0.0
    return {"dec": dec, "ev": ev, "be": be, "kelly": kelly, "stake_k": bankroll * kelly * frac, "edge": (pw / (pw + pl) - be) * 100 if (pw + pl) > 0 else 0.0, "to_win": stake * b}


def best_line(d):
    d = np.sort(np.asarray(d))
    med = float(np.median(d))
    cands = [np.floor(med) + k + 0.5 for k in (-2, -1, 0, 1)]
    cands = [c for c in cands if c >= 0.5] or [0.5]
    best = min(cands, key=lambda c: abs((1.0 - np.searchsorted(d, c, side="right") / len(d)) - 0.5))
    return float(best)


def prop_board(draws):
    rows = []
    for (team, name, stat), d in draws.items():
        d = np.asarray(d)
        line = 0.5 if stat == "Anytime TD" else best_line(d)
        if stat != "Anytime TD" and d.mean() < 0.05:
            continue
        po, pu = float((d > line).mean()), float((d < line).mean())
        rows.append({"Player": name, "Team": team, "Prop": stat, "Avg": round(float(d.mean()), 1), "Line": line, "Over %": po * 100, "Under %": pu * 100})
    out = pd.DataFrame(rows)
    return out.sort_values(["Team", "Player", "Prop"]).reset_index(drop=True) if len(out) else out


def find_any_game(sched, season, home, away):
    x = sched[(sched["season"] == season) & (((sched["home_team"] == home) & (sched["away_team"] == away)) | ((sched["home_team"] == away) & (sched["away_team"] == home)))].copy()
    if x.empty:
        return None
    x["open"] = x["home_score"].isna()
    return x.sort_values(["open", "week"], ascending=[False, True]).iloc[0]


def _settle(status_p, stake, odds):
    if status_p == "won":
        return stake * (american_to_dec(odds) - 1.0)
    if status_p == "lost":
        return -stake
    return 0.0


def stats_pending(pl, season, week, team, gameday):
    """True while a finished game's player stats have not been published yet (they usually arrive the next day), so a prop must wait instead of grading as void."""
    try:
        if ((pl["season"] == season) & (pl["week"] == week) & (pl["tm"] == team)).any():
            return False
        gd = pd.to_datetime(gameday, errors="coerce")
        return bool(pd.isna(gd) or (pd.Timestamp.now() - gd).days < 4)
    except Exception:
        return False


def grade_bets(bets, sched, pl):
    """Settles every open bet whose game is final: game bets from the schedule's scores, props from the player's real box-score stats."""
    b = bets.copy()
    changed = 0
    for i, r in b[b["status"] == "open"].iterrows():
        g = sched[(sched["season"] == r["season"]) & (sched["week"] == r["week"]) & (sched["home_team"] == r["home"]) & (sched["away_team"] == r["away"])]
        if g.empty or pd.isna(g.iloc[0]["home_score"]) or pd.isna(g.iloc[0]["away_score"]):
            continue
        hs, as_ = float(g.iloc[0]["home_score"]), float(g.iloc[0]["away_score"])
        res = None
        if r["kind"] == "sgp":
            res = grade_sgp(r, hs, as_, pl)
            if res is None:
                continue
        elif r["kind"] == "game":
            if r["market"] == "Moneyline":
                a, o = (hs, as_) if r["pick"] == r["home"] else (as_, hs)
                res = "won" if a > o else ("push" if a == o else "lost")
            elif r["market"] == "Spread":
                a, o = (hs, as_) if r["pick"] == r["home"] else (as_, hs)
                x = a - o + float(r["line"])
                res = "won" if x > 0 else ("push" if x == 0 else "lost")
            else:
                tt = hs + as_
                res = "push" if tt == float(r["line"]) else ("won" if ((tt > float(r["line"])) == (r["pick"] == "Over")) else "lost")
        else:
            cols = STAT_COL.get(r["stat"], [])
            if stats_pending(pl, r["season"], r["week"], r["team"], g.iloc[0].get("gameday")):
                continue
            x = pl[(pl["season"] == r["season"]) & (pl["week"] == r["week"]) & (pl["pname"] == r["player"]) & (pl["tm"] == r["team"])]
            if x.empty or not cols:
                res = "void"
            else:
                v = float(sum(x[c].sum() for c in cols if c in x.columns))
                ln = float(r["line"])
                res = "push" if v == ln else ("won" if ((v > ln) == (r["pick"] == "Over")) else "lost")
        b.at[i, "status"] = res
        b.at[i, "pnl"] = _settle(res, float(r["stake"]), float(r["odds"]))
        b.at[i, "settled_at"] = pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d %H:%M")
        changed += 1
    return b, changed


def bet_summary(b):
    s = b[b["status"].isin(["won", "lost", "push"])]
    out = {"n": len(s), "open": int((b["status"] == "open").sum()), "won": int((s["status"] == "won").sum()), "lost": int((s["status"] == "lost").sum()), "push": int((s["status"] == "push").sum())}
    out["staked"] = float(s["stake"].sum())
    out["profit"] = float(s["pnl"].sum())
    out["roi"] = out["profit"] / out["staked"] * 100 if out["staked"] > 0 else 0.0
    dec = s[s["status"].isin(["won", "lost"])]
    out["hit"] = float((dec["status"] == "won").mean() * 100) if len(dec) else None
    out["avg_p"] = float(dec["model_p"].mean() * 100) if len(dec) and dec["model_p"].notna().any() else None
    return out


# =====================================================================
# V7: depth chart starters, same-game parlays, game cards
# =====================================================================
@st.cache_data(ttl=3600, show_spinner=False)
def load_depth(season):
    """Latest nflverse depth chart: {team: {pos: [(gsis_id, name), ...]}} in depth order (starter first)."""
    try:
        d = to_pandas(nfl.load_depth_charts([int(season)]))
    except Exception:
        return {}
    if d is None or len(d) == 0 or "pos_abb" not in d.columns:
        return {}
    d = d[d["pos_abb"].isin(["QB", "RB", "WR", "TE"])].copy()
    d["team"] = d["team"].replace(FIX)
    d = d[d["dt"] == d.groupby("team")["dt"].transform("max")]
    out = {}
    for (t, pos), g in d.sort_values(["pos_rank", "pos_slot"]).groupby(["team", "pos_abb"]):
        seen, lst = set(), []
        for _, r in g.iterrows():
            key = r.get("gsis_id") or r.get("player_name")
            if key in seen:
                continue
            seen.add(key)
            lst.append((r.get("gsis_id"), r.get("player_name")))
        out.setdefault(t, {})[pos] = lst
    return out


def _dc_sort(cands, order):
    """Players on the depth chart first, in depth order; everyone else keeps their usage order."""
    by_id = {pid: i for i, (pid, nm) in enumerate(order) if pid}
    by_nm = {nm: i for i, (pid, nm) in enumerate(order)}
    def rank(c):
        i = by_id.get(c.get("pid"))
        if i is None:
            i = by_nm.get(c.get("name"))
        return i
    ranked = [(rank(c), j, c) for j, c in enumerate(cands)]
    on = sorted([x for x in ranked if x[0] is not None], key=lambda x: x[0])
    off = [x for x in ranked if x[0] is None]
    return [x[2] for x in on] + [x[2] for x in off]


def apply_depth(pool, qbs, depth):
    """Returns copies of the pool and QB lists reordered so the depth-chart starters come first."""
    p2 = {}
    for t, by_pos in pool.items():
        p2[t] = {pos: (_dc_sort(lst, depth.get(t, {}).get(pos, [])) if depth.get(t, {}).get(pos) else list(lst)) for pos, lst in by_pos.items()}
    q2 = {t: (_dc_sort(lst, depth.get(t, {}).get("QB", [])) if depth.get(t, {}).get("QB") else list(lst)) for t, lst in qbs.items()}
    return p2, q2


def _am_from_dec(dec):
    dec = max(float(dec), 1.0001)
    return (dec - 1.0) * 100.0 if dec >= 2.0 else -100.0 / (dec - 1.0)


def leg_label(leg):
    if leg["type"] == "game":
        if leg["market"] == "Moneyline":
            return f"{leg['pick']} moneyline"
        if leg["market"] == "Spread":
            return f"{leg['pick']} {float(leg['line']):+g}"
        return f"{leg['pick']} {float(leg['line']):g} total points"
    return f"{leg['player']} {leg['pick']} {float(leg['line']):g} {leg['stat']}"


def leg_outcome(leg, hs, as_, draws, home):
    """Boolean arrays (win, push) over the simulations for one parlay leg."""
    hs, as_ = np.asarray(hs), np.asarray(as_)
    line = float(leg.get("line") or 0.0)
    if leg["type"] == "game":
        m, pick = leg["market"], leg["pick"]
        if m in ("Moneyline", "Spread"):
            a, b = (hs, as_) if pick == home else (as_, hs)
            x = a - b + (line if m == "Spread" else 0.0)
            return x > 0, x == 0
        t = hs + as_
        return ((t > line) if pick == "Over" else (t < line)), t == line
    d = np.asarray(draws[(leg["team"], leg["player"], leg["stat"])])[:len(hs)]
    return ((d > line) if leg["pick"] == "Over" else (d < line)), d == line


def sgp_probs(legs, hs, as_, draws, home):
    """Joint chances for all legs from the SAME simulated games, so correlation is built in."""
    n = len(hs)
    outs = [leg_outcome(l, hs, as_, draws, home) for l in legs]
    allwin = np.ones(n, bool)
    anyloss = np.zeros(n, bool)
    for w, p in outs:
        allwin &= w
        anyloss |= ~(w | p)
    pw = float(allwin.mean())
    pl_ = float(anyloss.mean())
    pp = float(1.0 - pw - pl_)
    singles = [(float(w.mean()), float(p.mean())) for w, p in outs]
    indep = float(np.prod([s[0] for s in singles])) if singles else 0.0
    return {"pw": pw, "pp": pp, "pl": pl_, "singles": singles, "indep": indep, "n": n, "n_win": int(allwin.sum())}


def grade_sgp(r, hs, as_, pl):
    """Parlay result from the final score and real player stats: any lost leg loses, every leg won wins, otherwise push."""
    try:
        legs = json.loads(r["legs"])
    except Exception:
        return None
    home = r["home"]
    res = []
    for lg in legs:
        line = float(lg.get("line") or 0.0)
        if lg["type"] == "game":
            m, pick = lg["market"], lg["pick"]
            if m in ("Moneyline", "Spread"):
                a, o = (hs, as_) if pick == home else (as_, hs)
                x = a - o + (line if m == "Spread" else 0.0)
                res.append("won" if x > 0 else ("push" if x == 0 else "lost"))
            else:
                t = hs + as_
                res.append("push" if t == line else ("won" if ((t > line) == (pick == "Over")) else "lost"))
        else:
            cols = STAT_COL.get(lg["stat"], [])
            if stats_pending(pl, r["season"], r["week"], lg["team"], r.get("gameday")):
                return None         # the player stats are not out yet: wait
            x = pl[(pl["season"] == r["season"]) & (pl["week"] == r["week"]) & (pl["pname"] == lg["player"]) & (pl["tm"] == lg["team"])]
            if x.empty or not cols:
                res.append("push")      # player never appeared: the leg is voided
            else:
                v = float(sum(x[c].sum() for c in cols if c in x.columns))
                res.append("push" if v == line else ("won" if ((v > line) == (lg["pick"] == "Over")) else "lost"))
    if "lost" in res:
        return "lost"
    if res and all(s == "won" for s in res):
        return "won"
    return "push"


def _hex_rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def card_color(t):
    """Team color, lightened when it would vanish on a dark background."""
    c = COLORS.get(t, "#4b5563")
    r, g, b = _hex_rgb(c)
    lum = (0.2126 * r + 0.7152 * g + 0.0722 * b) / 255
    if lum < 0.16:
        k = 0.30
        r, g, b = (int(v + (255 - v) * k) for v in (r, g, b))
    return f"#{r:02x}{g:02x}{b:02x}"


def spread_text(spread, home, away):
    if spread is None or (isinstance(spread, float) and np.isnan(spread)):
        return ""
    if abs(spread) < 0.01:
        return "PK"
    return f"{home} -{abs(spread):g}" if spread > 0 else f"{away} -{abs(spread):g}"


def game_card_html(away, home, p_home, sim_a, sim_h, spread=None, total=None, mkt_p=None, qb_a=None, qb_h=None, date="", note=""):
    ca, ch = card_color(away), card_color(home)
    pa = (1 - p_home) * 100
    ph = p_home * 100
    fav = home if p_home >= 0.5 else away
    tag = ""
    if mkt_p is not None and not (isinstance(mkt_p, float) and np.isnan(mkt_p)):
        d = (p_home - mkt_p) * 100
        if abs(d) >= 4:
            side = home if d > 0 else away
            tag = f'<span class="g7tag">Model vs market: {side} +{abs(d):.0f} pts win chance</span>'
    sp = spread_text(spread, home, away)
    nt = f'<div class="g7sub">{note}</div>' if note else ""
    bits = []
    if sp:
        bits.append(f"Line {sp}")
    if total is not None and not (isinstance(total, float) and np.isnan(total)):
        bits.append(f"O/U {float(total):g}")
    bits.append(f"Sim {away} {sim_a:.0f} - {home} {sim_h:.0f}")
    qbs = ""
    if qb_a or qb_h:
        qbs = f'<div class="g7sub">QB: {qb_a or "?"} / {qb_h or "?"}</div>'
    return (f'<div class="g7card" style="background:linear-gradient(100deg,{ca}d9 0%,#0f172a 46%,#0f172a 54%,{ch}d9 100%)">'
            f'<div class="g7top"><span>{date}</span><span>{fav} favored</span></div>'
            f'<div class="g7row"><div class="g7team">{away}<small>{pa:.0f}%</small></div><div class="g7at">@</div><div class="g7team r">{home}<small>{ph:.0f}%</small></div></div>'
            f'<div class="g7bar"><i style="width:{pa:.1f}%;background:{ca}"></i><i style="width:{ph:.1f}%;background:{ch}"></i></div>'
            f'<div class="g7sub">{"  |  ".join(bits)}</div>{qbs}{nt}{tag}</div>')


G7_CSS = """
<style>
.g7grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(270px,1fr));gap:.7rem;margin:.4rem 0 1rem}
.g7card{border-radius:14px;padding:.75rem .9rem;color:#f8fafc;border:1px solid rgba(255,255,255,.08);box-shadow:0 2px 10px rgba(0,0,0,.35)}
.g7top{display:flex;justify-content:space-between;font-size:.72rem;opacity:.8;letter-spacing:.03em;text-transform:uppercase}
.g7row{display:flex;align-items:center;justify-content:space-between;margin:.35rem 0 .45rem}
.g7team{font-size:1.55rem;font-weight:800;line-height:1.05;text-shadow:0 1px 3px rgba(0,0,0,.6)}
.g7team small{display:block;font-size:.95rem;font-weight:700;opacity:.92}
.g7team.r{text-align:right}
.g7at{opacity:.55;font-weight:700}
.g7bar{display:flex;height:7px;border-radius:5px;overflow:hidden;background:#1e293b}
.g7bar i{display:block;height:100%}
.g7sub{font-size:.78rem;opacity:.85;margin-top:.45rem}
.g7tag{display:inline-block;margin-top:.5rem;padding:.12rem .55rem;border-radius:999px;background:rgba(250,204,21,.16);color:#fde68a;font-size:.72rem;font-weight:600;border:1px solid rgba(250,204,21,.35)}
.g7hero{padding:1rem 1.1rem}
.g7hero .g7team{font-size:2.3rem}
@media (max-width:640px){.g7grid{grid-template-columns:1fr}.g7hero .g7team{font-size:1.9rem}}
</style>
"""


# =====================================================================
# V8: REST, BYE WEEKS AND TRAVEL (learned from past games)
# =====================================================================
TEAM_XY = {"ARI": (33.53, -112.26), "ATL": (33.76, -84.40), "BAL": (39.28, -76.62), "BUF": (42.77, -78.79), "CAR": (35.23, -80.85), "CHI": (41.86, -87.62), "CIN": (39.10, -84.52),
           "CLE": (41.51, -81.70), "DAL": (32.75, -97.09), "DEN": (39.74, -105.02), "DET": (42.34, -83.05), "GB": (44.50, -88.06), "HOU": (29.68, -95.41), "IND": (39.76, -86.16),
           "JAX": (30.32, -81.64), "KC": (39.05, -94.48), "LA": (33.95, -118.34), "LAC": (33.95, -118.34), "LV": (36.09, -115.18), "MIA": (25.96, -80.24), "MIN": (44.97, -93.26),
           "NE": (42.09, -71.26), "NO": (29.95, -90.08), "NYG": (40.81, -74.07), "NYJ": (40.81, -74.07), "PHI": (39.90, -75.17), "PIT": (40.45, -80.02), "SEA": (47.60, -122.33),
           "SF": (37.40, -121.97), "TB": (27.98, -82.50), "TEN": (36.17, -86.77), "WAS": (38.91, -76.86)}


def trip_miles(away, home):
    a, h = TEAM_XY.get(away), TEAM_XY.get(home)
    if not a or not h:
        return 0.0
    la1, lo1, la2, lo2 = map(math.radians, (a[0], a[1], h[0], h[1]))
    d = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 3959.0 * 2 * math.asin(math.sqrt(d))


def trip_tz_east(away, home):
    """Time zones the visiting team crosses going east (0 if it travels west or stays level)."""
    a, h = TEAM_XY.get(away), TEAM_XY.get(home)
    if not a or not h:
        return 0.0
    return float(min(max((h[1] - a[1]) / 15.0, 0.0), 3.0))


def _wols(X, y, w):
    Xw, yw = X * np.sqrt(w)[:, None], y * np.sqrt(w)
    b = np.linalg.lstsq(Xw, yw, rcond=None)[0]
    e = yw - Xw @ b
    s2 = float(e @ e) / max(len(y) - X.shape[1], 1)
    se = np.sqrt(np.diag(s2 * np.linalg.pinv(Xw.T @ Xw)))
    return b, se


@st.cache_data(show_spinner=False)
def situ_fit(_sched, _R, version, decay, alpha):
    """Measures from past games how much a bye week, a short week, travel distance and time zones moved the final margin beyond what the team ratings predict."""
    p = _sched.dropna(subset=["home_score", "away_score"]).copy()
    p = p[p["location"].astype(str).str.lower() != "neutral"]
    p = p[p["home_team"].isin(_R["off"]) & p["away_team"].isin(_R["off"]) & p["home_rest"].notna() & p["away_rest"].notna()]
    out = {"coef": 0.0, "n": int(len(p)), "rows": [], "applied": 0.0}
    if len(p) < 400:
        return out
    ha = _R["home_adv"]
    mu_h = _R["league_avg"] + p["home_team"].map(_R["off"]) + p["away_team"].map(_R["dfn"]) + ha
    mu_a = _R["league_avg"] + p["away_team"].map(_R["off"]) + p["home_team"].map(_R["dfn"]) - ha
    y = ((p["home_score"] - p["away_score"]) - (mu_h - mu_a)).values.astype(float)
    hr, ar = p["home_rest"].astype(float).values, p["away_rest"].astype(float).values
    w = decay ** (int(p["season"].max()) - p["season"].values)
    feats = {
        "Bye week (home off a bye minus away off a bye)": ((hr >= 10).astype(float) - (ar >= 10).astype(float)),
        "Short week (home on short rest minus away)": ((hr <= 5).astype(float) - (ar <= 5).astype(float)),
        "Visitor's trip, per 1,000 miles": np.array([trip_miles(a_, h_) for a_, h_ in zip(p["away_team"], p["home_team"])]) / 1000.0,
        "Visitor flies east, per time zone": np.array([trip_tz_east(a_, h_) for a_, h_ in zip(p["away_team"], p["home_team"])]),
    }
    rows = []
    for name, x in feats.items():
        X = np.column_stack([np.ones(len(x)), x])
        b, se = _wols(X, y, w)
        rows.append({"Factor": name, "Points for the home side": float(b[1]), "Std. error": float(se[1]), "Games with it": int((x != 0).sum())})
    # the amount applied comes from season-by-season estimates of the bye effect (completed seasons only), damped
    xb = feats["Bye week (home off a bye minus away off a bye)"]
    per = []
    seas = p["season"].values
    for s_ in sorted(set(seas)):
        m_ = seas == s_
        if m_.sum() >= 200 and (xb[m_] != 0).sum() >= 40 and s_ < int(p["season"].max()):
            per.append(float(xb[m_] @ y[m_]) / float(xb[m_] @ xb[m_]))
    k = float(np.mean(per)) if per else 0.0
    t = (k / (np.std(per, ddof=1) / math.sqrt(len(per)))) if len(per) >= 4 and np.std(per, ddof=1) > 0 else 0.0
    use = max(0.0, min(1.5, 0.8 * k)) if t > 1.5 else 0.0
    rows[0]["Typical season"] = k
    for r_ in rows[1:]:
        r_["Typical season"] = None
    k = rows[0]["Points for the home side"]
    out.update({"coef": float(k), "applied": float(use), "rows": rows})
    return out


def situ_adj(situ, row, home, away, neutral):
    """Points to move each team's expected score (home +, away -) plus plain-English notes."""
    adj, notes = {}, []
    if situ is None:
        return adj, notes
    hr = ar = None
    if row is not None:
        try:
            hr, ar = float(row["home_rest"]), float(row["away_rest"])
        except Exception:
            hr = ar = None
    m = 0.0
    if hr is not None and not (math.isnan(hr) or math.isnan(ar)):
        hb, ab = hr >= 10, ar >= 10
        if hb:
            notes.append(f"{home} off a bye")
        if ab:
            notes.append(f"{away} off a bye")
        for t, r_ in ((home, hr), (away, ar)):
            if r_ <= 5:
                notes.append(f"{t} on a short week ({int(r_)} days)")
        m = situ.get("applied", 0.0) * (float(hb) - float(ab)) if situ.get("apply", True) else 0.0
        if m:
            adj = {home: m / 2.0, away: -m / 2.0}
            notes[0:0] = []
    if not neutral:
        mi, tz = trip_miles(away, home), trip_tz_east(away, home)
        if mi >= 1500 or tz >= 2:
            notes.append(f"{away} travels {mi:,.0f} miles" + (f", {tz:.0f} time zones east" if tz >= 2 else ""))
    return adj, notes


# =====================================================================
# V8: PICKS OF THE WEEK, STORAGE, BEAT THE BOT PICK'EM
# =====================================================================
import base64 as _b64
from datetime import datetime as _dt, timezone as _tz


def weekly_picks(sdf):
    """Lock, Upset alert and Coin flip for a simulated week."""
    if sdf is None or len(sdf) == 0:
        return {}
    d = sdf.copy()
    d["_side"] = np.where(d["_p_home"] >= 0.5, d["_home"], d["_away"])
    d["_conf"] = np.maximum(d["_p_home"], 1 - d["_p_home"])
    out = {}
    lk = d.sort_values("_conf", ascending=False).iloc[0]
    out["lock"] = lk
    cf = d.assign(_gap=(d["_p_home"] - 0.5).abs()).sort_values("_gap").iloc[0]
    out["coin"] = cf
    ups = d[d["_mkt_p"].notna()].copy()
    if len(ups):
        mk_side = np.where(ups["_p_home"] >= 0.5, ups["_mkt_p"], 1 - ups["_mkt_p"])
        ups["_edge"] = np.where(ups["_p_home"] >= 0.5, ups["_p_home"], 1 - ups["_p_home"]) - mk_side
        ups = ups[mk_side < 0.5].sort_values("_edge", ascending=False)
        if len(ups):
            out["upset"] = ups.iloc[0]
    return out


def pick_card_html(kind, r):
    side = r["_side"] if "_side" in r.index else (r["_home"] if r["_p_home"] >= 0.5 else r["_away"])
    p_side = r["_p_home"] if side == r["_home"] else 1 - r["_p_home"]
    title = {"lock": "LOCK OF THE WEEK", "upset": "UPSET ALERT", "coin": "COIN FLIP"}[kind]
    icon = {"lock": "&#128274;", "upset": "&#9888;&#65039;", "coin": "&#129689;"}[kind]
    why = {"lock": f"The model's most confident pick: {p_side * 100:.0f}% to win.",
           "upset": f"The market has {side} as the underdog ({(1 - r['_mkt_p'] if side == r['_away'] else r['_mkt_p']) * 100:.0f}%), but the model gives {side} {p_side * 100:.0f}%.",
           "coin": f"As close as it gets: {r['_home']} {r['_p_home'] * 100:.0f}% / {r['_away']} {(1 - r['_p_home']) * 100:.0f}%."}[kind]
    col = card_color(side)
    return (f'<div class="g7card" style="background:linear-gradient(120deg,{col}d9 0%,#0f172a 70%)"><div class="g7top"><span>{icon} {title}</span><span>{r["Date"]}</span></div>'
            f'<div class="g7row"><div class="g7team">{side}<small>{r["_away"]} @ {r["_home"]}</small></div></div><div class="g7sub">{why}</div></div>')


# ---- storage: a data branch on GitHub when a token is set, otherwise a local file ----------------
PICKEM_FILE = "nfl_pickem.csv"
PICKEM_COLS = ["saved_at", "season", "week", "player", "home", "away", "pick"]
GH_BRANCH = "pickem-data"


def _secret(name, default=None):
    try:
        v = st.secrets.get(name, default)
        return v if v not in ("", None) else default
    except Exception:
        return default


def _gh_cfg():
    tok, repo = _secret("GH_TOKEN"), _secret("GH_REPO")
    return (str(tok), str(repo)) if tok and repo else None


def _gh(method, url, **kw):
    import requests
    tok, repo = _gh_cfg()
    return requests.request(method, "https://api.github.com" + url.replace("{repo}", repo), headers={"Authorization": f"Bearer {tok}", "Accept": "application/vnd.github+json"}, timeout=20, **kw)


def _gh_ensure_branch():
    r = _gh("GET", f"/repos/{{repo}}/git/ref/heads/{GH_BRANCH}")
    if r.status_code == 200:
        return True
    info = _gh("GET", "/repos/{repo}")
    if info.status_code != 200:
        return False
    base = info.json().get("default_branch", "main")
    sha = _gh("GET", f"/repos/{{repo}}/git/ref/heads/{base}").json().get("object", {}).get("sha")
    if not sha:
        return False
    return _gh("POST", "/repos/{repo}/git/refs", json={"ref": f"refs/heads/{GH_BRANCH}", "sha": sha}).status_code in (200, 201)


def _gh_read(name):
    r = _gh("GET", f"/repos/{{repo}}/contents/{name}?ref={GH_BRANCH}")
    if r.status_code == 404:
        return None, None
    r.raise_for_status()
    j = r.json()
    return _b64.b64decode(j["content"]).decode("utf-8"), j["sha"]


def _gh_write(name, text, sha, msg):
    body = {"message": msg, "content": _b64.b64encode(text.encode("utf-8")).decode("ascii"), "branch": GH_BRANCH}
    if sha:
        body["sha"] = sha
    return _gh("PUT", f"/repos/{{repo}}/contents/{name}", json=body)


def _local_path(name):
    try:
        base = os.path.dirname(os.path.abspath(__file__))
    except Exception:
        base = os.getcwd()
    return os.path.join(base, name)


def _parse_csv(text, cols):
    import io
    try:
        df = pd.read_csv(io.StringIO(text)) if text and text.strip() else pd.DataFrame(columns=cols)
    except Exception:
        df = pd.DataFrame(columns=cols)
    for c in cols:
        if c not in df.columns:
            df[c] = None
    if "id" in df.columns:
        df["id"] = df["id"].astype(str)
    return df[cols]


@st.cache_data(ttl=20, show_spinner=False)
def store_read(name, cols, mode):
    cols = list(cols)
    if mode == "github":
        try:
            text, _ = _gh_read(name)
            return _parse_csv(text, cols)
        except Exception:
            pass
    p = _local_path(name)
    if os.path.exists(p):
        try:
            return _parse_csv(open(p, encoding="utf-8").read(), cols)
        except Exception:
            pass
    return pd.DataFrame(columns=cols)


def store_mode():
    return "github" if _gh_cfg() else "local"


def store_append(name, cols, new, key_cols, msg="update"):
    """Adds rows (newer rows replace older ones with the same key). Returns (ok, where)."""
    cols = list(cols)
    if len(new) == 0:
        return True, store_mode()
    if _gh_cfg():
        try:
            if _gh_ensure_branch():
                for _ in range(4):
                    text, sha = _gh_read(name)
                    cur = _parse_csv(text, cols)
                    allp = pd.concat([cur, new[cols]], ignore_index=True).drop_duplicates(key_cols, keep="last")
                    r = _gh_write(name, allp.to_csv(index=False), sha, msg)
                    if r.status_code in (200, 201):
                        store_read.clear()
                        return True, "github"
                    if r.status_code not in (409, 422):
                        break
        except Exception:
            pass
    cur = store_read(name, tuple(cols), "local")
    allp = pd.concat([cur, new[cols]], ignore_index=True).drop_duplicates(key_cols, keep="last")
    try:
        allp.to_csv(_local_path(name), index=False)
        store_read.clear()
        return True, "local"
    except Exception:
        return False, "none"


def _store_modify(name, cols, fn, msg="update"):
    """Reads the stored file, lets fn change it, writes it back (GitHub when a token is set, otherwise the local file). Returns True when it saved."""
    cols = list(cols)
    if _gh_cfg():
        try:
            if _gh_ensure_branch():
                for _ in range(4):
                    text, sha = _gh_read(name)
                    new = fn(_parse_csv(text, cols))[cols]
                    r = _gh_write(name, new.to_csv(index=False), sha, msg)
                    if r.status_code in (200, 201):
                        store_read.clear()
                        return True
                    if r.status_code not in (409, 422):
                        break
        except Exception:
            pass
        return False
    try:
        new = fn(store_read(name, tuple(cols), "local"))[cols]
        new.to_csv(_local_path(name), index=False)
        store_read.clear()
        return True
    except Exception:
        return False


ON_CLOUD = os.path.isdir("/mount/src")      # Streamlit Community Cloud mounts the repo here


def storage_note(what):
    """One line (or a warning) saying where bets or picks are kept."""
    if _gh_cfg():
        st.caption(f"✅ Your {what} are saved to your GitHub data branch, so they stay after the app restarts and show up on your phone and your PC.")
    elif ON_CLOUD:
        st.warning(f"Your {what} are NOT being saved permanently yet. Right now they sit in a temporary file on the server that is erased when the app restarts, and your phone and PC can't see each other's. "
                   "Fix: add GH_TOKEN and GH_REPO in the app's Secrets (steps are at the top of the Setup tab).")
    else:
        st.caption(f"Your {what} are saved in a file next to the app on this computer. To keep them on Streamlit Cloud and share them between devices, add GH_TOKEN and GH_REPO in the app's Secrets (see the Setup tab).")


def kickoff_utc(row):
    """Kickoff time from the schedule (gameday + Eastern gametime)."""
    try:
        from zoneinfo import ZoneInfo
        d = pd.Timestamp(row["gameday"]).date()
        hh, mm = str(row.get("gametime", "13:00") or "13:00").split(":")[:2]
        loc = _dt(d.year, d.month, d.day, int(hh), int(mm), tzinfo=ZoneInfo("America/New_York"))
        return loc.astimezone(_tz.utc)
    except Exception:
        return None


def is_locked(row, now=None):
    k = kickoff_utc(row)
    now = now or _dt.now(_tz.utc)
    return bool(k is not None and now >= k)


def pickem_score(picks, bot, sched, season):
    """Leaderboard rows and per-player detail from graded games.
    picks: friends' picks (PICKEM_COLS); bot: DataFrame with season, week, home, away, pick for the Bot."""
    s = sched[(sched["season"] == season) & sched["home_score"].notna()][["season", "week", "gameday", "home_team", "away_team", "home_score", "away_score"]].rename(columns={"home_team": "home", "away_team": "away"})
    s = s[s["home_score"] != s["away_score"]].copy()
    s["winner"] = np.where(s["home_score"] > s["away_score"], s["home"], s["away"])
    pk = picks[picks["season"] == season].merge(s, on=["season", "week", "home", "away"], how="inner")
    pk["ok"] = pk["pick"] == pk["winner"]
    bt = bot.rename(columns={"pick": "bot"})[["season", "week", "home", "away", "bot"]] if len(bot) else pd.DataFrame(columns=["season", "week", "home", "away", "bot"])
    pk = pk.merge(bt, on=["season", "week", "home", "away"], how="left")
    pk["bot_ok"] = pk["bot"] == pk["winner"]
    bs = s.merge(bt, on=["season", "week", "home", "away"], how="inner")
    bs["ok"] = bs["bot"] == bs["winner"]
    rows, badges = [], {}
    for name, g in pk.sort_values("gameday").groupby("player"):
        ok = g["ok"].tolist()
        cur = 0
        for v in reversed(ok):
            if v:
                cur += 1
            else:
                break
        best = run = 0
        for v in ok:
            run = run + 1 if v else 0
            best = max(best, run)
        gb = g[g["bot"].notna()]
        net = int(((gb["ok"]) & (~gb["bot_ok"])).sum() - ((~gb["ok"]) & (gb["bot_ok"])).sum())
        bd = []
        wk = g.groupby("week").agg(n=("ok", "size"), c=("ok", "sum"))
        if (wk["n"] >= 4).any() and ((wk["c"] == wk["n"]) & (wk["n"] >= 4)).any():
            bd.append("Perfect week")
        wb = gb.groupby("week").agg(n=("ok", "size"), c=("ok", "sum"), b=("bot_ok", "sum"))
        if ((wb["n"] >= 4) & (wb["c"] > wb["b"])).any():
            bd.append("Bot slayer")
        if best >= 5:
            bd.append("Hot streak")
        if int(((gb["ok"]) & (gb["bot"] != gb["pick"]) & (~gb["bot_ok"])).sum()) >= 3:
            bd.append("Rebel (right against the Bot 3+ times)")
        badges[name] = bd
        rows.append({"Player": name, "Right": int(sum(ok)), "Picks": len(ok), "Win %": 100.0 * sum(ok) / len(ok), "Streak": cur, "Best streak": best, "Vs the Bot": net, "Badges": ", ".join(bd)})
    lb = pd.DataFrame(rows)
    if len(lb):
        lb = lb.sort_values(["Win %", "Picks"], ascending=False).reset_index(drop=True)
        lb.insert(0, "Rank", range(1, len(lb) + 1))
    brow = {"Right": int(bs["ok"].sum()), "Picks": int(len(bs))}
    return lb, brow, pk


CONFETTI_HTML = """
<canvas id="c" style="width:100%;height:150px;display:block"></canvas>
<script>
const c=document.getElementById('c'),x=c.getContext('2d');const W=c.width=c.clientWidth*2,H=c.height=300;
const cols=['#22c55e','#facc15','#38bdf8','#f472b6','#fb923c','#a78bfa'];
const P=[...Array(140)].map(()=>({x:Math.random()*W,y:-Math.random()*H,r:4+Math.random()*7,vx:(Math.random()-.5)*3,vy:2+Math.random()*4,c:cols[(Math.random()*cols.length)|0],a:Math.random()*6}));
let t=0;(function f(){x.clearRect(0,0,W,H);P.forEach(p=>{p.x+=p.vx;p.y+=p.vy;p.a+=.15;x.save();x.translate(p.x,p.y);x.rotate(p.a);x.fillStyle=p.c;x.fillRect(-p.r/2,-p.r/4,p.r,p.r/2);x.restore();});if(++t<170)requestAnimationFrame(f);else x.clearRect(0,0,W,H);})();
</script>
"""


# =====================================================================
# V8: COMMENTARY, PLAYERS OF THE GAME, RIVALRIES, ODDS RACE
# =====================================================================
def _ln(n):
    return str(n).split(" ")[-1] if n else "the offense"


def commentary_lines(plays, home, away, only_key=True):
    out = []
    for i, p in enumerate(plays):
        ty = p.get("type")
        if only_key and not (p.get("key") or p.get("td") or ty in ("fg", "int", "fum", "sack")):
            continue
        per, clk = p.get("per", ""), int(p.get("clock", 0) or 0)
        head = f"**{per} {clk // 60}:{clk % 60:02d}** &middot; {p.get('team', '')} &middot; {p.get('at', '')}"
        who, tgt, yds = _ln(p.get("who")), _ln(p.get("tgt")), int(p.get("yds", 0) or 0)
        v = i % 3
        if ty == "pass":
            if p.get("td"):
                line = [f"{who} finds {tgt} in the end zone for {yds}! Touchdown, {p['team']}!", f"{tgt} hauls it in and scores! {yds} yards from {who}.", f"{who} to {tgt}, {yds} yards, and that's six!"][v]
            elif p.get("first"):
                line = [f"{who} to {tgt} for {yds}, moving the chains.", f"{tgt} makes the catch for {yds} and it's a first down.", f"Good protection, {who} hits {tgt} for {yds} and a fresh set of downs."][v]
            else:
                line = [f"{who} completes it to {tgt} for {yds}.", f"{tgt} makes the grab, {yds} yards.", f"Short of the sticks: {who} to {tgt}, {yds}."][v]
        elif ty == "run":
            if p.get("td"):
                line = [f"{who} punches it in! Touchdown, {p['team']}!", f"{who} finds the end zone from {abs(yds)} out!", f"{who} bursts through for the score!"][v]
            elif yds >= 15:
                line = [f"{who} breaks free for {yds} yards!", f"Huge hole and {who} is off for {yds}!", f"{who} rips off a {yds}-yard run."][v]
            elif p.get("first"):
                line = f"{who} gets the first down with a {yds}-yard carry."
            else:
                line = [f"{who} takes it for {yds}.", f"{who} up the middle, {yds} yards.", f"{who} cuts outside for {yds}."][v]
        elif ty == "inc":
            line = [f"{who}'s pass for {tgt} falls incomplete.", f"{who} looks for {tgt} but can't connect.", f"Incomplete. {who} and {tgt} just miss."][v]
        elif ty == "sack":
            line = [f"{who} is sacked for a loss of {abs(yds)}!", f"The pocket collapses and {who} goes down.", f"Sack! {who} is buried for -{abs(yds)}."][v]
        elif ty == "int":
            line = [f"INTERCEPTED! {who}'s pass is picked off.", f"{who} throws it right to the defense, a turnover!", f"Trouble for {p['team']}: {who} is intercepted."][v]
        elif ty == "fum":
            line = f"FUMBLE! The ball is loose and {p.get('text', '').split('recovered by')[-1].strip() or 'the defense'} comes up with it."
        elif ty in ("fg", "xp"):
            line = p.get("text", "Kick attempt.")
        elif ty == "punt":
            line = f"{p['team']} punts, {yds} yards."
        else:
            line = p.get("text", "")
        if p.get("hs") is not None:
            line += f" ({away} {p['as']}, {home} {p['hs']})"
        out.append(head + "  \n" + line)
    return out


def three_stars(box, home, away):
    sc = {}
    for t in (home, away):
        for n, a in box[t]["pass"].items():
            d = sc.setdefault((n, t), {"s": 0.0, "bits": []})
            d["s"] += a[2] / 25.0 + 4 * a[3] - 2 * a[4]
            if a[1]:
                d["bits"].append(f"{a[0]}/{a[1]}, {a[2]} pass yds" + (f", {a[3]} TD" if a[3] else "") + (f", {a[4]} INT" if a[4] else ""))
        for n, r in box[t]["rush"].items():
            d = sc.setdefault((n, t), {"s": 0.0, "bits": []})
            d["s"] += r[1] / 10.0 + 6 * r[2]
            d["bits"].append(f"{r[0]} car, {r[1]} rush yds" + (f", {r[2]} TD" if r[2] else ""))
        for n, e in box[t]["rec"].items():
            if not n:
                continue
            d = sc.setdefault((n, t), {"s": 0.0, "bits": []})
            d["s"] += e[2] / 10.0 + 6 * e[3] + 0.5 * e[1]
            d["bits"].append(f"{e[1]} rec, {e[2]} yds" + (f", {e[3]} TD" if e[3] else ""))
    top = sorted(sc.items(), key=lambda kv: -kv[1]["s"])[:3]
    return [{"name": n, "team": t, "line": " | ".join(v["bits"]), "score": v["s"]} for (n, t), v in top]


def stars_html(stars):
    meds = ["#facc15", "#cbd5e1", "#f59e0b"]
    cards = "".join(f'<div class="g7card" style="background:linear-gradient(120deg,{card_color(s["team"])}d9 0%,#0f172a 75%)"><div class="g7top"><span style="color:{meds[i]}">&#9733; STAR {i + 1}</span><span>{s["team"]}</span></div>'
                    f'<div class="g7row"><div class="g7team" style="font-size:1.25rem">{s["name"]}</div></div><div class="g7sub">{s["line"]}</div></div>' for i, s in enumerate(stars))
    return '<div class="g7grid">' + cards + '</div>'


# ---- rivalries -------------------------------------------------------------------------------
def series_games(sched, a, b):
    s = sched.dropna(subset=["home_score", "away_score"])
    g = s[((s["home_team"] == a) & (s["away_team"] == b)) | ((s["home_team"] == b) & (s["away_team"] == a))].sort_values(["season", "week"]).copy()
    g["a_pts"] = np.where(g["home_team"] == a, g["home_score"], g["away_score"])
    g["b_pts"] = np.where(g["home_team"] == a, g["away_score"], g["home_score"])
    g["a_margin"] = g["a_pts"] - g["b_pts"]
    return g


def series_summary(g):
    if g.empty:
        return None
    aw, bw = int((g["a_margin"] > 0).sum()), int((g["a_margin"] < 0).sum())
    return {"games": len(g), "a_w": aw, "b_w": bw, "t": len(g) - aw - bw, "avg_margin": float(g["a_margin"].mean()), "avg_total": float((g["a_pts"] + g["b_pts"]).mean()),
            "close": int((g["a_margin"].abs() <= 7).sum())}


def division_rivalry_table(sched):
    rows = []
    for conf_div in sorted(set(TEAM_DIV.values())):
        ts = sorted(t for t, d in TEAM_DIV.items() if d == conf_div)
        for i in range(len(ts)):
            for j in range(i + 1, len(ts)):
                g = series_games(sched, ts[i], ts[j])
                sm = series_summary(g)
                if sm:
                    rows.append({"Division": conf_div, "Matchup": f"{ts[i]} vs {ts[j]}", "Games": sm["games"], "Record": f"{ts[i]} {sm['a_w']}-{sm['b_w']}" + (f"-{sm['t']}" if sm["t"] else ""),
                                 "Avg margin (first team)": sm["avg_margin"], "Avg total": sm["avg_total"], "Decided by 7 or less %": 100.0 * sm["close"] / sm["games"]})
    return pd.DataFrame(rows)


# ---- odds race ------------------------------------------------------------------------------
@st.cache_data(show_spinner="Rebuilding the odds after each week...")
def retro_odds(_sched, season, decay, alpha, sims, last_week, version):
    """Title odds as they stood after each completed week, using only the games played up to then."""
    out = []
    for w in range(1, int(last_week) + 1):
        m = _sched.copy()
        mask = (m["season"] == season) & (m["week"] > w)
        m.loc[mask, ["home_score", "away_score"]] = np.nan
        ver = int(900000 + season * 100 + w)
        Rw = fit_ratings(m, decay, alpha, ver)
        ss = sim_season(Rw, m, season, sims, 11, ver, decay, alpha)
        st_ = ss["stat"]
        for i, t in enumerate(ss["teams"]):
            out.append({"week": w, "team": t, "Make the playoffs": float(st_["playoffs"][i]) * 100, "Win the division": float(st_["division"][i]) * 100,
                        "Get the #1 seed": float(st_["seed1"][i]) * 100, "Reach the Super Bowl": float(st_["super_bowl"][i]) * 100, "Win the Super Bowl": float(st_["champion"][i]) * 100,
                        "Projected wins": float(ss["exp_wins"][i])})
    return pd.DataFrame(out)


RACE_HTML = r"""
<style>
*{box-sizing:border-box}body{margin:0;font-family:system-ui,'Segoe UI',Arial,sans-serif;color:#e8eaed;background:transparent}
#w{background:#0f172a;border-radius:12px;padding:12px 12px 8px}
#t{display:flex;justify-content:space-between;align-items:baseline;gap:8px;margin-bottom:6px}
#ttl{font-weight:700;font-size:15px}#wk{font-size:26px;font-weight:800;color:#facc15;font-variant-numeric:tabular-nums;white-space:nowrap}@media(max-width:520px){#ttl{font-size:12px}#wk{font-size:17px}}
#bars{position:relative}
.b{position:absolute;left:0;right:0;height:26px;transition:top .55s ease}
.b i{position:absolute;left:44px;top:2px;height:22px;border-radius:5px;transition:width .55s ease;min-width:2px}
.b em{position:absolute;left:0;top:4px;width:40px;font-style:normal;font-weight:700;font-size:13px}
.b s{position:absolute;top:4px;text-decoration:none;font-size:12px;font-weight:700;transition:left .55s ease;white-space:nowrap}
#c{display:flex;gap:8px;align-items:center;margin-top:8px}
button{background:#1e293b;color:#fff;border:1px solid #334155;border-radius:8px;padding:6px 12px;font-size:14px;cursor:pointer}
input[type=range]{flex:1}
</style>
<div id="w"><div id="t"><div id="ttl"></div><div id="wk"></div></div><div id="bars"></div>
<div id="c"><button id="pl">Play</button><input id="sl" type="range" min="0" value="0"><span id="lb" style="font-size:12px;color:#94a3b8;min-width:70px;text-align:right"></span></div></div>
<script>
const D=__DATA__;const N=D.top, RH=30;
const bars=document.getElementById('bars');bars.style.height=(N*RH+4)+'px';
document.getElementById('ttl').textContent=D.title;
const els={};D.teams.forEach(t=>{const d=document.createElement('div');d.className='b';d.innerHTML='<em>'+t+'</em><i style="background:'+D.col[t]+'"></i><s></s>';bars.appendChild(d);els[t]=d;});
const sl=document.getElementById('sl');sl.max=D.frames.length-1;sl.value=sl.max;
let timer=null;
function draw(k){const f=D.frames[k];document.getElementById('wk').textContent='After week '+f.w;document.getElementById('lb').textContent='Week '+f.w;
  const order=D.teams.slice().sort((a,b)=>f.v[b]-f.v[a]);const mx=Math.max(1,D.max);const W=bars.clientWidth-44-70;
  D.teams.forEach(t=>{const r=order.indexOf(t),e=els[t];e.style.top=(r*RH)+'px';e.style.opacity=r<N?1:0;e.style.pointerEvents='none';const w=Math.max(2,(f.v[t]/mx)*W);e.children[1].style.width=w+'px';
    const s=e.children[2];s.textContent=f.v[t].toFixed(1)+'%';s.style.left=(44+w+6)+'px';s.style.color='#e8eaed';});}
sl.oninput=()=>{stop();draw(+sl.value)};
function stop(){if(timer){clearInterval(timer);timer=null;document.getElementById('pl').textContent='Play'}}
document.getElementById('pl').onclick=()=>{if(timer){stop();return}if(+sl.value>=+sl.max)sl.value=0;document.getElementById('pl').textContent='Pause';draw(+sl.value);
  timer=setInterval(()=>{if(+sl.value>=+sl.max){stop();return}sl.value=+sl.value+1;draw(+sl.value)},900)};
draw(+sl.value);
</script>
"""


def race_html(df, metric, conf, title):
    sub = df
    if conf in ("AFC", "NFC"):
        sub = df[df["team"].isin(CONFS[conf])]
    weeks = sorted(sub["week"].unique())
    teams = sorted(sub["team"].unique())
    last = sub[sub["week"] == weeks[-1]].sort_values(metric, ascending=False)
    keep = list(last["team"].head(14))
    # include anyone who led at some point
    for w in weeks:
        top = sub[sub["week"] == w].sort_values(metric, ascending=False).head(6)["team"]
        keep += [t for t in top if t not in keep]
    keep = keep[:18]
    frames = [{"w": int(w), "v": {t: round(float(sub[(sub["week"] == w) & (sub["team"] == t)][metric].iloc[0]), 2) for t in keep}} for w in weeks]
    mx = max(max(f["v"].values()) for f in frames)
    data = {"title": title, "top": min(10, len(keep)), "teams": keep, "col": {t: card_color(t) for t in keep}, "frames": frames, "max": mx}
    return RACE_HTML.replace("__DATA__", json.dumps(data))


def jersey_numbers(ros, teams):
    """{player name: jersey number} for the two teams, from the latest weekly roster."""
    try:
        d = ros[ros["team"].isin(teams)].dropna(subset=["jersey_number"])
        d = d[d["week"] == d.groupby("team")["week"].transform("max")]
        return {str(r["full_name"]): int(float(r["jersey_number"])) for r in d.to_dict("records") if str(r["jersey_number"]).replace(".0", "").isdigit()}
    except Exception:
        return {}


HIST_FILE = "nfl_odds_history.csv"
HIST_COLS = ["date", "week", "team", "proj_wins", "playoffs", "division", "seed1", "super_bowl"]


def load_odds_history():
    p = _local_path(HIST_FILE)
    if not os.path.exists(p):
        return None
    try:
        d = pd.read_csv(p)
        return d if len(d) else None
    except Exception:
        return None


# ---- GAME RECAPS (v10) -----------------------------------------------------------------------------
import html as _html
import re as _re2

WEEK_NAMES = {19: "Wild Card", 20: "Divisional round", 21: "Conference championships", 22: "Super Bowl"}
RECAP_PBP_COLS = ["game_id", "qtr", "time", "posteam", "defteam", "play_type", "yards_gained", "desc", "wpa", "home_wp", "home_wp_post", "total_home_score", "total_away_score",
                  "interception", "fumble_lost", "third_down_converted", "third_down_failed", "first_down", "sack", "penalty", "penalty_yards", "penalty_team", "pass_attempt",
                  "complete_pass", "rush_attempt", "passing_yards", "rushing_yards", "receiving_yards", "pass_touchdown", "rush_touchdown", "passer_player_id", "passer_player_name",
                  "rusher_player_id", "rusher_player_name", "receiver_player_id", "receiver_player_name", "play_deleted"]


def week_label(w):
    w = int(w)
    return WEEK_NAMES.get(w, f"Week {w}")


@st.cache_data(ttl=900, show_spinner="Loading play-by-play for the recaps...")
def load_recap_pbp(season, n_final):
    try:
        raw = nfl.load_pbp([int(season)])
        df = raw.select([c for c in RECAP_PBP_COLS if c in raw.columns]).to_pandas()
    except Exception:
        return None
    for c in ("posteam", "defteam", "penalty_team"):
        if c in df.columns:
            df[c] = df[c].replace(FIX)
    if "play_deleted" in df.columns:
        df = df[pd.to_numeric(df["play_deleted"], errors="coerce").fillna(0) == 0]
    return df


@st.cache_data(show_spinner=False)
def recap_names(_pl, n):
    try:
        d = _pl[["player_id", "pname"]].dropna().drop_duplicates("player_id", keep="last")
        return dict(zip(d["player_id"], d["pname"]))
    except Exception:
        return {}


def _clean_desc(d):
    d = str(d or "")
    d = _re2.sub(r"\([^)]*\)", "", d)                  # clock, formation and other parentheses
    d = _re2.sub(r"\b([A-Z]{2,3})-\d{1,2}-(?=[A-Z]\.)", r"\1 ", d)
    d = _re2.sub(r"\b\d{1,2}-(?=[A-Z][A-Za-z]*\.)", "", d)      # jersey numbers
    d = _re2.sub(r"\s+", " ", d)
    d = _re2.sub(r"\s+([.,;])", r"\1", d).strip()
    return d if len(d) <= 150 else d[:147].rstrip() + "..."


def _n(x):
    try:
        v = float(x)
        return 0.0 if math.isnan(v) else v
    except (TypeError, ValueError):
        return 0.0


def _team_stats(pg, t):
    mine = pg[pg["posteam"] == t]
    o = mine[mine["play_type"].isin(["pass", "run"])]
    ru, pa = o[o["play_type"] == "run"], o[o["play_type"] == "pass"]
    ry, py = _n(ru["yards_gained"].sum()), _n(pa["yards_gained"].sum())
    pen = pg[(pg["penalty"] == 1) & (pg["penalty_team"] == t)] if "penalty_team" in pg.columns else pg.iloc[0:0]
    return {"yards": ry + py, "rush": ry, "pass": py, "plays": int(len(o)), "giveaways": int(_n(o["interception"].sum()) + _n(o["fumble_lost"].sum())),
            "third": (int(_n(mine["third_down_converted"].sum())), int(_n(mine["third_down_converted"].sum()) + _n(mine["third_down_failed"].sum()))),
            "sacks": int(_n(o["sack"].sum())), "first": int(_n(mine["first_down"].sum())), "pen": (int(len(pen)), int(_n(pen["penalty_yards"].sum())))}


def _stars_pbp(pg, names, teams):
    sc = {}

    def add(pid, pname, team, pts, bit):
        d = sc.setdefault(pid, {"name": names.get(pid) or pname or "?", "team": team, "s": 0.0, "bits": {}})
        d["s"] += pts
        d["bits"].update(bit)
    pa = pg[pg["play_type"] == "pass"]
    for pid, g in pa.groupby("passer_player_id"):
        att, comp, yds = _n(g["pass_attempt"].sum()), _n(g["complete_pass"].sum()), _n(g["passing_yards"].sum())
        td, it = _n(g["pass_touchdown"].sum()), _n(g["interception"].sum())
        add(pid, g["passer_player_name"].iloc[0], g["posteam"].iloc[0], yds / 25.0 + 4 * td - 2 * it,
            {"pass": f"{int(comp)}/{int(att)}, {int(yds)} pass yds" + (f", {int(td)} TD" if td else "") + (f", {int(it)} INT" if it else "")})
    ru = pg[pg["play_type"] == "run"]
    for pid, g in ru.groupby("rusher_player_id"):
        car, yds, td = _n(g["rush_attempt"].sum()), _n(g["rushing_yards"].sum()), _n(g["rush_touchdown"].sum())
        add(pid, g["rusher_player_name"].iloc[0], g["posteam"].iloc[0], yds / 10.0 + 6 * td,
            {"rush": f"{int(car)} car, {int(yds)} rush yds" + (f", {int(td)} TD" if td else "")})
    rc = pa[pa["complete_pass"] == 1]
    for pid, g in rc.groupby("receiver_player_id"):
        yds, td = _n(g["receiving_yards"].sum()), _n(g["pass_touchdown"].sum())
        add(pid, g["receiver_player_name"].iloc[0], g["posteam"].iloc[0], yds / 10.0 + 6 * td + 0.5 * len(g),
            {"rec": f"{len(g)} rec, {int(yds)} yds" + (f", {int(td)} TD" if td else "")})
    top = sorted(sc.values(), key=lambda d: -d["s"])[:3]
    return [{"name": d["name"], "team": d["team"], "s": float(d["s"]), "line": " | ".join(d["bits"][k] for k in ("pass", "rush", "rec") if k in d["bits"])} for d in top if d["team"] in teams]


def build_recap(g, pbp):
    """Everything about one finished game. g: schedule row as a dict. pbp: that game's plays (or None while they have not posted yet)."""
    home, away = g["home_team"], g["away_team"]
    hs, as_ = int(g["home_score"]), int(g["away_score"])
    rc = {"home": home, "away": away, "hs": hs, "as": as_, "week": int(g["week"]), "season": int(g["season"]), "date": str(g.get("gameday") or "")[:10],
          "ot": bool(_n(g.get("overtime"))), "has_pbp": False, "winner": home if hs > as_ else (away if as_ > hs else None)}
    # the market's view before the game
    mp = devig(g.get("home_moneyline"), g.get("away_moneyline"))
    sp, tot = _num(g.get("spread_line")), _num(g.get("total_line"))
    rc["mkt_p_home"], rc["spread"], rc["total"] = mp, sp, tot
    rc["upset"] = bool(rc["winner"] and mp is not None and ((rc["winner"] == home and mp < 0.35) or (rc["winner"] == away and mp > 0.65)))
    rc["weather"] = ""
    roof, temp, wind = str(g.get("roof") or ""), _num(g.get("temp")), _num(g.get("wind"))
    if roof in ("outdoors", "open", "") and ((temp is not None and temp <= 32) or (wind is not None and wind >= 15)):
        rc["weather"] = " and ".join(([f"{temp:.0f} degrees"] if temp is not None and temp <= 32 else []) + ([f"{wind:.0f} mph wind"] if wind is not None and wind >= 15 else []))
    if pbp is None or pbp.empty or not pbp["total_home_score"].notna().any():
        return rc
    pg = pbp.reset_index(drop=True)
    rc["has_pbp"] = True
    # points by quarter
    q = pg.dropna(subset=["qtr"]).groupby("qtr")[["total_home_score", "total_away_score"]].max().cummax()
    prev_h = prev_a = 0.0
    qs = []
    for qn, r in q.iterrows():
        h, a = _n(r["total_home_score"]), _n(r["total_away_score"])
        qs.append({"q": "OT" if qn >= 5 else f"Q{int(qn)}", "h": int(h - prev_h), "a": int(a - prev_a)})
        prev_h, prev_a = h, a
    rc["quarters"] = qs
    # how the lead moved
    sc = pg[["total_home_score", "total_away_score"]].ffill().fillna(0)
    diff = (sc["total_home_score"] - sc["total_away_score"]).to_numpy()
    sgn = 1 if hs > as_ else (-1 if as_ > hs else 0)
    rc["lead_changes"] = 0
    nz = np.sign(diff[diff != 0])
    if len(nz) > 1:
        rc["lead_changes"] = int((nz[1:] != nz[:-1]).sum())
    if sgn:
        w = diff * sgn
        rc["max_deficit"] = int(max(0, -w.min()))
        rc["max_lead"] = int(max(0, w.max()))
        rc["never_trailed"] = bool(w.min() >= 0)
        q3 = pg[pg["qtr"] <= 3]
        rc["trailed_after_q3"] = bool(len(q3) and diff[q3.index[-1]] * sgn < 0)
    # win probability line (home team's chance), sampled
    wp = pg["home_wp"].dropna()
    if len(wp) > 5:
        idx = np.linspace(0, len(wp) - 1, min(160, len(wp))).astype(int)
        rc["wp"] = [float(v) for v in wp.to_numpy()[idx]]
        rc["wp_end"] = 1.0 if hs > as_ else (0.0 if as_ > hs else 0.5)
        qtr_at = pg.loc[wp.index, "qtr"].to_numpy()
        marks = [int(np.searchsorted(idx, np.where(qtr_at >= k)[0][0])) / max(len(idx) - 1, 1) for k in (2, 3, 4) if (qtr_at >= k).any()]
        rc["wp_marks"] = marks
    # biggest swings
    x = pg.dropna(subset=["home_wp", "home_wp_post"]).copy()
    x["sw"] = x["home_wp_post"] - x["home_wp"]
    x = x[x["desc"].notna()]
    sw = []
    for _, r in x.reindex(x["sw"].abs().sort_values(ascending=False).index).head(3).iterrows():
        _t = str(r.get("time") or "0:00")
        try:
            _secs = int(_t.split(":")[0]) * 60 + int(_t.split(":")[1])
        except Exception:
            _secs = 0
        sw.append({"qn": _n(r["qtr"]), "secs": _secs, "q": "OT" if _n(r["qtr"]) >= 5 else f"Q{int(_n(r['qtr']))}", "t": _t, "team": home if r["sw"] > 0 else away, "pts": abs(float(r["sw"])) * 100, "text": _clean_desc(r["desc"]), "pid": (None if pd.isna(r.get("play_id")) else int(r["play_id"])), "pt": str(r.get("play_type") or "")})
    rc["swings"] = sorted(sw, key=lambda s: (s["qn"], -s["secs"]))
    rc["stats"] = {home: _team_stats(pg, home), away: _team_stats(pg, away)}
    rc["drives"], rc["why"] = [], []
    try:
        rc["drives"] = build_drives(pg, home, away)
        rc["why"] = why_they_won(rc, pg, rc["drives"])
    except Exception:
        pass
    return rc


def _pick_variant(rc, options):
    return options[(rc["season"] * 31 + rc["week"] * 7 + sum(map(ord, rc["home"] + rc["away"]))) % len(options)]


def recap_lines(rc):
    """Short written recap, built only from facts in the data."""
    w, home, away = rc["winner"], rc["home"], rc["away"]
    hs, as_ = rc["hs"], rc["as"]
    out = []
    if w is None:
        out.append(f"{away} and {home} finished tied {as_}-{hs}.")
    else:
        lo = away if w == home else home
        ws, ls = max(hs, as_), min(hs, as_)
        m = ws - ls
        verb = _pick_variant(rc, ["beat", "topped", "got past", "defeated"]) if m > 3 else _pick_variant(rc, ["edged", "outlasted", "held off", "survived against"])
        s = f"{w} {verb} {lo} {ws}-{ls}"
        s += " in overtime." if rc["ot"] else "."
        out.append(s)
        tone = []
        if m <= 3:
            tone.append("a one-possession nail-biter")
        elif m >= 21:
            tone.append("a blowout")
        elif m >= 14:
            tone.append("a comfortable win")
        total = hs + as_
        if total >= 55:
            tone.append("a shootout with " + str(total) + " combined points")
        elif total <= 30:
            tone.append("a defensive grind with only " + str(total) + " combined points")
        if tone:
            out.append("It was " + " and ".join(tone) + ".")
        if rc.get("has_pbp"):
            if rc.get("never_trailed") and rc.get("max_lead", 0) >= 7:
                out.append(f"{w} never trailed" + (f" and led by as many as {rc['max_lead']}." if rc["max_lead"] >= 10 else "."))
            elif rc.get("max_deficit", 0) >= 7:
                out.append(f"{w} came back from {rc['max_deficit']} down" + (" and trailed going into the fourth quarter." if rc.get("trailed_after_q3") else "."))
            if rc.get("lead_changes", 0) >= 3:
                out.append(f"The lead changed hands {rc['lead_changes']} times.")
            if rc.get("swings"):
                b = max(rc["swings"], key=lambda s: s["pts"])
                out.append(f"The biggest swing came in {b['q']} ({b['t']} left), worth {b['pts']:.0f} points of win probability for {b['team']}.")
            st_ = rc.get("stats", {})
            if st_:
                a_, h_ = st_[away], st_[home]
                bits = []
                if abs(a_["giveaways"] - h_["giveaways"]) >= 2:
                    bits.append(f"{away if a_['giveaways'] < h_['giveaways'] else home} won the turnover battle ({min(a_['giveaways'], h_['giveaways'])} giveaway{'s' if min(a_['giveaways'], h_['giveaways']) != 1 else ''} to {max(a_['giveaways'], h_['giveaways'])})")
                if abs(a_["yards"] - h_["yards"]) >= 75:
                    big = away if a_["yards"] > h_["yards"] else home
                    bits.append(f"{big} outgained its opponent {max(a_['yards'], h_['yards']):.0f} yards to {min(a_['yards'], h_['yards']):.0f}")
                if bits:
                    t_ = "; ".join(bits)
                    out.append(t_[0].upper() + t_[1:] + ".")
        if rc["weather"]:
            out.append(f"The game was played in {rc['weather']}.")
    if rc["upset"]:
        pw = (rc["mkt_p_home"] if w == home else 1 - rc["mkt_p_home"]) * 100
        out.append(f"An upset: before kickoff the betting market gave {w} only about {pw:.0f}% to win.")
    return out


def line_result(rc):
    """How the final score compared with the posted line and total."""
    bits = []
    hs, as_ = rc["hs"], rc["as"]
    if rc["spread"] is not None:
        fav = rc["home"] if rc["spread"] > 0 else rc["away"]
        if abs(rc["spread"]) < 0.01:
            bits.append("Pick'em line")
        else:
            cover = (hs - as_) - rc["spread"]
            bits.append(f"Line {fav} -{abs(rc['spread']):g}: " + ("push" if cover == 0 else f"{rc['home'] if cover > 0 else rc['away']} covered"))
    if rc["total"] is not None:
        t = hs + as_
        bits.append(f"Total {rc['total']:g}: " + ("push" if t == rc["total"] else ("over" if t > rc["total"] else "under")) + f" ({t})")
    return " | ".join(bits)


def your_results(rc, preds, pick_rows, bets_rows):
    """Lines about the model's saved pick, your Pick'em pick and your bets for this game."""
    out = []
    home, away, w = rc["home"], rc["away"], rc["winner"]
    if len(preds):
        p = preds[(preds["season"] == rc["season"]) & (preds["week"] == rc["week"]) & (preds["home"] == home) & (preds["away"] == away) & (~preds["late"])]
        if len(p):
            r = p.iloc[-1]
            pick = home if r["p_home"] >= 0.5 else away
            conf = max(r["p_home"], 1 - r["p_home"]) * 100
            line = f"Model's saved pick: {pick} ({conf:.0f}%)"
            if w:
                line += " - " + ("right" if pick == w else "wrong")
            if pd.notna(r["sim_margin"]):
                sm_ = float(r["sim_margin"])
                fin_ = rc["hs"] - rc["as"]
                line += f". It had {home if sm_ >= 0 else away} winning by {abs(sm_):.1f}; the final margin was " + (f"{w} by {abs(fin_)}." if fin_ else "a tie.")
            out.append(line)
        else:
            out.append("No pre-game model pick was saved for this game.")
    if pick_rows is not None and len(pick_rows):
        for _, r in pick_rows.iterrows():
            out.append(f"Your Pick'em pick: {r['pick']}" + ((" - right" if r["pick"] == w else " - wrong") if w else ""))
    if bets_rows is not None and len(bets_rows):
        for _, r in bets_rows.iterrows():
            stt = str(r["status"])
            res = {"won": f"won ${float(r['pnl']):+.2f}", "lost": f"lost ${abs(float(r['pnl'])):.2f}", "push": "push", "void": "void", "open": "waiting to be graded"}.get(stt, stt)
            out.append(f"Your bet: {r['desc']} ({float(r['odds']):+.0f}, ${float(r['stake']):.2f}) - {res}")
    return out


RECAP_CSS = """<style>
.rc-q{width:100%;border-collapse:collapse;margin:.5rem 0 .2rem;font-size:.82rem;border:none !important;color:inherit}
.rc-q tr,.rc-q th,.rc-q td{background:transparent !important;border:none !important;border-bottom:1px solid rgba(255,255,255,.10) !important;color:inherit !important;padding:.2rem .4rem;text-align:center}
.rc-q td:first-child,.rc-q th:first-child{text-align:left;font-weight:700}
.rc-q td:last-child,.rc-q th:last-child{font-weight:800}
.rc-h{font-size:.74rem;letter-spacing:.05em;text-transform:uppercase;opacity:.7;margin:.9rem 0 .3rem}
.rc-p{font-size:.95rem;line-height:1.5;margin:.2rem 0}
.rc-st{display:grid;grid-template-columns:1fr auto 1fr;gap:.15rem .6rem;align-items:center;font-size:.84rem;margin:.1rem 0}
.rc-st b{text-align:center;opacity:.75;font-weight:600;font-size:.78rem}
.rc-st span:first-child{text-align:right}
.rc-sw{font-size:.84rem;margin:.35rem 0;padding:.4rem .6rem;border-left:3px solid #64748b;background:rgba(148,163,184,.08);border-radius:4px}
.rc-sw small{display:block;opacity:.7}
.rc-score{font-size:2.4rem;font-weight:800;line-height:1}
.rc-dim{opacity:.55}
.rc-why{margin:.2rem 0 .2rem 1.1rem;padding:0;font-size:.95rem;line-height:1.5}
.rc-why li{margin:.25rem 0}
.rc-scroll{overflow-x:auto;-webkit-overflow-scrolling:touch}
.rc-tbl{width:100%;border-collapse:collapse;font-size:.8rem;border:none !important;color:inherit}
.rc-tbl tr,.rc-tbl th,.rc-tbl td{background:transparent !important;border:none !important;border-bottom:1px solid rgba(255,255,255,.10) !important;color:inherit;padding:.3rem .4rem;text-align:left;vertical-align:top}
.rc-tbl th{font-size:.72rem;text-transform:uppercase;letter-spacing:.04em;opacity:.7;font-weight:600}
.rc-tbl td:first-child{font-weight:700;white-space:nowrap}
.rc-tbl small{opacity:.6}
.rc-drt td,.rc-drt th{white-space:nowrap}
.rc-drt tr.rc-qr td{font-size:.7rem;letter-spacing:.06em;opacity:.65;padding-top:.5rem;border-bottom:none !important;font-weight:700}
.rc-ok{color:#16a34a;font-weight:800}.rc-no{color:#dc2626;font-weight:800}
.rc-tbl td.rc-td{color:#16a34a;font-weight:700}.rc-tbl td.rc-fg{color:#65a30d;font-weight:600}.rc-tbl td.rc-to{color:#dc2626;font-weight:600}.rc-tbl td.rc-dim{opacity:.55}
details.rc-dr{margin:.9rem 0 .2rem}
details.rc-dr summary{cursor:pointer;font-size:.74rem;letter-spacing:.05em;text-transform:uppercase;opacity:.8;padding:.3rem 0}
@media (max-width:640px){.rc-score{font-size:2rem}}
</style>"""


def _wp_svg(rc):
    wp = rc.get("wp")
    if not wp:
        return ""
    W, H = 300, 90
    ch, ca = card_color(rc["home"]), card_color(rc["away"])
    pts = wp + [rc["wp_end"]]
    n = len(pts) - 1
    xy = [(i / max(n, 1) * W, H - v * H) for i, v in enumerate(pts)]
    line = " ".join(f"{x:.1f},{y:.1f}" for x, y in xy)
    area_h = f"M0,{H / 2} " + " ".join(f"L{x:.1f},{min(y, H / 2):.1f}" for x, y in xy) + f" L{W},{H / 2} Z"
    area_a = f"M0,{H / 2} " + " ".join(f"L{x:.1f},{max(y, H / 2):.1f}" for x, y in xy) + f" L{W},{H / 2} Z"
    marks = "".join(f'<line x1="{m * W:.1f}" y1="0" x2="{m * W:.1f}" y2="{H}" stroke="#94a3b8" stroke-opacity=".25" stroke-dasharray="2 3"/>' for m in rc.get("wp_marks", []))
    return (f'<svg viewBox="0 0 {W} {H}" width="100%" preserveAspectRatio="none" style="height:90px;display:block;border-radius:6px;background:rgba(15,23,42,.55)">'
            f'<path d="{area_h}" fill="{ch}" fill-opacity=".45"/><path d="{area_a}" fill="{ca}" fill-opacity=".45"/>{marks}'
            f'<line x1="0" y1="{H / 2}" x2="{W}" y2="{H / 2}" stroke="#94a3b8" stroke-opacity=".5" stroke-dasharray="3 3"/>'
            f'<polyline points="{line}" fill="none" stroke="#f8fafc" stroke-width="1.6" stroke-linejoin="round"/></svg>'
            f'<div style="display:flex;justify-content:space-between;font-size:.72rem;opacity:.75;margin-top:.15rem"><span>{rc["home"]} win chance (top)</span><span>{rc["away"]} (bottom)</span></div>')


# ---- REAL-GAME REPLAY (v12) ------------------------------------------------------------------------
REPLAY_EXTRA_COLS = ["down", "ydstogo", "yardline_100", "goal_to_go", "air_yards", "kick_distance", "field_goal_result", "extra_point_result", "two_point_attempt",
                     "two_point_conv_result", "qb_kneel", "qb_spike", "fumbled_1_player_id", "fumbled_1_player_name", "fumble", "drive", "touchdown", "weather", "roof",
                     "return_touchdown", "sack"]
for _c in REPLAY_EXTRA_COLS:
    if _c not in RECAP_PBP_COLS:
        RECAP_PBP_COLS.append(_c)

_COMPASS = {"N": 0, "NNE": 22.5, "NE": 45, "ENE": 67.5, "E": 90, "ESE": 112.5, "SE": 135, "SSE": 157.5, "S": 180, "SSW": 202.5, "SW": 225, "WSW": 247.5, "W": 270, "WNW": 292.5, "NW": 315, "NNW": 337.5}


def parse_weather(txt, roof=None, temp=None, wind=None):
    """Turns the game's weather text (e.g. 'Rain Temp: 49° F, Humidity: 54%, Wind: NW 11 mph') into what the animation needs."""
    s = str(txt or "")
    low = s.lower()
    out = {"cond": "clear", "temp": None, "wind": None, "dir": None, "bearing": None, "sky": "", "known": False}
    roof = str(roof or "").lower()
    if roof in ("dome", "closed") or "controlled climate" in low:
        out.update(cond="dome", known=True, sky="Indoors")
    elif any(k in low for k in ("snow", "flurr", "sleet", "wintry")):
        out.update(cond="snow", known=True)
    elif any(k in low for k in ("rain", "shower", "drizzle", "storm", "thunder")):
        out.update(cond="rain", known=True)
    m = _re2.search(r"temp:\s*(-?\d+)", low)
    t = float(m.group(1)) if m else temp
    m = _re2.search(r"wind:\s*([a-z]{1,3})\s*(\d+)\s*mph", low)
    if m:
        out["dir"], w = m.group(1).upper(), float(m.group(2))
    else:
        w = wind
    out["temp"] = None if t is None or (isinstance(t, float) and math.isnan(t)) else int(round(t))
    out["wind"] = None if w is None or (isinstance(w, float) and math.isnan(w)) else int(round(w))
    if out["dir"] in _COMPASS:
        out["bearing"] = (_COMPASS[out["dir"]] + 180.0) % 360.0       # the way the wind is blowing toward
    sky = _re2.split(r"\s+Temp:", s)[0].strip() if "Temp:" in s else s.strip()
    if sky and out["cond"] != "dome":
        out["sky"] = sky[:28]
    out["known"] = bool(out["known"] or out["temp"] is not None or out["wind"] is not None or out["sky"])
    return out


@st.cache_data(show_spinner=False)
def recap_pos(_pl, n):
    try:
        d = _pl[["player_id", "position"]].dropna().drop_duplicates("player_id", keep="last")
        return dict(zip(d["player_id"], d["position"]))
    except Exception:
        return {}


def _secs(t):
    try:
        mm, ss = str(t).split(":")[:2]
        return int(mm) * 60 + int(ss)
    except Exception:
        return 0


def real_cast(o, names, abbr, posmap):
    """Who threw, carried and caught in this game for one team, ordered by how much they were used."""
    def nm(pid):
        for v in (names.get(pid), abbr.get(pid)):
            if isinstance(v, str) and v:
                return v
        return None
    def pos(pid, default):
        p = posmap.get(pid)
        return p if p in ("QB", "RB", "FB", "WR", "TE") else default
    passes = o[o["play_type"] == "pass"]
    qbs = [nm(i) for i in passes.groupby("passer_player_id").size().sort_values(ascending=False).index if nm(i)]
    runs = o[o["play_type"] == "run"]
    rush_ids = [i for i in runs.groupby("rusher_player_id").size().sort_values(ascending=False).index]
    rec_ids = [i for i in passes[passes["receiver_player_id"].notna()].groupby("receiver_player_id").size().sort_values(ascending=False).index]
    pmap, rb, wr, te = {}, [], [], []
    for q in qbs:
        pmap[q] = "QB"
    for i in rush_ids:
        n = nm(i)
        if not n or n in pmap:
            continue
        p = pos(i, "RB")
        pmap[n] = p
        if p in ("RB", "FB"):
            rb.append(n)
    for i in rec_ids:
        n = nm(i)
        if not n or n in pmap and pmap[n] == "QB":
            continue
        p = pos(i, "WR")
        pmap.setdefault(n, p)
        p = pmap[n]
        (rb if p in ("RB", "FB") else te if p == "TE" else wr).append(n) if n not in rb + wr + te else None
    rb, wr, te = list(dict.fromkeys(rb)), list(dict.fromkeys(wr)), list(dict.fromkeys(te))
    qb = qbs[0] if qbs else "QB"
    return {"qb": qb, "qbs": qbs or [qb], "order": {"RB": rb, "WR": wr, "TE": te}, "targets": [(n, p, 1.0) for n, p in pmap.items() if p != "QB"],
            "runners": [(n, p, 1.0) for n, p in pmap.items() if p in ("RB", "FB")] + [(qb, "QB", 1.0)]}


def real_plays(g, pbp, names, posmap):
    """Turns one real game's play-by-play into the same play list the simulator produces, so the field can animate it."""
    home, away = g["home_team"], g["away_team"]
    pg = pbp.reset_index(drop=True)
    pg["_H"] = pg["total_home_score"].ffill().fillna(0)
    pg["_A"] = pg["total_away_score"].ffill().fillna(0)
    pg["_drive"] = pg["drive"].ffill().bfill() if "drive" in pg.columns else 0
    abbr = {}
    for idc, nmc in (("passer_player_id", "passer_player_name"), ("rusher_player_id", "rusher_player_name"), ("receiver_player_id", "receiver_player_name"), ("fumbled_1_player_id", "fumbled_1_player_name")):
        if idc in pg.columns and nmc in pg.columns:
            for a, b in pg[[idc, nmc]].dropna().drop_duplicates().itertuples(index=False):
                abbr[a] = b
    def nm(pid, fb=None):
        for v in (names.get(pid), abbr.get(pid), fb):
            if isinstance(v, str) and v:
                return v
        return None
    out, dmap = [], {}
    wp = []
    last_h, last_a = 0, 0
    for i, r in pg.iterrows():
        pt = r.get("play_type")
        two = _n(r.get("two_point_attempt")) == 1
        if pt not in ("pass", "run", "punt", "field_goal", "extra_point", "qb_kneel", "qb_spike") and not two:
            continue
        team = r.get("posteam")
        if team not in (home, away) or pd.isna(r.get("yardline_100")) and pt not in ("extra_point",):
            continue
        opp = away if team == home else home
        los = 100.0 - _n(r.get("yardline_100")) if pt != "extra_point" else 85.0
        down, togo = int(_n(r.get("down"))), int(_n(r.get("ydstogo")))
        yds = int(_n(r.get("yards_gained")))
        h0 = int(pg["_H"].iloc[i - 1]) if i > 0 else 0
        a0 = int(pg["_A"].iloc[i - 1]) if i > 0 else 0
        h1, a1 = int(r["_H"]), int(r["_A"])
        q = {"team": team, "opp": opp, "down": down, "togo": togo, "los": los, "to": los, "yds": yds, "who": None, "tgt": None, "air": 0, "first": bool(_n(r.get("first_down"))), "td": False,
             "good": False, "text": "", "hs0": h0, "as0": a0, "hs": h1, "as": a1, "dist": 0}
        qb = nm(r.get("passer_player_id"), r.get("passer_player_name"))
        who_r = nm(r.get("rusher_player_id"), r.get("rusher_player_name"))
        tgt = nm(r.get("receiver_player_id"), r.get("receiver_player_name"))
        td_off = _n(r.get("touchdown")) == 1 and (_n(r.get("pass_touchdown")) == 1 or _n(r.get("rush_touchdown")) == 1)
        ret_td = _n(r.get("return_touchdown")) == 1
        at = f"{_ord(down)} & {'Goal' if _n(r.get('goal_to_go')) else togo} at {yl(los)}" if down else ""
        if two:
            good = str(r.get("two_point_conv_result")) == "success"
            who = who_r if pt == "run" else qb
            q.update(type="twopt", down=0, togo=2, los=98.0, to=100.0 if good else 98.0, yds=2 if good else 0, who=who, tgt=tgt if pt == "pass" else None, good=good, first=False,
                     text="Two-point try is GOOD" if good else "Two-point try fails", at="Two-point try")
        elif pt == "extra_point":
            good = str(r.get("extra_point_result")) == "good"
            q.update(type="xp", down=0, togo=0, los=85.0, to=100.0 if good else 85.0, yds=0, good=good, first=False, text="Extra point is good" if good else "Extra point is NO GOOD", at="Extra point")
        elif pt == "field_goal":
            dist = int(_n(r.get("kick_distance")) or (_n(r.get("yardline_100")) + 17))
            good = str(r.get("field_goal_result")) == "made"
            q.update(type="fg", down=4, togo=0, to=los, yds=0, dist=dist, good=good, first=False, text=f"{dist}-yard field goal is GOOD" if good else f"{dist}-yard field goal is NO GOOD", at=f"4th & {togo} at {yl(los)}")
        elif pt == "punt":
            ln = int(_n(r.get("kick_distance")))
            land = min(los + ln, 100.0)
            q.update(type="punt", down=4, togo=0, to=land, yds=int(land - los), first=False, text=f"Punt of {int(land - los)} yards" + (" - touchback" if los + ln >= 100 else ""), at=f"4th & {togo} at {yl(los)}")
        elif pt == "qb_kneel":
            kn = qb or who_r or "the QB"
            q.update(type="kneel", yds=-1, to=max(los - 1, 0), who=kn, first=False, text=f"{kn} kneels", at=at)
        elif pt == "qb_spike":
            q.update(type="inc", yds=0, who=qb, tgt=None, air=0, first=False, text=f"{qb} spikes the ball to stop the clock", at=at)
        elif pt == "run":
            who = who_r or "the RB"
            if _n(r.get("fumble_lost")) == 1:
                q.update(type="fum", yds=0, to=los, who=who, first=False, text=f"{who} fumbles - recovered by {opp}", at=at)
                if ret_td:
                    q["pick6"], q["text"] = True, q["text"] + " and RETURNED FOR A TOUCHDOWN"
            elif td_off:
                q.update(type="run", td=True, to=100.0, who=who, text=f"{who} runs {yds} yard{'s' if yds != 1 else ''} for a TOUCHDOWN", at=at)
            else:
                tail = " - FIRST DOWN" if q["first"] else ""
                q.update(type="run", to=min(max(los + yds, 0), 100), who=who, text=f"{who} rush {'for ' + _yardword(yds) if yds else 'for no gain'}{tail}", at=at)
        else:  # pass
            qn = qb or "the QB"
            if _n(r.get("sack")) == 1:
                if _n(r.get("fumble_lost")) == 1:
                    q.update(type="fum", yds=0, to=los, who=qn, first=False, text=f"{qn} is sacked and fumbles - recovered by {opp}", at=at)
                else:
                    q.update(type="sack", yds=min(yds, 0), to=max(los + min(yds, 0), 0), who=qn, first=False, text=f"{qn} sacked for a loss of {abs(yds)}" if yds < 0 else f"{qn} sacked for no loss", at=at)
            elif _n(r.get("interception")) == 1:
                q.update(type="int", yds=0, to=los, who=qn, tgt=tgt, first=False, text=f"{qn} pass intercepted by {opp}" + (" and RETURNED FOR A TOUCHDOWN" if ret_td else ""), at=at)
                if ret_td:
                    q["pick6"] = True
            elif _n(r.get("complete_pass")) == 1:
                air = int(max(-5, min(_n(r.get("air_yards")), 60)))
                tail = " - FIRST DOWN" if q["first"] else ""
                if td_off:
                    q.update(type="pass", td=True, to=100.0, who=qn, tgt=tgt or "a receiver", air=min(air, max(yds, 0)), text=f"{qn} pass complete to {tgt or 'a receiver'} for a {yds}-yard TOUCHDOWN", at=at)
                else:
                    word = f"for {_yardword(yds)}{tail}"
                    if _n(r.get("fumble_lost")) == 1:
                        word += f", then fumbles - lost to {opp}"
                    q.update(type="pass", to=min(max(los + yds, 0), 100), who=qn, tgt=tgt or "a receiver", air=min(air, max(yds, 0)) if yds >= 0 else air, text=f"{qn} pass complete to {tgt or 'a receiver'} {word}", at=at)
            else:
                air = int(max(2, min(_n(r.get("air_yards")) or 8, 45)))
                q.update(type="inc", yds=0, to=los, who=qn, tgt=tgt, air=air, first=False, text=f"{qn} pass incomplete" + (f", intended for {tgt}" if tgt else ""), at=at)
        hh = r.get("home_wp")
        wp.append((None if pd.isna(hh) else float(hh), None if pd.isna(r.get("home_wp_post")) else float(r.get("home_wp_post"))))
        # drive number, running order, quarter and clock
        dv = r["_drive"]
        if dv not in dmap:
            dmap[dv] = len(dmap)
        q["d"] = dmap[dv]
        q["n"] = 1 + sum(1 for p in out if p["d"] == q["d"])
        qn_ = int(_n(r.get("qtr")) or 1)
        q["per"] = "OT" if qn_ >= 5 else f"Q{qn_}"
        q["clock"] = _secs(r.get("time"))
        q["key"] = bool(q["td"] or q["type"] in ("int", "fum", "fg", "twopt") or q.get("pick6") or (q["type"] in ("run", "pass") and q["yds"] >= 20))
        q["i"] = len(out)
        q["pid"] = None if pd.isna(r.get("play_id")) else int(r["play_id"])
        out.append(q)
    # win chance after each play (the real one), filling gaps from the neighbours
    base = wp[0][0] if wp and wp[0][0] is not None else 0.5
    series = [base]
    for k, (a, b) in enumerate(wp):
        v = b if b is not None else (wp[k + 1][0] if k + 1 < len(wp) and wp[k + 1][0] is not None else series[-1])
        series.append(round(float(v), 4))
    return out, series


# =====================================================================
# DEFENDERS: NAMES ON THE FIELD AND THEIR STATS (v17)
# =====================================================================
DEF_PREFIXES = ["solo_tackle_1", "solo_tackle_2", "assist_tackle_1", "assist_tackle_2", "assist_tackle_3", "assist_tackle_4", "tackle_for_loss_1", "tackle_for_loss_2",
                "qb_hit_1", "qb_hit_2", "pass_defense_1", "pass_defense_2", "sack", "half_sack_1", "half_sack_2", "interception", "forced_fumble_player_1", "forced_fumble_player_2"]
DEF_COLS = ["week", "defteam", "play_type", "play_id"]
for _pre in DEF_PREFIXES:
    DEF_COLS += [f"{_pre}_player_id", f"{_pre}_player_name"]
DEF_COLS += [f"{_pre}_team" for _pre in ("solo_tackle_1", "solo_tackle_2", "assist_tackle_1", "assist_tackle_2", "assist_tackle_3", "assist_tackle_4", "forced_fumble_player_1", "forced_fumble_player_2")]
for _c in DEF_COLS:
    if _c not in RECAP_PBP_COLS:
        RECAP_PBP_COLS.append(_c)

_DEF_KINDS = ["solo", "ast", "sk", "tfl", "qbh", "int", "pd", "ff"]
_DEF_SLOTS = [("solo_tackle_1", "solo", 1), ("solo_tackle_2", "solo", 1), ("assist_tackle_1", "ast", 1), ("assist_tackle_2", "ast", 1), ("assist_tackle_3", "ast", 1), ("assist_tackle_4", "ast", 1),
              ("tackle_for_loss_1", "tfl", 1), ("tackle_for_loss_2", "tfl", 1), ("qb_hit_1", "qbh", 1), ("qb_hit_2", "qbh", 1), ("pass_defense_1", "pd", 1), ("pass_defense_2", "pd", 1),
              ("sack", "sk", 1), ("half_sack_1", "sk", .5), ("half_sack_2", "sk", .5), ("interception", "int", 1), ("forced_fumble_player_1", "ff", 1), ("forced_fumble_player_2", "ff", 1)]
_ST_TYPES = {"kickoff", "punt", "field_goal", "extra_point"}
_DEF_GRP = {"DE": "DL", "DT": "DL", "NT": "DL", "DL": "DL", "LB": "LB", "ILB": "LB", "OLB": "LB", "MLB": "LB", "CB": "CB", "DB": "CB", "S": "S", "FS": "S", "SS": "S"}


_FINE = {"LDE": "DE", "RDE": "DE", "LDT": "DT", "RDT": "DT", "NT": "NT", "WLB": "OLB", "SLB": "OLB", "MLB": "MLB", "LILB": "ILB", "RILB": "ILB", "LCB": "CB", "RCB": "CB", "NB": "CB", "FS": "FS", "SS": "SS"}


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def def_fine_pos(season):
    """The rosters only say DL, LB or DB; the depth chart says end, tackle, linebacker type, corner or safety."""
    try:
        d = nfl.load_depth_charts([int(season)]).select(["gsis_id", "pos_abb"]).to_pandas()
        d = d[d["pos_abb"].isin(list(_FINE)) & d["gsis_id"].notna()]
        m = d.groupby("gsis_id")["pos_abb"].agg(lambda x: x.value_counts().index[0])
        return {k: _FINE[v] for k, v in m.items()}
    except Exception:
        return {}


def _empty_tally():
    return pd.DataFrame(columns=["pid", "team", "name"] + _DEF_KINDS)


def def_tally(df):
    """One row per (player id, team) with solo and assisted tackles, sacks, tackles for loss, QB hits, interceptions, passes defended and forced fumbles."""
    if df is None or len(df) == 0:
        return _empty_tally()
    st_play = df["play_type"].isin(_ST_TYPES).values if "play_type" in df.columns else np.zeros(len(df), dtype=bool)
    parts = []
    for pre, kind, val in _DEF_SLOTS:
        idc, nmc, tmc = f"{pre}_player_id", f"{pre}_player_name", f"{pre}_team"
        if idc not in df.columns:
            continue
        m = df[idc].notna().values
        if not m.any():
            continue
        dt = df["defteam"].values[m] if "defteam" in df.columns else np.array([None] * int(m.sum()))
        if tmc in df.columns:
            tm = df[tmc].values[m]
            team = np.where(pd.isna(tm), dt, tm)
            keep = np.ones(int(m.sum()), dtype=bool)
        else:
            team = dt
            keep = ~st_play[m]
        name = df[nmc].values[m] if nmc in df.columns else np.array([None] * int(m.sum()))
        x = pd.DataFrame({"pid": df[idc].values[m], "team": team, "name": name, "kind": kind, "val": val})
        parts.append(x[keep])
    if not parts:
        return _empty_tally()
    z = pd.concat(parts, ignore_index=True)
    z["team"] = z["team"].replace(FIX)
    names = z.dropna(subset=["name"]).groupby("pid")["name"].first()
    t = z.pivot_table(index=["pid", "team"], columns="kind", values="val", aggfunc="sum", fill_value=0).reset_index()
    for k in _DEF_KINDS:
        if k not in t.columns:
            t[k] = 0
    t["name"] = t["pid"].map(names)
    return t[["pid", "team", "name"] + _DEF_KINDS]


def _involve(t):
    return t["solo"] + t["ast"] + 2 * t["sk"] + 2 * t["tfl"] + t["qbh"] + 2 * t["pd"] + 3 * t["int"] + 2 * t["ff"]


def _arrange_front(top):
    """Defensive line slots left to right: end, tackle, tackle, end."""
    ends = [x for x in top if x[0] == "DE"]
    inner = [x for x in top if x[0] != "DE"]
    order = ends[:2] + inner + ends[2:]
    order = (order + [None] * 4)[:4]
    return [order[0], order[2], order[3], order[1]]


def _arrange_lb(top):
    if not top:
        return [None, None, None]
    mid = next((x for x in top if x[0] != "OLB"), top[0])
    rest = [x for x in top if x is not mid]
    rest = (rest + [None, None])[:2]
    return [rest[0], mid, rest[1]]


def _norm_id(v):
    return None if v is None or (isinstance(v, float) and pd.isna(v)) else str(v)


@st.cache_data(show_spinner=False)
def def_pack(home, away, season, week, game_id, nfin):
    """Real defenders for the field animation: who lines up in each slot, their jersey numbers and their season stats.
    A replay (game_id given) favours the players who showed up in that game's box score; a simulation uses the season so far."""
    try:
        season = int(season)
        ros = load_rosters(season)
        pbp = load_recap_pbp(season, nfin)
        if ros is None or ros.empty or pbp is None or "week" not in pbp.columns:
            return {}
        replay = game_id is not None
        if replay:
            wk = int(week)
            prior = def_tally(pbp[pbp["week"] < wk])
            game = def_tally(pbp[pbp["game_id"] == game_id])
        else:
            wk = int(ros["week"].max())
            prior = def_tally(pbp)
            game = None
        inj = load_injuries(season)
        fine = def_fine_pos(season)
        pack = {"dcast": {}, "dpos": {}, "dnums": {}, "dstat": {}, "dlbl": "Season before this game" if replay else "Season so far"}
        r_all = ros[ros["week"] <= wk].sort_values("week").drop_duplicates("gsis_id", keep="last")
        for team in (home, away):
            outs = set()
            try:
                if inj is not None and len(inj):
                    iw = wk if replay else int(inj[inj["team"] == team]["week"].max())
                    outs = {k for k, v in inj_lookup(inj, team, iw).items() if v.get("status") in ("Out", "Doubtful")}
            except Exception:
                outs = set()
            rt = r_all[r_all["team"] == team]
            act = rt[rt["status"] == "ACT"]
            rt = act if len(act) >= 30 else rt
            pt = prior[prior["team"] == team]
            sp = dict(zip(pt["pid"], _involve(pt))) if len(pt) else {}
            if game is not None and len(game):
                gt = game[game["team"] == team]
                sg = dict(zip(gt["pid"], _involve(gt))) if len(gt) else {}
            else:
                sg = {}
            cands = {"DL": [], "LB": [], "CB": [], "S": []}
            for r in rt.itertuples(index=False):
                ps = fine.get(r.gsis_id) or str(r.position)
                grp = _DEF_GRP.get(ps)
                if not grp or r.gsis_id in outs:
                    continue
                score = float(sp.get(r.gsis_id, 0)) * .25 + float(sg.get(r.gsis_id, 0)) * 3
                if replay and not sg.get(r.gsis_id, 0):
                    score *= .3
                if score > 0:
                    cands[grp].append((score, ps, str(r.full_name), r.jersey_number))
            top = {g: [x[1:] for x in sorted(v, key=lambda z: -z[0])[:n]] for g, n, v in (("DL", 4, cands["DL"]), ("LB", 3, cands["LB"]), ("CB", 2, cands["CB"]), ("S", 2, cands["S"]))}
            slots = {}
            for k, x in zip(("DL1", "DL2", "DL3", "DL4"), _arrange_front(top["DL"])):
                if x:
                    slots[k] = x
            for k, x in zip(("LB1", "LB2", "LB3"), _arrange_lb(top["LB"])):
                if x:
                    slots[k] = x
            for k, x in zip(("CB1", "CB2"), (top["CB"] + [None, None])[:2]):
                if x:
                    slots[k] = x
            for k, x in zip(("S1", "S2"), (top["S"] + [None, None])[:2]):
                if x:
                    slots[k] = x
            pack["dcast"][team] = {k: v[1] for k, v in slots.items()}
            for r in rt.itertuples(index=False):
                ps = fine.get(r.gsis_id) or str(r.position)
                if _DEF_GRP.get(ps) and r.full_name:
                    pack["dpos"][str(r.full_name)] = ps
                    jn = r.jersey_number
                    if jn is not None and str(jn).replace(".0", "").isdigit():
                        pack["dnums"][str(r.full_name)] = int(float(jn))
            idn = dict(zip(rt["gsis_id"], rt["full_name"]))
            st_ = {}
            for r in pt.itertuples(index=False):
                n = idn.get(r.pid) or r.name
                if n:
                    st_[str(n)] = [int(r.solo), int(r.ast), float(r.sk), int(r.tfl), int(r.qbh), int(r.int), int(r.pd), int(r.ff)]
            pack["dstat"][team] = st_
        return pack
    except Exception:
        return {}


def def_id_names(season):
    try:
        ros = load_rosters(int(season))
        return dict(zip(ros["gsis_id"], ros["full_name"]))
    except Exception:
        return {}


def _mk_name(r, pre, idn):
    pid = _norm_id(r.get(f"{pre}_player_id"))
    if pid is None:
        return None
    n = idn.get(pid)
    if n:
        return str(n)
    x = r.get(f"{pre}_player_name")
    return None if x is None or (isinstance(x, float) and pd.isna(x)) else str(x)


def _and_names(ns):
    ns = [n for n in ns if n]
    return ns[0] if len(ns) == 1 else (", ".join(ns[:-1]) + " and " + ns[-1] if ns else "")


def play_marks(r, idn, q):
    """What the play-by-play credits to the defense on one play: {tk, sk, tfl, qbh, pd, int, ff} and a short sentence."""
    dk = {}
    tk = []
    for pre, w in (("solo_tackle_1", 1), ("solo_tackle_2", 1), ("assist_tackle_1", 0), ("assist_tackle_2", 0), ("assist_tackle_3", 0), ("assist_tackle_4", 0)):
        n = _mk_name(r, pre, idn)
        if n and n not in [x[0] for x in tk]:
            tk.append([n, w])
    sk = []
    for pre, w in (("sack", 1), ("half_sack_1", .5), ("half_sack_2", .5)):
        n = _mk_name(r, pre, idn)
        if n and n not in [x[0] for x in sk]:
            sk.append([n, w])
    tfl = [n for n in (_mk_name(r, "tackle_for_loss_1", idn), _mk_name(r, "tackle_for_loss_2", idn)) if n]
    qbh = [n for n in (_mk_name(r, "qb_hit_1", idn), _mk_name(r, "qb_hit_2", idn)) if n]
    pdf = [n for n in (_mk_name(r, "pass_defense_1", idn), _mk_name(r, "pass_defense_2", idn)) if n]
    it = _mk_name(r, "interception", idn)
    ff = [n for n in (_mk_name(r, "forced_fumble_player_1", idn), _mk_name(r, "forced_fumble_player_2", idn)) if n]
    for k, v in (("tk", tk), ("sk", sk), ("tfl", tfl), ("qbh", qbh), ("pd", pdf), ("int", it), ("ff", ff)):
        if v:
            dk[k] = v
    ty = q.get("type")
    txt = ""
    if ty in ("sack", "fum") and sk:
        txt = "Sacked by " + _and_names([x[0] for x in sk])
    elif ty == "int" and it:
        txt = "Intercepted by " + it
    elif ty == "inc" and pdf:
        txt = "Pass defended by " + _and_names(pdf)
    elif ty in ("run", "pass", "fum") and tk and not q.get("td"):
        solo = [x[0] for x in tk if x[1]]
        who = _and_names(solo[:1] + [x[0] for x in tk if not x[1]][:2]) if solo else _and_names([x[0] for x in tk[:3]])
        txt = ("Tackled for a loss by " if tfl else "Tackled by ") + who
    if ty == "fum" and ff:
        txt = (txt + ". " if txt else "") + "Fumble forced by " + _and_names(ff)
    return dk, txt


def add_defense_marks(plays, pg, season):
    """Attach {dk, dt} to each real play, using the game's own play-by-play rows."""
    idn = def_id_names(season)
    rows = {}
    for r in pg.to_dict("records"):
        try:
            rows[int(r["play_id"])] = r
        except Exception:
            pass
    for q in plays:
        if q.get("type") in ("run", "pass", "inc", "sack", "int", "fum", "twopt") and q.get("pid") in rows:
            dk, txt = play_marks(rows[q["pid"]], idn, q)
            if dk:
                q["dk"] = dk
            if txt:
                q["dt"] = txt
    return plays


def _nfin_for(season):
    try:
        return int(sched[(sched["season"] == int(season)) & sched["home_score"].notna()].shape[0])
    except Exception:
        return 0


def build_replay_html(g, pbp, names, posmap, nums=None, start_pid=None):
    """The same field animation, fed with what actually happened."""
    plays, wp = real_plays(g, pbp, names, posmap)
    if not plays:
        return None
    home, away = g["home_team"], g["away_team"]
    pg = pbp.reset_index(drop=True)
    _season = None
    try:
        _season = int(g.get("season"))
        add_defense_marks(plays, pg, _season)
    except Exception:
        pass
    cast = {}
    abbr_names = names
    for t in (home, away):
        o = pg[pg["posteam"] == t]
        abbr = {}
        for idc, nmc in (("passer_player_id", "passer_player_name"), ("rusher_player_id", "rusher_player_name"), ("receiver_player_id", "receiver_player_name")):
            if idc in o.columns and nmc in o.columns:
                for a, b in o[[idc, nmc]].dropna().drop_duplicates().itertuples(index=False):
                    abbr[a] = b
        cast[t] = real_cast(o, abbr_names, abbr, posmap)
    # the engine's own payload builder does the colours and the per-team rosters
    payload = field_payload({"home": home, "away": away}, plays, {"cast": cast}, 0.0)
    for t in (home, away):
        payload["rost"][t]["qbs"] = cast[t]["qbs"]
        for n in cast[t]["qbs"]:
            payload["rost"][t]["pos"][n] = "QB"
    payload["wp"] = wp
    wxr = parse_weather(next((w for w in pg["weather"].dropna()), "") if "weather" in pg.columns else "", (pg["roof"].dropna().iloc[0] if "roof" in pg.columns and pg["roof"].notna().any() else g.get("roof")), _num(g.get("temp")), _num(g.get("wind")))
    payload["wx"] = wxr
    payload["nums"] = dict(nums or {})
    try:
        if _season is not None and g.get("game_id"):
            _dp = def_pack(home, away, _season, int(g["week"]), g.get("game_id"), _nfin_for(_season))
            if _dp:
                for _k, _v in _dp.items():
                    payload[_k] = _v
                for _n, _v in _dp.get("dnums", {}).items():
                    payload["nums"].setdefault(_n, _v)
    except Exception:
        pass
    if start_pid is not None:
        ids = [k for k, p_ in enumerate(plays) if p_.get("pid") is not None and p_["pid"] >= start_pid]
        payload["start"] = ids[0] if ids else len(plays) - 1
    payload["real"] = {"date": str(g.get("gameday") or "")[:10], "week": int(g["week"]), "final": [int(g["away_score"]), int(g["home_score"])]}
    return FIELD_HTML.replace("__DATA__", json.dumps(payload).replace("</", "<\\/"))


# ---- RECAP UPGRADES (v13): drive table, why they won, betting recap, share picture ----------------------
RECAP2_COLS = ["play_id", "epa", "drive_play_count", "drive_time_of_possession", "drive_start_yard_line", "drive_end_yard_line", "drive_start_transition",
               "drive_end_transition", "fixed_drive_result", "drive_inside20", "drive_quarter_start"]
for _c in RECAP2_COLS:
    if _c not in RECAP_PBP_COLS:
        RECAP_PBP_COLS.append(_c)

_SCRIM = ("run", "pass", "punt", "field_goal", "qb_kneel", "qb_spike")
_TRANS = {"KICKOFF": "kickoff", "PUNT": "punt", "INTERCEPTION": "interception", "FUMBLE": "fumble", "DOWNS": "downs", "MISSED_FG": "missed FG", "BLOCKED_PUNT": "blocked punt",
          "SAFETY": "safety", "ONSIDE_KICK": "onside kick", "BLOCKED_FG": "blocked FG"}
_RESULT = {"Touchdown": ("Touchdown", "good"), "Field goal": ("Field goal", "fg"), "Punt": ("Punt", "dim"), "Turnover on downs": ("Turned over on downs", "bad"),
           "Missed field goal": ("Missed field goal", "bad"), "End of half": ("End of half", "dim"), "Safety": ("Safety", "bad"), "Opp touchdown": ("Turnover, returned for a TD", "bad"),
           "Turnover": ("Turnover", "bad")}
_ALT = {"LAR": "LA"}


def _spot(s, team):
    s = str(s or "").strip()
    if not s or s.lower() == "nan":
        return ""
    p = s.split()
    if len(p) == 1:
        return p[0]
    tm = _ALT.get(p[0], FIX.get(p[0], p[0]))
    return ("own " if tm == team else "opp ") + p[1]


def _mmss(v):
    try:
        a, b = str(v).split(":")
        return int(a) * 60 + int(b)
    except Exception:
        return 0


def build_drives(pg, home, away):
    """One row per drive: who had the ball, where it started, plays, yards, time, how it ended and the score afterwards."""
    if "drive" not in pg.columns or not pg["drive"].notna().any():
        return []
    pg = pg.reset_index(drop=True)
    H = pg["total_home_score"].ffill().fillna(0).to_numpy()
    A = pg["total_away_score"].ffill().fillna(0).to_numpy()
    d = pg[pg["drive"].notna()]
    groups = [(float(k), g) for k, g in d.groupby("drive", sort=False)]
    groups.sort(key=lambda kg: kg[1].index[0])
    out, ph, pa_ = [], 0, 0
    for gi, (k, g) in enumerate(groups):
        sc = g[g["play_type"].isin(_SCRIM)]
        sc = sc[sc["posteam"].isin([home, away])]
        if sc.empty:
            continue
        team = sc["posteam"].iloc[0]
        nxt = groups[gi + 1][1].index[0] - 1 if gi + 1 < len(groups) else len(pg) - 1
        h1, a1 = int(H[nxt]), int(A[nxt])
        first = g.iloc[0]
        res_raw = str(first.get("fixed_drive_result") or "")
        label, kind = _RESULT.get(res_raw, (res_raw or "-", "dim"))
        trans_end = str(first.get("drive_end_transition") or "")
        if res_raw == "Turnover":
            label = {"INTERCEPTION": "Interception", "FUMBLE": "Fumble lost", "BLOCKED_PUNT": "Blocked punt"}.get(trans_end, "Turnover")
        if res_raw == "End of half" and gi == len(groups) - 1:
            label = "End of game"
        t0 = str(first.get("drive_start_transition") or "")
        mine_pts = (h1 - ph) if team == home else (a1 - pa_)
        runpass = sc[sc["play_type"].isin(["run", "pass"])]
        out.append({"n": len(out) + 1, "team": team, "q": int(_n(sc["qtr"].iloc[0]) or 1), "start": _spot(first.get("drive_start_yard_line"), team),
                    "how": _TRANS.get(t0, t0.lower().replace("_", " ")), "start_kind": t0, "plays": int(_n(first.get("drive_play_count")) or len(sc)),
                    "yds": int(_n(runpass["yards_gained"].sum())), "top": str(first.get("drive_time_of_possession") or ""), "res": label, "kind": kind,
                    "pts": int(mine_pts), "h": h1, "a": a1, "inside20": bool(_n(first.get("drive_inside20")) == 1)})
        ph, pa_ = h1, a1
    return out


def _epa(o):
    if "epa" not in o.columns or not len(o):
        return None
    v = pd.to_numeric(o["epa"], errors="coerce").dropna()
    return float(v.mean()) if len(v) >= 10 else None


def why_they_won(rc, pg, drives):
    """The two or three statistics that best explain the result, each one a plain sentence built from the data."""
    w = rc.get("winner")
    if not w or "stats" not in rc:
        return []
    home, away = rc["home"], rc["away"]
    l = away if w == home else home
    st_ = rc["stats"]
    sw, sl = st_[w], st_[l]
    c = []

    def s_(n):
        return "" if n == 1 else "s"
    dg = sl["giveaways"] - sw["giveaways"]
    if dg >= 2:
        pts = sum(d["pts"] for d in drives if d["team"] == w and d["start_kind"] in ("INTERCEPTION", "FUMBLE"))
        t = f"{w} won the turnover battle, with {sw['giveaways']} giveaway{s_(sw['giveaways'])} to {sl['giveaways']}"
        t += f", and turned them into {pts} points." if pts >= 3 else "."
        c.append((dg / 2 + (0.5 if pts >= 7 else 0), t))
    ow, ol = pg[(pg["posteam"] == w) & pg["play_type"].isin(["run", "pass"])], pg[(pg["posteam"] == l) & pg["play_type"].isin(["run", "pass"])]
    ew, el = _epa(ow), _epa(ol)
    if ew is not None and el is not None and ew - el >= 0.12:
        c.append(((ew - el) / 0.15, f"{w}'s offense was the more efficient one: {ew:+.2f} expected points per play against {el:+.2f} for {l}."))
    (cw, aw), (cl, al) = sw["third"], sl["third"]
    if aw >= 5 and al >= 5 and cw / aw - cl / al >= 0.2:
        c.append(((cw / aw - cl / al) / 0.2, f"{w} converted {cw} of {aw} third downs ({cw / aw * 100:.0f}%); {l} converted {cl} of {al}."))
    rz = {t: [d for d in drives if d["team"] == t and d["inside20"]] for t in (w, l)}
    rtw, rtl = len(rz[w]), len(rz[l])
    tdw, tdl = sum(1 for d in rz[w] if d["res"] == "Touchdown"), sum(1 for d in rz[l] if d["res"] == "Touchdown")
    if rtw >= 2 and (tdw / rtw - (tdl / rtl if rtl else 0)) >= 0.4:
        c.append(((tdw / rtw - (tdl / rtl if rtl else 0)) / 0.4, f"{w} scored touchdowns on {tdw} of {rtw} trips inside the 20; {l} scored them on {tdl} of {rtl}."))

    def big(o):
        if not len(o):
            return 0
        y = pd.to_numeric(o["yards_gained"], errors="coerce").fillna(0)
        return int((((o["play_type"] == "run") & (y >= 10)) | ((o["play_type"] == "pass") & (pd.to_numeric(o["complete_pass"], errors="coerce").fillna(0) == 1) & (y >= 20))).sum())
    bw, bl = big(ow), big(ol)
    if bw - bl >= 3:
        c.append(((bw - bl) / 3, f"{w} had {bw} big plays (runs of 10 or more yards, catches of 20 or more) to {bl} for {l}."))
    if sw["yards"] - sl["yards"] >= 80:
        c.append(((sw["yards"] - sl["yards"]) / 80, f"{w} outgained {l} {sw['yards']:.0f} yards to {sl['yards']:.0f}."))
    tw = sum(_mmss(d["top"]) for d in drives if d["team"] == w)
    tl = sum(_mmss(d["top"]) for d in drives if d["team"] == l)
    if tw - tl >= 300:
        c.append(((tw - tl) / 300, f"{w} held the ball for {tw // 60}:{tw % 60:02d}, {l} for {tl // 60}:{tl % 60:02d}."))
    if sl["sacks"] - sw["sacks"] >= 3:
        c.append(((sl["sacks"] - sw["sacks"]) / 3, f"{w}'s defense sacked the quarterback {sl['sacks']} times; {l}'s sacked him {sw['sacks']}."))
    pick = sum(1 for d in drives if d["team"] == l and d["res"] == "Turnover, returned for a TD")
    if pick:
        c.append((1.4, f"{w} scored {pick} touchdown{s_(pick)} on defense or special teams."))
    if rc.get("trailed_after_q3") and rc.get("max_deficit", 0) >= 7:
        c.append((2.0, f"{w} trailed after three quarters and rallied in the fourth."))
    c.sort(key=lambda x: -x[0])
    out = [t for sc_, t in c if sc_ >= 1.0][:3]
    if not out and c:
        out = [c[0][1]]
    if sl["yards"] - sw["yards"] >= 40:
        out.append(f"{l} actually had the yardage edge, {sl['yards']:.0f} to {sw['yards']:.0f}.")
    if not out:
        out = ["A close, even game: no single statistic separated the teams by much."]
    return out


# ---- betting recap ----------------------------------------------------------------------------------
def attach_model(rc, bt):
    """Adds the model's pre-game view (ratings built only from earlier games) to the recap. bt: the walk-forward test table."""
    rc["model"] = None
    try:
        if bt is None or not len(bt):
            return rc
        r = bt[(bt["Season"] == rc["season"]) & (bt["Week"] == rc["week"]) & (bt["Home"] == rc["home"]) & (bt["Away"] == rc["away"])]
        if len(r):
            r = r.iloc[0]
            rc["model"] = {"p_home": float(r["p_home"]), "pred_m": float(r["pred_m"]), "pred_total": float(r["mu_h"] + r["mu_a"])}
    except Exception:
        rc["model"] = None
    return rc


def _side(team, line_for_team):
    return f"{team} PK" if abs(line_for_team) < 0.01 else f"{team} {line_for_team:+g}"


def bet_rows(rc):
    """Rows of (label, market, model, result, verdict) comparing the posted line, the model and what happened."""
    home, away, hs, as_ = rc["home"], rc["away"], rc["hs"], rc["as"]
    act = hs - as_
    m = rc.get("model")
    rows = []
    mp = rc.get("mkt_p_home")
    w = rc.get("winner")
    if mp is not None or m is not None:
        def fav(p):
            return (home, p) if p >= 0.5 else (away, 1 - p)
        mk = "-" if mp is None else "{} {:.0f}%".format(fav(mp)[0], fav(mp)[1] * 100)
        md = "-" if m is None else "{} {:.0f}%".format(fav(m["p_home"])[0], fav(m["p_home"])[1] * 100)
        mv = None if (m is None or w is None) else ((fav(m["p_home"])[0] == w))
        kv = None if (mp is None or w is None) else ((fav(mp)[0] == w))
        rows.append(("Winner", mk, md, f"{w} won" if w else "Tie", mv, kv))
    sp = rc.get("spread")
    if sp is not None:
        mline = _side(home, -sp) if sp >= 0 else _side(away, sp)
        cover = act - sp
        cov_team = None if cover == 0 else (home if cover > 0 else away)
        res = ("Push" if cover == 0 else f"{cov_team} covered") + f" ({(home + ' by ' + str(act)) if act > 0 else ((away + ' by ' + str(-act)) if act < 0 else 'tie')})"
        md, mv = "-", None
        if m is not None:
            lean_home = m["pred_m"] > sp
            side = _side(home, -sp) if lean_home else _side(away, sp)
            proj = f"{home if m['pred_m'] >= 0 else away} by {abs(m['pred_m']):.1f}"
            md = f"Projects {proj}; takes {side}"
            mv = None if cover == 0 else ((lean_home and cover > 0) or ((not lean_home) and cover < 0))
        rows.append(("Spread", mline, md, res, mv, None))
    tot = rc.get("total")
    if tot is not None:
        t = hs + as_
        res = f"{t} points: " + ("push" if t == tot else ("over" if t > tot else "under"))
        md, mv = "-", None
        if m is not None and abs(m["pred_total"] - tot) >= 0.05:
            lean_over = m["pred_total"] > tot
            md = f"Projects {m['pred_total']:.1f}; takes the {'over' if lean_over else 'under'}"
            mv = None if t == tot else ((lean_over and t > tot) or ((not lean_over) and t < tot))
        rows.append(("Total", f"{tot:g}", md, res, mv, None))
    return rows


# ---- the page sections -----------------------------------------------------------------------------
def _mark(v):
    return "" if v is None else (' <span class="rc-ok">&#10003;</span>' if v else ' <span class="rc-no">&#10007;</span>')


def bet_html(rc):
    rows = bet_rows(rc)
    if not rows:
        return ""
    esc = _html.escape
    body = "".join(f"<tr><td>{esc(a)}</td><td>{esc(b)}{_mark(kv)}</td><td>{esc(c)}{_mark(mv)}</td><td>{esc(d)}</td></tr>" for a, b, c, d, mv, kv in rows)
    note = ""
    m = rc.get("model")
    if m is not None and rc.get("spread") is not None:
        act = rc["hs"] - rc["as"]
        note = (f'<p class="rc-p rc-dim" style="font-size:.82rem">Final margin ({esc(rc["home"])} minus {esc(rc["away"])}): {act:+d}. The model missed it by {abs(act - m["pred_m"]):.1f} points; the line missed it by {abs(act - rc["spread"]):.1f}.</p>')
    cap = ('<p class="rc-p rc-dim" style="font-size:.78rem">Model = the simulator\'s team ratings built only from games played before this one (no injury or lineup changes). It is a fair look back, not a pick you saved. '
           'Check marks show who was right.</p>' if m is not None else "")
    return ('<div class="rc-h">Betting recap</div><div class="rc-scroll"><table class="rc-tbl"><tr><th></th><th>Market</th><th>Model</th><th>What happened</th></tr>' + body + "</table></div>" + note + cap)


def drives_html(rc):
    dr = rc.get("drives") or []
    if not dr:
        return ""
    esc = _html.escape
    rows = []
    lastq = None
    for d in dr:
        cl = {"good": "rc-td", "fg": "rc-fg", "bad": "rc-to", "dim": "rc-dim"}[d["kind"]]
        qtxt = f"Q{d['q']}" if d["q"] < 5 else "OT"
        if qtxt != lastq:
            rows.append(f'<tr class="rc-qr"><td colspan="6">{qtxt}</td></tr>')
            lastq = qtxt
        rows.append(f'<tr><td><span style="color:{card_color(d["team"])}">&#9679;</span> <b>{esc(d["team"])}</b></td><td class="{cl}">{esc(d["res"])}</td>'
                    f'<td>{esc(d["start"])}<small> {esc(d["how"])}</small></td><td>{d["plays"]}-{d["yds"]}</td><td>{esc(d["top"])}</td><td>{d["a"]}-{d["h"]}</td></tr>')
    return ('<details class="rc-dr"><summary>Drive summary (' + str(len(dr)) + ' drives)</summary><div class="rc-scroll"><table class="rc-tbl rc-drt"><tr><th>Team</th><th>Result</th><th>Started</th><th>Plays-yds</th><th>Time</th>'
            f'<th>Score {esc(rc["away"])}-{esc(rc["home"])}</th></tr>' + "".join(rows) + "</table></div></details>")


def recap_parts(rc, stars, lines, results):
    """The recap as separate pieces, so the app can put 'watch this play' buttons between them."""
    esc = _html.escape
    home, away, hs, as_ = rc["home"], rc["away"], rc["hs"], rc["as"]
    ca, ch = card_color(away), card_color(home)
    wa, wh = ("", "rc-dim") if as_ > hs else (("rc-dim", "") if hs > as_ else ("", ""))
    tag = ("Final / OT" if rc["ot"] else "Final")
    top = [f'<div class="g7card g7hero" style="background:linear-gradient(100deg,{ca}d9 0%,#0f172a 46%,#0f172a 54%,{ch}d9 100%)">'
           f'<div class="g7top"><span>{esc(tag)} · {esc(week_label(rc["week"]))}</span><span>{esc(rc["date"])}</span></div>'
           f'<div class="g7row"><div class="g7team {wa}">{esc(away)}<div class="rc-score">{as_}</div></div><div class="g7at">@</div><div class="g7team r {wh}">{esc(home)}<div class="rc-score">{hs}</div></div></div>']
    if rc.get("quarters"):
        hd = "".join(f"<th>{esc(q['q'])}</th>" for q in rc["quarters"])
        top.append(f'<table class="rc-q"><tr><th></th>{hd}<th>T</th></tr><tr><td>{esc(away)}</td>' + "".join(f"<td>{q['a']}</td>" for q in rc["quarters"]) + f"<td>{as_}</td></tr>"
                   f'<tr><td>{esc(home)}</td>' + "".join(f"<td>{q['h']}</td>" for q in rc["quarters"]) + f"<td>{hs}</td></tr></table>")
    lr = line_result(rc)
    if lr:
        top.append(f'<div class="g7sub">{esc(lr)}</div>')
    top.append("</div>")
    top.append('<div class="rc-h">The story</div>' + "".join(f'<p class="rc-p">{esc(s)}</p>' for s in lines))
    swings, swings_head, bottom = [], "", []
    if not rc["has_pbp"]:
        top.append('<p class="rc-p rc-dim">Play-by-play for this game has not been published yet (it usually posts the next morning). Win probability, swing plays, drives, team stats and top performers will fill in then.</p>')
        top.append(bet_html(rc))
    else:
        if rc.get("why"):
            top.append(f'<div class="rc-h">Why {esc(rc["winner"] or "")} won</div><ul class="rc-why">' + "".join(f"<li>{esc(s)}</li>" for s in rc["why"]) + "</ul>")
        svg = _wp_svg(rc)
        if svg:
            top.append('<div class="rc-h">How the win chance moved</div>' + svg)
        top.append(bet_html(rc))
        st_ = rc["stats"]
        rows = []
        for lab, k, fmt in (("Total yards", "yards", lambda v: f"{v:.0f}"), ("Rushing yards", "rush", lambda v: f"{v:.0f}"), ("Passing yards (net)", "pass", lambda v: f"{v:.0f}"),
                            ("First downs", "first", lambda v: f"{v}"), ("Third downs", "third", lambda v: f"{v[0]}/{v[1]}"), ("Giveaways", "giveaways", lambda v: f"{v}"),
                            ("Sacks taken", "sacks", lambda v: f"{v}"), ("Penalties", "pen", lambda v: f"{v[0]}-{v[1]}")):
            rows.append(f'<div class="rc-st"><span>{fmt(st_[away][k])}</span><b>{lab}</b><span style="text-align:left">{fmt(st_[home][k])}</span></div>')
        top.append(f'<div class="rc-h">Team stats · {esc(away)} left, {esc(home)} right</div>' + "".join(rows))
        if rc.get("swings"):
            swings_head = '<div class="rc-h">Biggest swings</div>'
            for s in rc["swings"]:
                _okp = s.get("pt") in ("run", "pass", "punt", "field_goal", "extra_point", "qb_kneel", "qb_spike")
                swings.append((f'<div class="rc-sw" style="border-left-color:{card_color(s["team"])}"><b>{esc(s["q"])} {esc(s["t"])}</b> · +{s["pts"]:.0f}% win chance for {esc(s["team"])}<small>{esc(s["text"])}</small></div>', s.get("pid") if _okp else None))
        bottom.append(drives_html(rc))
        if stars:
            meds = ["#facc15", "#cbd5e1", "#f59e0b"]
            bottom.append('<div class="rc-h">Players of the game</div><div class="g7grid">' + "".join(
                f'<div class="g7card" style="background:linear-gradient(120deg,{card_color(s["team"])}d9 0%,#0f172a 75%)"><div class="g7top"><span style="color:{meds[i]}">&#9733; STAR {i + 1}</span><span>{esc(s["team"])}</span></div>'
                f'<div class="g7row"><div class="g7team" style="font-size:1.25rem">{esc(str(s["name"]))}</div></div><div class="g7sub">{esc(s["line"])}</div></div>' for i, s in enumerate(stars)) + "</div>")
    if results:
        bottom.append('<div class="rc-h">Your results</div>' + "".join(f'<p class="rc-p">{esc(s)}</p>' for s in results))
    return {"top": "".join(top), "swings_head": swings_head, "swings": swings, "bottom": "".join(bottom)}


def recap_html(rc, stars, lines, results):
    p = recap_parts(rc, stars, lines, results)
    return p["top"] + p["swings_head"] + "".join(c for c, _ in p["swings"]) + p["bottom"]


# ---- share picture and text -------------------------------------------------------------------------
_FONTS = {}
_FP = {True: ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
              "DejaVuSans-Bold.ttf", "arialbd.ttf", "/System/Library/Fonts/Supplemental/Arial Bold.ttf", "C:/Windows/Fonts/arialbd.ttf"],
       False: ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
               "DejaVuSans.ttf", "arial.ttf", "/System/Library/Fonts/Supplemental/Arial.ttf", "C:/Windows/Fonts/arial.ttf"]}


def _font(size, bold=False):
    from PIL import ImageFont
    k = (size, bold)
    if k not in _FONTS:
        f = None
        for p in _FP[bool(bold)]:
            try:
                f = ImageFont.truetype(p, size)
                break
            except Exception:
                continue
        if f is None:
            try:
                f = ImageFont.load_default(size=size)
            except Exception:
                f = ImageFont.load_default()
        _FONTS[k] = f
    return _FONTS[k]


def _wrap(draw, text, font, width, max_lines=None):
    words, lines_, cur = str(text).split(), [], ""
    for wd in words:
        t = (cur + " " + wd).strip()
        if draw.textlength(t, font=font) <= width or not cur:
            cur = t
        else:
            lines_.append(cur)
            cur = wd
    if cur:
        lines_.append(cur)
    if max_lines and len(lines_) > max_lines:
        lines_ = lines_[:max_lines]
        last = lines_[-1]
        while last and draw.textlength(last + "...", font=font) > width:
            last = last[:-1]
        lines_[-1] = last.rstrip() + "..."
    return lines_


def _rgb(hexs):
    h = hexs.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def share_png(rc, lines, stars=None):
    """A picture of the recap that can be texted or posted. Returns PNG bytes."""
    from PIL import Image, ImageDraw
    import io
    W = 1080
    HMAX = 2000
    img = Image.new("RGB", (W, HMAX), (15, 23, 42))
    ca, ch = _rgb(card_color(rc["away"])), _rgb(card_color(rc["home"]))
    hero_h = 700 if rc.get("quarters") else 560
    xs = np.linspace(0, 1, W)
    wl = np.clip((0.46 - xs) / 0.46, 0, 1) * 0.85
    wr = np.clip((xs - 0.54) / 0.46, 0, 1) * 0.85
    base = np.array([15, 23, 42], dtype=float)
    row = base[None, :] * (1 - wl - wr)[:, None] + np.array(ca, dtype=float)[None, :] * wl[:, None] + np.array(ch, dtype=float)[None, :] * wr[:, None]
    img.paste(Image.fromarray(np.repeat(row[None, :, :], hero_h, axis=0).astype("uint8")), (0, 0))
    d = ImageDraw.Draw(img, "RGBA")
    white, dim, soft = (255, 255, 255), (148, 163, 184), (226, 232, 240)
    d.text((56, 44), "NFL SIMULATOR", font=_font(30, True), fill=(203, 213, 225))
    right = f"{week_label(rc['week'])}  |  {'Final / OT' if rc['ot'] else 'Final'}"
    d.text((W - 56, 44), right, font=_font(30, True), fill=(203, 213, 225), anchor="ra")
    wa = white if rc["as"] >= rc["hs"] else dim
    wh = white if rc["hs"] >= rc["as"] else dim
    d.text((70, 140), rc["away"], font=_font(112, True), fill=wa)
    d.text((W - 70, 140), rc["home"], font=_font(112, True), fill=wh, anchor="ra")
    d.text((70, 270), str(rc["as"]), font=_font(250, True), fill=wa)
    d.text((W - 70, 270), str(rc["hs"]), font=_font(250, True), fill=wh, anchor="ra")
    d.text((W // 2, 420), "@", font=_font(70, True), fill=(203, 213, 225), anchor="mm")
    if rc.get("date"):
        d.text((W // 2, 500), rc["date"], font=_font(28), fill=(203, 213, 225), anchor="mm")
    y = hero_h
    if rc.get("quarters"):
        qs = rc["quarters"]
        cols = len(qs) + 1
        x0, label_w = 56, 150
        cw = (W - 112 - label_w) / cols
        ty = 560
        d.rounded_rectangle((40, ty - 12, W - 40, ty + 118), radius=18, fill=(8, 12, 24, 150))
        for j, qd in enumerate(qs + [{"q": "T"}]):
            d.text((x0 + label_w + cw * j + cw / 2, ty + 8), qd["q"], font=_font(28, True), fill=dim, anchor="ma")
        for r_i, (tm, key, tot) in enumerate(((rc["away"], "a", rc["as"]), (rc["home"], "h", rc["hs"]))):
            yy = ty + 44 + r_i * 38
            d.text((x0, yy), tm, font=_font(30, True), fill=soft)
            for j, qd in enumerate(qs):
                d.text((x0 + label_w + cw * j + cw / 2, yy), str(qd[key]), font=_font(30), fill=soft, anchor="ma")
            d.text((x0 + label_w + cw * len(qs) + cw / 2, yy), str(tot), font=_font(30, True), fill=white, anchor="ma")
    y += 40
    pad = 56
    body = _font(37)
    for s in _wrap(d, " ".join(lines[:3]), body, W - 2 * pad, 6):
        d.text((pad, y), s, font=body, fill=soft)
        y += 52
    y += 24
    if rc.get("wp"):
        box_h = 190
        d.rounded_rectangle((pad, y, W - pad, y + box_h), radius=16, fill=(17, 28, 51))
        pts = rc["wp"] + [rc["wp_end"]]
        n = len(pts) - 1
        x1, x2, y1, y2 = pad + 10, W - pad - 10, y + 18, y + box_h - 18
        mid = (y1 + y2) / 2
        xy = [(x1 + (x2 - x1) * i / max(n, 1), y2 - v * (y2 - y1)) for i, v in enumerate(pts)]
        for sign, col in ((-1, ch), (1, ca)):
            poly = [(x1, mid)] + [(px, min(py, mid) if sign < 0 else max(py, mid)) for px, py in xy] + [(x2, mid)]
            d.polygon(poly, fill=col + (110,))
        d.line((x1, mid, x2, mid), fill=(148, 163, 184, 140), width=2)
        d.line(xy, fill=(248, 250, 252), width=4, joint="curve")
        d.text((x1 + 6, y1 - 4), f"{rc['home']} win chance", font=_font(22), fill=(203, 213, 225))
        d.text((x1 + 6, y2 - 22), f"{rc['away']}", font=_font(22), fill=(203, 213, 225))
        y += box_h + 30
    why = rc.get("why") or []
    if why:
        d.text((pad, y), f"WHY {rc['winner']} WON", font=_font(28, True), fill=(250, 204, 21))
        y += 46
        f2 = _font(33)
        for s in why[:2]:
            ls = _wrap(d, s, f2, W - 2 * pad - 36, 3)
            d.text((pad, y), "-", font=f2, fill=(250, 204, 21))
            for t in ls:
                d.text((pad + 36, y), t, font=f2, fill=soft)
                y += 44
            y += 8
        y += 14
    if stars:
        d.text((pad, y), "PLAYERS OF THE GAME", font=_font(28, True), fill=(250, 204, 21))
        y += 46
        f3 = _font(31)
        for s in stars[:3]:
            full = f"{s['name']} ({s['team']}): {s['line']}"
            short = f"{s['name']} ({s['team']}): {str(s['line']).split(' | ')[0]}"
            t = full if d.textlength(full, font=f3) <= W - 2 * pad else _wrap(d, short, f3, W - 2 * pad, 1)[0]
            d.text((pad, y), t, font=f3, fill=soft)
            y += 44
        y += 14
    y += 20
    d.text((W // 2, y), "Made with my NFL Simulator", font=_font(26), fill=(100, 116, 139), anchor="ma")
    y += 70
    img = img.crop((0, 0, W, max(min(y, HMAX), 1080)))
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def share_text(rc, lines, stars=None):
    w = rc.get("winner")
    head = f"{rc['away']} {rc['as']}, {rc['home']} {rc['hs']} ({'Final/OT' if rc['ot'] else 'Final'}, {week_label(rc['week'])})"
    out = [head] + list(lines[:3])
    if rc.get("why"):
        out.append(f"Why {w} won: " + " ".join(rc["why"][:2]))
    if stars:
        out.append("Top performers: " + "; ".join(f"{s['name']} ({s['team']}) {s['line']}" for s in stars[:2]))
    return "\n".join(out)


# ---- v14: charts, Today tab, My team page ---------------------------------------------------------------
import altair as alt

BLUE, ORANGE, GREY, GOLD = "#3b82f6", "#f97316", "#64748b", "#f59e0b"


def show_chart(ch):
    try:
        st.altair_chart(ch, width="stretch")
    except TypeError:
        st.altair_chart(ch, use_container_width=True)


def _clean_axis(c):
    return c.configure_axis(labelFontSize=11, titleFontSize=11).configure_legend(labelFontSize=11, titleFontSize=11, orient="bottom")


# ---- data for the league charts -----------------------------------------------------------------------
@st.cache_data(show_spinner="Building the power rankings trend...")
def power_trend(_sched, season, decay, alpha, version):
    """Each team's rating (points better than an average team) after every week of the season, using only games played up to that week."""
    s = _sched.dropna(subset=["home_score", "away_score"]).copy().sort_values(["season", "week"]).reset_index(drop=True)
    teams = sorted(set(s["home_team"]) | set(s["away_team"]))
    tidx = {t: i for i, t in enumerate(teams)}
    n, m = len(teams), len(s)
    hi, ai = s["home_team"].map(tidx).values, s["away_team"].map(tidx).values
    hfa = np.where(s["location"].astype(str).str.lower().eq("neutral"), 0, 1) if "location" in s.columns else np.ones(m)
    r = np.arange(m)
    X = np.zeros((2 * m, 2 * n + 1))
    X[r, hi] = 1
    X[r, n + ai] = 1
    X[r, -1] = hfa
    X[m + r, ai] = 1
    X[m + r, n + hi] = 1
    X[m + r, -1] = -hfa
    y = np.concatenate([s["home_score"].values, s["away_score"].values]).astype(float)
    key = (s["season"].astype(int) * 100 + s["week"].astype(int)).values
    rows = []
    for wk in sorted(int(w) for w in s[s["season"] == season]["week"].unique()):
        train = key <= int(season) * 100 + wk
        if train.sum() < 300:
            continue
        w = np.where(train, decay ** (int(season) - s["season"].values), 0.0)
        model = Ridge(alpha=alpha).fit(X, y, sample_weight=np.tile(w, 2))
        c = model.coef_
        for t in teams:
            rows.append({"Team": t, "Week": wk, "Rating": float(c[tidx[t]] - c[n + tidx[t]])})
    df = pd.DataFrame(rows)
    if len(df):
        df["Rank"] = df.groupby("Week")["Rating"].rank(ascending=False, method="first").astype(int)
    return df


@st.cache_data(show_spinner=False)
def team_epa_table(_pbp, season, n_final):
    """Offense and defense expected points added per play for every team this season (rush and pass plays)."""
    if _pbp is None or "epa" not in _pbp.columns:
        return None
    d = _pbp[_pbp["play_type"].isin(["run", "pass"]) & _pbp["epa"].notna()]
    if len(d) < 500:
        return None
    off = d.groupby("posteam")["epa"].agg(["mean", "count"])
    dfn = d.groupby("defteam")["epa"].mean()
    t = pd.DataFrame({"Team": off.index, "Offense": off["mean"].values, "Defense": dfn.reindex(off.index).values, "Plays": off["count"].values}).dropna()
    t["Net"] = t["Offense"] - t["Defense"]
    return t.reset_index(drop=True)


# ---- league charts ------------------------------------------------------------------------------------
def eff_chart(tbl, hi):
    hi = list(hi)
    tbl = tbl.copy()
    tbl["On"] = tbl["Team"].isin(hi)
    mx, my = float(tbl["Offense"].mean()), float(tbl["Defense"].mean())
    x = alt.X("Offense:Q", title="Offense: expected points added per play (right = better)", scale=alt.Scale(zero=False))
    y = alt.Y("Defense:Q", title="Defense: EPA allowed per play (up = better)", scale=alt.Scale(reverse=True, zero=False))
    col = alt.condition(alt.datum.On, alt.value(GOLD), alt.value(GREY))
    tip = [alt.Tooltip("Team:N"), alt.Tooltip("Offense:Q", format="+.3f"), alt.Tooltip("Defense:Q", format="+.3f"), alt.Tooltip("Net:Q", format="+.3f", title="Offense minus defense")]
    pts = alt.Chart(tbl).mark_circle(size=90).encode(x=x, y=y, color=col, tooltip=tip)
    txt = alt.Chart(tbl).mark_text(dy=-10, fontSize=10, fontWeight="bold").encode(x=x, y=y, text="Team:N", color=col)
    vr = alt.Chart(pd.DataFrame({"v": [mx]})).mark_rule(strokeDash=[4, 4], color="#94a3b8").encode(x="v:Q")
    hr = alt.Chart(pd.DataFrame({"v": [my]})).mark_rule(strokeDash=[4, 4], color="#94a3b8").encode(y="v:Q")
    return _clean_axis((vr + hr + pts + txt).properties(height=420))


def trend_chart(df, hi):
    hi = list(hi)
    others = df[~df["Team"].isin(hi)]
    mine = df[df["Team"].isin(hi)]
    x = alt.X("Week:Q", title="Week", axis=alt.Axis(tickMinStep=1, format="d"))
    y = alt.Y("Rating:Q", title="Points better than an average team", scale=alt.Scale(zero=False))
    base = alt.Chart(others).mark_line(color="#94a3b8", opacity=0.30, strokeWidth=1).encode(x=x, y=y, detail="Team:N", tooltip=["Team:N", alt.Tooltip("Rating:Q", format="+.1f"), "Rank:Q"])
    layers = [base]
    if len(mine):
        dom = sorted(set(mine["Team"]))
        rng_ = [card_color(t_) if card_color(t_).lower() not in ("#0b1f33",) else GOLD for t_ in dom]
        sc = alt.Scale(domain=dom, range=[GOLD if i == 0 else c_ for i, c_ in enumerate(rng_)] if len(dom) == 1 else rng_)
        ln = alt.Chart(mine).mark_line(strokeWidth=3, point=True).encode(x=x, y=y, color=alt.Color("Team:N", scale=sc, legend=alt.Legend(title=None)), tooltip=["Team:N", "Week:Q", alt.Tooltip("Rating:Q", format="+.1f"), alt.Tooltip("Rank:Q", title="Power rank")])
        layers.append(ln)
    return _clean_axis(alt.layer(*layers).properties(height=360))


def cum_epa_df(pg, home, away):
    """Running total of expected points added by each offense, by minute of the game."""
    if pg is None or "epa" not in pg.columns:
        return None
    d = pg[pg["play_type"].isin(["run", "pass"]) & pg["posteam"].isin([home, away])].copy()
    if d["epa"].notna().sum() < 20:
        return None
    secs = d["time"].map(_mmss).astype(float)
    q = pd.to_numeric(d["qtr"], errors="coerce").fillna(1).astype(float)
    d["t"] = np.where(q <= 4, (q - 1) * 900 + (900 - secs), 3600 + (q - 5) * 600 + (600 - secs)) / 60.0
    rows = [{"t": 0.0, "Team": home, "cum": 0.0}, {"t": 0.0, "Team": away, "cum": 0.0}]
    for tm in (away, home):
        sub = d[d["posteam"] == tm]
        cum = sub["epa"].fillna(0).cumsum().to_numpy()
        for tt, cc in zip(sub["t"].to_numpy(), cum):
            rows.append({"t": float(tt), "Team": tm, "cum": float(cc)})
    return pd.DataFrame(rows)


def cum_epa_chart(df, home, away):
    sc = alt.Scale(domain=[away, home], range=[ORANGE, BLUE])
    ln = alt.Chart(df).mark_line(interpolate="step-after", strokeWidth=3).encode(
        x=alt.X("t:Q", title="Game minute", scale=alt.Scale(domain=[0, max(60, float(df["t"].max()))]), axis=alt.Axis(values=[0, 15, 30, 45, 60])),
        y=alt.Y("cum:Q", title="Cumulative expected points added"), color=alt.Color("Team:N", scale=sc, legend=alt.Legend(title=None)),
        tooltip=["Team:N", alt.Tooltip("t:Q", title="Minute", format=".0f"), alt.Tooltip("cum:Q", title="Cumulative EPA", format="+.1f")])
    zero = alt.Chart(pd.DataFrame({"v": [0]})).mark_rule(color="#94a3b8", strokeDash=[3, 3]).encode(y="v:Q")
    return _clean_axis(alt.layer(zero, ln).properties(height=260))


_KCOL = {"good": "#16a34a", "fg": "#84cc16", "dim": "#94a3b8", "bad": "#dc2626"}


def drive_chart(drives, team):
    d = pd.DataFrame([x for x in drives if x["team"] == team])
    if d.empty:
        return None
    d["Result"] = d["res"]
    d["color"] = d["kind"].map(_KCOL)
    d["#"] = np.arange(1, len(d) + 1)
    d["label"] = d["q"].map(lambda q: f"Q{q}" if q < 5 else "OT")
    return alt.Chart(d).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
        x=alt.X("#:O", title=f"{team} drives, in order", axis=alt.Axis(labelAngle=0)), y=alt.Y("yds:Q", title="Yards"),
        color=alt.Color("color:N", scale=None), tooltip=[alt.Tooltip("label:N", title="Quarter"), "Result:N", alt.Tooltip("yds:Q", title="Yards"), alt.Tooltip("plays:Q", title="Plays"), alt.Tooltip("start:N", title="Started"), alt.Tooltip("top:N", title="Time")]).properties(height=170)


def margin_chart(dist, h, a, spread):
    d = pd.DataFrame({"m": dist.index.astype(int), "pct": dist.values.astype(float)})
    if spread is not None:
        d["side"] = np.where(d["m"] > spread, f"{h} covers", np.where(d["m"] < spread, f"{a} covers", "Push"))
        dom = [f"{h} covers", f"{a} covers", "Push"]
    else:
        d["side"] = np.where(d["m"] > 0, f"{h} wins", np.where(d["m"] < 0, f"{a} wins", "Tie"))
        dom = [f"{h} wins", f"{a} wins", "Tie"]
    bars = alt.Chart(d).mark_bar().encode(x=alt.X("m:Q", title=f"Final margin (positive = {h} wins)", scale=alt.Scale(domain=[-40, 40])), y=alt.Y("pct:Q", title="% of simulations"),
                                          color=alt.Color("side:N", scale=alt.Scale(domain=dom, range=[BLUE, ORANGE, GREY]), legend=alt.Legend(title=None)),
                                          tooltip=[alt.Tooltip("m:Q", title="Margin"), alt.Tooltip("pct:Q", title="% of sims", format=".1f"), "side:N"])
    layers = [bars]
    if spread is not None:
        rl = alt.Chart(pd.DataFrame({"v": [float(spread)], "t": [f"Line: {h} {-spread:+g}" if spread != 0 else "Pick'em"]}))
        layers.append(rl.mark_rule(color="#facc15", strokeWidth=2).encode(x="v:Q"))
        layers.append(rl.mark_text(color="#ca8a04", dy=-6, align="left", dx=4, fontSize=11, fontWeight="bold", baseline="top").encode(x="v:Q", y=alt.value(2), text="t:N"))
    return _clean_axis(alt.layer(*layers).properties(height=250))


def total_chart(tot, h, a, line):
    t = np.clip(np.asarray(tot).astype(int), 10, 90)
    vc = pd.Series(t).value_counts(normalize=True).sort_index().reindex(range(10, 91), fill_value=0) * 100
    d = pd.DataFrame({"pts": vc.index.astype(int), "pct": vc.values})
    if line is not None:
        d["side"] = np.where(d["pts"] > line, "Over", np.where(d["pts"] < line, "Under", "Push"))
        dom = ["Over", "Under", "Push"]
    else:
        d["side"] = "Total points"
        dom = ["Total points"]
    bars = alt.Chart(d).mark_bar().encode(x=alt.X("pts:Q", title="Combined points", scale=alt.Scale(domain=[10, 90])), y=alt.Y("pct:Q", title="% of simulations"),
                                          color=alt.Color("side:N", scale=alt.Scale(domain=dom, range=([GOLD, BLUE, GREY] if line is not None else [BLUE])), legend=alt.Legend(title=None)),
                                          tooltip=[alt.Tooltip("pts:Q", title="Points"), alt.Tooltip("pct:Q", format=".1f", title="% of sims"), "side:N"])
    layers = [bars]
    if line is not None:
        rl = alt.Chart(pd.DataFrame({"v": [float(line)], "t": [f"Line: {line:g}"]}))
        layers.append(rl.mark_rule(color="#facc15", strokeWidth=2).encode(x="v:Q"))
        layers.append(rl.mark_text(color="#ca8a04", dy=-6, align="left", dx=4, fontSize=11, fontWeight="bold", baseline="top").encode(x="v:Q", y=alt.value(2), text="t:N"))
    return _clean_axis(alt.layer(*layers).properties(height=220))


def league_charts(pbp_tbl, trend, hi, key):
    """Both league charts, with a picker for which teams to highlight."""
    teams_all = sorted(set(trend["Team"])) if trend is not None and len(trend) else (sorted(pbp_tbl["Team"]) if pbp_tbl is not None else [])
    hi = st.multiselect("Highlight teams", teams_all, default=[t_ for t_ in hi if t_ in teams_all], key=f"lc_hi_{key}")
    st.markdown("**Who is actually good: offense vs defense**")
    if pbp_tbl is None:
        st.caption("Play-by-play data is not available right now.")
    else:
        show_chart(eff_chart(pbp_tbl, hi))
        st.caption("Each dot is a team this season, using expected points added (EPA) per rush or pass play. The top-right corner is the best: good offense and good defense. Dashed lines mark the league average.")
    st.markdown("**Power rankings over time**")
    if trend is None or trend.empty:
        st.caption("Not enough games yet.")
    else:
        show_chart(trend_chart(trend, hi))
        last = trend[trend["Week"] == trend["Week"].max()].sort_values("Rank")
        st.caption("Each line is a team's rating after that week: how many points better than an average team it is expected to be, built only from games played up to then. Grey lines are the rest of the league. "
                   "Top 5 now: " + ", ".join(f"{r_['Team']} ({r_['Rating']:+.1f})" for r_ in last.head(5).to_dict("records")) + ".")
    return hi


# ---- Today and My team -------------------------------------------------------------------------------
V14_CSS = """
<style>
.mt-chips{display:flex;gap:.35rem;flex-wrap:wrap;margin:.3rem 0 .6rem}
.mt-chip{padding:.18rem .55rem;border-radius:8px;font-size:.78rem;font-weight:700;border:1px solid rgba(148,163,184,.4)}
.mt-W{background:rgba(22,163,74,.16);color:#16a34a;border-color:rgba(22,163,74,.45)}
.mt-L{background:rgba(220,38,38,.14);color:#dc2626;border-color:rgba(220,38,38,.4)}
.mt-T{background:rgba(148,163,184,.2)}
.mt-stats{display:flex;gap:.6rem;flex-wrap:wrap;margin-top:.55rem}
.mt-stats div{background:rgba(2,6,23,.35);border-radius:10px;padding:.35rem .65rem;font-size:.78rem}
.mt-stats b{display:block;font-size:1.05rem}
.td-fin{border-left:4px solid #64748b;padding:.45rem .7rem;margin:.4rem 0;border-radius:6px;background:rgba(148,163,184,.12);font-size:.9rem}
.td-fin small{display:block;opacity:.8;margin-top:.15rem}
</style>
"""


def _ctx_slate(ctx, week, sims=2500):
    """The quick simulation of one week's unplayed games, reusing the Setup settings; kept for the session."""
    store = st.session_state.setdefault("slates14", {})
    key = (int(week), ctx["version"], int(bool(ctx["use_inj"])), int(bool(ctx["use_ros_eff"])), int(bool(ctx["use_style"])), sims)
    if key not in store:
        S_sl = ctx["S_all"] if (ctx["use_style"] and ctx["S_all"]) else None
        store[key] = run_slate(ctx["R"], S_sl, ctx["sched"], ctx["latest"], int(week), sims, ctx["qbs"], ctx["qbs0"], ctx["use_ros_eff"], ctx["inj_df"], ctx["use_inj"], set(ctx["weeks"]),
                               dict(ctx["SITU"], apply=ctx["use_situ"]))
        for k_ in list(store)[:-4]:
            del store[k_]
    return store[key]


def _card_from_row(r):
    return game_card_html(r["_away"], r["_home"], r["_p_home"], (r["_sim_t"] - r["_sim_m"]) / 2, (r["_sim_t"] + r["_sim_m"]) / 2, r.get("_spread"), r.get("_total"), r.get("_mkt_p"),
                          r.get("_qb_a"), r.get("_qb_h"), str(r.get("Date", "")), r.get("Rest & travel", ""))


def team_games(sched, season, team):
    g = sched[(sched["season"] == season) & ((sched["home_team"] == team) | (sched["away_team"] == team))].sort_values(["week", "gameday"])
    out = []
    for r in g.to_dict("records"):
        home = r["home_team"] == team
        done = pd.notna(r["home_score"]) and pd.notna(r["away_score"])
        pf, pa = (r["home_score"], r["away_score"]) if home else (r["away_score"], r["home_score"])
        res = None
        if done:
            res = "W" if pf > pa else ("L" if pf < pa else "T")
        out.append({"week": int(r["week"]), "opp": r["away_team"] if home else r["home_team"], "home": home, "done": done, "pf": int(pf) if done else None, "pa": int(pa) if done else None,
                    "res": res, "date": str(r.get("gameday", ""))[5:], "row": r})
    return out


def _quick_p(R, home, away, neutral):
    mu_h, mu_a = expected_points(R, home, away, neutral)
    return float(_phi((mu_h - mu_a) / 13.4))


def render_today(ctx):
    st.markdown(V14_CSS, unsafe_allow_html=True)
    sched, latest, teams = ctx["sched"], ctx["latest"], ctx["teams"]
    cur = sched[sched["season"] == latest]
    open_w = sorted(int(w) for w in cur[cur["home_score"].isna()]["week"].unique())
    fav = st.session_state.get("fav_team", ctx["fav_default"])
    follow = st.multiselect("Teams I follow", teams, key="follow_teams", help="Their games are listed first. Pick your main team on the My team tab; the choice is saved in this page's web address, so bookmark it to keep it.")
    try:
        st.query_params["follow"] = ",".join(follow)
    except Exception:
        pass
    prof = safe_profile(st.session_state.get("bet_profile", "me"))
    try:
        bets = load_bets(prof)
        ob = bets[bets["status"] == "open"] if len(bets) else bets
    except Exception:
        ob = pd.DataFrame()
    if not open_w:
        st.info("There are no unplayed games left on this season's schedule.")
        wk, sl = None, pd.DataFrame()
    else:
        wk = open_w[0]
        with st.spinner("Simulating this week's games..."):
            sl = _ctx_slate(ctx, wk)
    done_wk = cur[(cur["week"] == wk) & cur["home_score"].notna()] if wk is not None else cur.iloc[0:0]
    with st.container(key="kpis_today"):
        k = st.columns(4)
        k[0].metric("This week", week_label(wk) if wk is not None else "Season over")
        k[1].metric("Games left", f"{len(sl)}", help=f"{len(done_wk)} already final this week" if len(done_wk) else None)
        k[2].metric("Open bets", f"{len(ob)}")
        k[3].metric("At risk", f"${float(pd.to_numeric(ob['stake'], errors='coerce').sum()):,.0f}" if len(ob) else "$0")
    if wk is not None and len(sl):
        mine = [r for r in sl.to_dict("records") if r["_home"] in follow or r["_away"] in follow]
        st.subheader("Your teams this week")
        if mine:
            st.markdown('<div class="g7grid">' + "".join(_card_from_row(r) for r in mine) + "</div>", unsafe_allow_html=True)
        else:
            byes = [t_ for t_ in follow]
            st.caption("None of your teams has a game left this week" + (" (bye or already played)." if byes else ". Pick teams above."))
        wp = weekly_picks(sl)
        if wp:
            st.subheader("Picks of the week")
            st.markdown('<div class="g7grid">' + "".join(pick_card_html(k_, wp[k_]) for k_ in ("lock", "upset", "coin") if k_ in wp) + "</div>", unsafe_allow_html=True)
        gaps = sl[sl["_mkt_p"].notna()].copy() if "_mkt_p" in sl.columns else pd.DataFrame()
        if len(gaps):
            gaps["_gap"] = (gaps["_p_home"] - gaps["_mkt_p"]).abs()
            top = gaps.sort_values("_gap", ascending=False).head(3)
            st.subheader("Where the model and the market disagree most")
            for r in top.to_dict("records"):
                side = r["_home"] if r["_p_home"] > r["_mkt_p"] else r["_away"]
                ps = r["_p_home"] if side == r["_home"] else 1 - r["_p_home"]
                pm = r["_mkt_p"] if side == r["_home"] else 1 - r["_mkt_p"]
                st.markdown(f"- **{r['_away']} @ {r['_home']}**: the model gives {side} {ps * 100:.0f}% to win, the market {pm * 100:.0f}%.")
            st.caption("A big gap is a reason to look closer, not a bet on its own: the market knows things the model doesn't.")
        rest = [r for r in sl.to_dict("records") if r not in mine]
        if rest:
            with st.expander(f"All other games this week ({len(rest)})"):
                st.markdown('<div class="g7grid">' + "".join(_card_from_row(r) for r in rest) + "</div>", unsafe_allow_html=True)
    # games that just finished, with the first lines of their recap
    fin = cur[cur["home_score"].notna() & cur["away_score"].notna()].copy()
    if len(fin):
        fin["_gd"] = pd.to_datetime(fin["gameday"], errors="coerce")
        recent = fin.sort_values("_gd", ascending=False).head(4)
        st.subheader("Just finished")
        try:
            pbp = load_recap_pbp(int(latest), int(len(fin)))
        except Exception:
            pbp = None
        for g in recent.to_dict("records"):
            gp = pbp[pbp["game_id"] == g.get("game_id")] if pbp is not None and "game_id" in g else None
            try:
                rc = build_recap(g, gp)
                ln = recap_lines(rc)
                txt = " ".join(ln[:2])
                why = f"<small>{_html.escape(rc['why'][0])}</small>" if rc.get("why") else ""
                tag = " &#9889; upset" if rc["upset"] else ""
                st.markdown(f'<div class="td-fin"><b>{_html.escape(rc["away"])} {rc["as"]} @ {_html.escape(rc["home"])} {rc["hs"]}</b>{tag}<small>{_html.escape(txt)}</small>{why}</div>', unsafe_allow_html=True)
            except Exception:
                st.markdown(f'<div class="td-fin"><b>{g["away_team"]} {int(g["away_score"])} @ {g["home_team"]} {int(g["home_score"])}</b></div>', unsafe_allow_html=True)
        st.caption("The full previews, recaps, replays and share pictures are on the Game Center tab.")
    st.subheader("Your open bets")
    if len(ob):
        show = ob[["desc", "odds", "stake", "gameday"]].rename(columns={"desc": "Bet", "odds": "Odds", "stake": "Stake", "gameday": "Game day"})
        st.dataframe(show, hide_index=True)
    else:
        st.caption("No open bets right now. Place one on the Bets tab and it will show up here.")


def render_myteam(ctx):
    st.markdown(V14_CSS, unsafe_allow_html=True)
    st.markdown(RECAP_CSS, unsafe_allow_html=True)
    sched, latest, teams, R = ctx["sched"], ctx["latest"], ctx["teams"], ctx["R"]
    fav = st.selectbox("My team", teams, key="fav_team")
    try:
        st.query_params["team"] = fav
    except Exception:
        pass
    tg = team_games(sched, latest, fav)
    done = [x for x in tg if x["done"]]
    nxt = next((x for x in tg if not x["done"]), None)
    w_ = sum(1 for x in done if x["res"] == "W")
    l_ = sum(1 for x in done if x["res"] == "L")
    t_ = sum(1 for x in done if x["res"] == "T")
    rec = f"{w_}-{l_}" + (f"-{t_}" if t_ else "")
    pf = sum(x["pf"] for x in done)
    pa = sum(x["pa"] for x in done)
    streak = ""
    if done:
        last = done[-1]["res"]
        n = 0
        for x in reversed(done):
            if x["res"] == last:
                n += 1
            else:
                break
        streak = f"{last}{n}"
    try:
        trend = power_trend(sched, latest, ctx["decay"], ctx["alpha"], ctx["version"])
    except Exception:
        trend = None
    rk = rt = None
    if trend is not None and len(trend):
        lw = trend[trend["Week"] == trend["Week"].max()]
        r_ = lw[lw["Team"] == fav]
        if len(r_):
            rk, rt = int(r_["Rank"].iloc[0]), float(r_["Rating"].iloc[0])
    offs = sorted(teams, key=lambda t: -R["off"][t])
    defs = sorted(teams, key=lambda t: R["dfn"][t])
    col = card_color(fav)
    conf = "AFC" if fav in CONFS["AFC"] else "NFC"
    gp_ = max(len(done), 1)
    stats = [("Record", rec), ("Streak", streak or "-"), ("Points for / game", f"{pf / gp_:.1f}" if done else "-"), ("Points against / game", f"{pa / gp_:.1f}" if done else "-"),
             ("Offense rank", f"#{offs.index(fav) + 1}"), ("Defense rank", f"#{defs.index(fav) + 1}")]
    st.markdown(f'<div class="g7card g7hero" style="background:linear-gradient(110deg,{col}f0 0%,#0f172a 75%)"><div class="g7top"><span>{conf} &middot; {_html.escape(TEAM_DIV.get(fav, ""))}</span>'
                f'<span>{("Power rank #%d (%+.1f)" % (rk, rt)) if rk else ""}</span></div><div class="g7row"><div class="g7team" style="font-size:2.6rem">{fav}</div></div>'
                '<div class="mt-stats">' + "".join(f"<div>{lab}<b>{val}</b></div>" for lab, val in stats) + "</div></div>", unsafe_allow_html=True)
    if done:
        chips = "".join(f'<span class="mt-chip mt-{x["res"]}">{x["res"]} {x["pf"]}-{x["pa"]} {"vs" if x["home"] else "@"} {x["opp"]}</span>' for x in done[-5:])
        st.markdown(f'<div class="mt-chips">{chips}</div>', unsafe_allow_html=True)
    st.subheader("Next game")
    if nxt is None:
        st.info("No unplayed games left for this team this season.")
    else:
        try:
            with st.spinner("Simulating the next game..."):
                sl = _ctx_slate(ctx, nxt["week"])
            rr = [r for r in sl.to_dict("records") if r["_home"] == fav or r["_away"] == fav]
            if rr:
                st.markdown(_card_from_row(rr[0]).replace('class="g7card"', 'class="g7card g7hero"'), unsafe_allow_html=True)
            st.caption(f"{week_label(nxt['week'])}. Quick simulation with the Setup tab's settings; open the Game tab for the full simulation with lineups.")
        except Exception:
            st.write(f"{week_label(nxt['week'])}: {'vs' if nxt['home'] else '@'} {nxt['opp']}")
    if done:
        gl = done[-1]["row"]
        if st.session_state.get("mt_watch") == gl.get("game_id"):
            if st.button("Close the replay", key="mt_close"):
                st.session_state["mt_watch"] = None
                st.rerun()
            try:
                fin_n = int(len(sched[(sched["season"] == latest) & sched["home_score"].notna()]))
                pbp = load_recap_pbp(int(latest), fin_n)
                gp = pbp[pbp["game_id"] == gl.get("game_id")]
                html = build_replay_html(gl, gp, recap_names(ctx["pl"], len(ctx["pl"])), recap_pos(ctx["pl"], len(ctx["pl"])), jersey_numbers(ctx["ros_df"], (gl["home_team"], gl["away_team"])))
            except Exception:
                html = None
            if html:
                show_html(html, 1500)
            else:
                st.info("The play-by-play for that game isn't published yet (it usually posts the next morning).")
        elif st.button("▶ Watch their last game on the field", key="mt_watch_btn"):
            st.session_state["mt_watch"] = gl.get("game_id")
            st.rerun()
    st.subheader("Schedule")
    rows = []
    for x in tg:
        if x["done"]:
            rr_ = f"{x['res']} {x['pf']}-{x['pa']}"
            pr = ""
        else:
            h_, a_ = (fav, x["opp"]) if x["home"] else (x["opp"], fav)
            neutral = str(x["row"].get("location", "")).lower() == "neutral"
            ph = _quick_p(R, h_, a_, neutral)
            pr = f"{(ph if x['home'] else 1 - ph) * 100:.0f}%"
            rr_ = "to play"
        rows.append({"Week": x["week"], "Date": x["date"], "Opponent": ("vs " if x["home"] else "@ ") + x["opp"], "Result": rr_, "Win chance": pr})
    st.dataframe(pd.DataFrame(rows), hide_index=True, height=min(36 * (len(rows) + 1) + 3, 640))
    st.caption("Win chance for games still to play comes from the team ratings alone (no lineups), so it can differ a little from the Game tab.")
    st.subheader("Injuries")
    try:
        inj_df = ctx["inj_df"]
        wks = sorted(int(w) for w in inj_df["week"].dropna().unique()) if len(inj_df) else []
        wk_i = (max([w for w in wks if nxt is None or w <= nxt["week"]] or wks) if wks else None)
        im = inj_lookup(inj_df, fav, wk_i) if wk_i else {}
        if not im:
            st.caption("No injuries listed for this team on the latest report.")
        else:
            order = {"Out": 0, "Doubtful": 1, "Questionable": 2}
            lst = sorted(im.values(), key=lambda e: (order.get(e["status"], 3), str(e["pos"])))
            st.dataframe(pd.DataFrame([{"Player": e["name"], "Position": e["pos"], "Status": e["status"], "Injury": e["injury"]} for e in lst]), hide_index=True, height=min(36 * (len(lst) + 1) + 3, 420))
            st.caption(f"Injury report for week {wk_i}.")
    except Exception:
        st.caption("The injury report could not be read right now.")
    st.subheader("Where they stand in the league")
    try:
        pbp = load_recap_pbp(int(latest), int(len(sched[(sched['season'] == latest) & sched['home_score'].notna()])))
        tbl = team_epa_table(pbp, int(latest), int(len(sched[(sched['season'] == latest) & sched['home_score'].notna()])))
    except Exception:
        tbl = None
    show_chart_ok = True
    if tbl is not None:
        st.markdown("**Offense vs defense, all 32 teams**")
        show_chart(eff_chart(tbl, [fav]))
        r_ = tbl[tbl["Team"] == fav]
        if len(r_):
            ro = int((tbl["Offense"] > float(r_["Offense"].iloc[0])).sum()) + 1
            rd = int((tbl["Defense"] < float(r_["Defense"].iloc[0])).sum()) + 1
            st.caption(f"By EPA this season, {fav} is #{ro} on offense and #{rd} on defense (EPA = expected points added per rush or pass play). The ranks in the card at the top come from the team ratings, which also use past seasons and the strength of opponents, so they can differ.")
    if trend is not None and len(trend):
        st.markdown("**Power rating by week**")
        show_chart(trend_chart(trend, [fav]))
        st.caption("Your team in gold, the rest of the league in grey. Higher means a stronger team.")


# =====================================================================
# GAME CENTER (v15): previews written from the data
# =====================================================================
import zlib as _zlib

# extra play-by-play columns the written previews and recaps use (only the ones the data has are loaded)
RECAP3_COLS = ["week", "season_type", "kicker_player_id", "kicker_player_name", "td_team", "td_player_id", "td_player_name", "sack_player_id", "sack_player_name",
               "half_sack_1_player_id", "half_sack_2_player_id", "interception_player_id", "interception_player_name", "forced_fumble_player_1_player_id",
               "forced_fumble_player_1_player_name", "tackle_for_loss_1_player_id", "safety", "success", "fourth_down_converted", "fourth_down_failed", "return_yards",
               "touchdown", "yards_after_catch", "qb_dropback", "epa"]
for _c in RECAP3_COLS:
    if _c not in RECAP_PBP_COLS:
        RECAP_PBP_COLS.append(_c)

TEAM_CITY = {"ARI": "Arizona", "ATL": "Atlanta", "BAL": "Baltimore", "BUF": "Buffalo", "CAR": "Carolina", "CHI": "Chicago", "CIN": "Cincinnati", "CLE": "Cleveland", "DAL": "Dallas",
             "DEN": "Denver", "DET": "Detroit", "GB": "Green Bay", "HOU": "Houston", "IND": "Indianapolis", "JAX": "Jacksonville", "KC": "Kansas City", "LV": "Las Vegas",
             "LAC": "Los Angeles", "LA": "Los Angeles", "MIA": "Miami", "MIN": "Minnesota", "NE": "New England", "NO": "New Orleans", "NYG": "New York", "NYJ": "New York",
             "PHI": "Philadelphia", "PIT": "Pittsburgh", "SEA": "Seattle", "SF": "San Francisco", "TB": "Tampa Bay", "TEN": "Tennessee", "WAS": "Washington"}
TEAM_NICK = {"ARI": "Cardinals", "ATL": "Falcons", "BAL": "Ravens", "BUF": "Bills", "CAR": "Panthers", "CHI": "Bears", "CIN": "Bengals", "CLE": "Browns", "DAL": "Cowboys",
             "DEN": "Broncos", "DET": "Lions", "GB": "Packers", "HOU": "Texans", "IND": "Colts", "JAX": "Jaguars", "KC": "Chiefs", "LV": "Raiders", "LAC": "Chargers", "LA": "Rams",
             "MIA": "Dolphins", "MIN": "Vikings", "NE": "Patriots", "NO": "Saints", "NYG": "Giants", "NYJ": "Jets", "PHI": "Eagles", "PIT": "Steelers", "SEA": "Seahawks",
             "SF": "49ers", "TB": "Buccaneers", "TEN": "Titans", "WAS": "Commanders"}


def _city(t):
    return TEAM_CITY.get(t, t)


def _nick(t):
    return TEAM_NICK.get(t, t)


def _pv(seed, slot, options):
    """Picks one of several phrasings, the same way every time for the same game and slot, but differently from game to game."""
    return options[_zlib.crc32(f"{seed}|{slot}".encode()) % len(options)]


def _ord(n):
    n = int(n)
    if 10 <= n % 100 <= 20:
        return f"{n}th"
    return f"{n}" + {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")


def _and(items):
    items = [str(i) for i in items if i]
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def _pl(n, word, plural=None):
    return f"{n} {word if n == 1 else (plural or word + 's')}"


def _cap(s):
    s = str(s)
    return s[:1].upper() + s[1:]


def _rec(w, l, t=0):
    return f"{w}-{l}" + (f"-{t}" if t else "")


def _day_time(row):
    """('Sunday', '1:00 PM ET') from the schedule row."""
    day = tm = ""
    try:
        d = pd.to_datetime(row.get("gameday"), errors="coerce")
        if pd.notna(d):
            day = d.strftime("%A")
    except Exception:
        pass
    try:
        t = str(row.get("gametime") or "")
        if ":" in t:
            hh, mm = int(t.split(":")[0]), int(t.split(":")[1][:2])
            tm = f"{(hh % 12) or 12}:{mm:02d} {'PM' if hh >= 12 else 'AM'} ET"
    except Exception:
        pass
    return day, tm


# ---- team form, standings, efficiency ---------------------------------------------------------------
def team_form(sched, season, week, team):
    """Everything about how a team has played in the games before `week` this season."""
    s = sched[(sched["season"] == season) & (sched["week"] < week) & sched["home_score"].notna() & sched["away_score"].notna()
              & ((sched["home_team"] == team) | (sched["away_team"] == team))].sort_values(["week", "gameday"])
    rows = []
    for r in s.to_dict("records"):
        home = r["home_team"] == team
        pf, pa = (r["home_score"], r["away_score"]) if home else (r["away_score"], r["home_score"])
        sp, tot = _num(r.get("spread_line")), _num(r.get("total_line"))
        ats = ou = None
        if sp is not None:
            d = (pf - pa) - (sp if home else -sp)
            ats = "W" if d > 0 else ("L" if d < 0 else "P")
        if tot is not None:
            ou = "O" if pf + pa > tot else ("U" if pf + pa < tot else "P")
        rows.append({"week": int(r["week"]), "opp": r["away_team"] if home else r["home_team"], "home": home, "pf": int(pf), "pa": int(pa),
                     "res": "W" if pf > pa else ("L" if pf < pa else "T"), "ats": ats, "ou": ou, "div": bool(_n(r.get("div_game")))})
    n = len(rows)
    f = {"n": n, "rows": rows, "w": sum(1 for x in rows if x["res"] == "W"), "l": sum(1 for x in rows if x["res"] == "L"), "t": sum(1 for x in rows if x["res"] == "T")}
    f["pf"], f["pa"] = sum(x["pf"] for x in rows), sum(x["pa"] for x in rows)
    f["ppg"], f["papg"] = (f["pf"] / n, f["pa"] / n) if n else (0.0, 0.0)
    f["pct"] = (f["w"] + 0.5 * f["t"]) / n if n else 0.0
    st_n, st_t = 0, ""
    for x in reversed(rows):
        if st_t in ("", x["res"]):
            st_t = x["res"]
            st_n += 1
        else:
            break
    f["streak_t"], f["streak_n"] = st_t, st_n
    last = rows[-st_n:] if st_n else []
    f["streak_ppg"] = sum(x["pf"] for x in last) / len(last) if last else 0.0
    f["streak_papg"] = sum(x["pa"] for x in last) / len(last) if last else 0.0
    l4 = rows[-4:]
    f["l4"] = (sum(1 for x in l4 if x["res"] == "W"), sum(1 for x in l4 if x["res"] == "L"), len(l4))
    f["l4_str"] = "-".join(x["res"] for x in l4)
    for k, key in (("ats", "ats"), ("ou", "ou")):
        vals = [x[key] for x in rows if x[key]]
        f[k] = (vals.count("W" if k == "ats" else "O"), vals.count("L" if k == "ats" else "U"), vals.count("P"))
    def split(sel):
        sub = [x for x in rows if sel(x)]
        return (sum(1 for x in sub if x["res"] == "W"), sum(1 for x in sub if x["res"] == "L"), sum(1 for x in sub if x["res"] == "T"))
    f["home_rec"], f["away_rec"], f["div_rec"] = split(lambda x: x["home"]), split(lambda x: not x["home"]), split(lambda x: x["div"])
    one = [x for x in rows if abs(x["pf"] - x["pa"]) <= 8]
    f["one_score"] = (sum(1 for x in one if x["res"] == "W"), sum(1 for x in one if x["res"] == "L"))
    return f


def standings_table(sched, season, through_week):
    """Record and rank of every team after `through_week`: division rank, games behind, and rank among the conference's wild-card hopefuls."""
    s = sched[(sched["season"] == season) & (sched["week"] <= through_week) & sched["home_score"].notna() & sched["away_score"].notna()]
    if "game_type" in s.columns:
        s = s[s["game_type"] == "REG"]
    rec = {t: [0, 0, 0, 0.0] for t in TEAM_DIV}
    for r in s.itertuples(index=False):
        for tm, pf, pa in ((r.home_team, r.home_score, r.away_score), (r.away_team, r.away_score, r.home_score)):
            if tm in rec:
                x = rec[tm]
                x[0] += pf > pa
                x[1] += pf < pa
                x[2] += pf == pa
                x[3] += pf - pa
    df = pd.DataFrame([{"team": t, "w": int(v[0]), "l": int(v[1]), "t": int(v[2]), "pd": v[3]} for t, v in rec.items()])
    df["g"] = df["w"] + df["l"] + df["t"]
    df["pct"] = np.where(df["g"] > 0, (df["w"] + 0.5 * df["t"]) / df["g"].clip(lower=1), 0.0)
    df["div"] = df["team"].map(TEAM_DIV)
    df["conf"] = df["div"].str[:3]
    df = df.sort_values(["div", "pct", "pd"], ascending=[True, False, False])
    df["div_rank"] = df.groupby("div").cumcount() + 1
    lead = df[df["div_rank"] == 1].set_index("div")
    df["gb"] = [((lead.loc[d, "w"] - w) + (l - lead.loc[d, "l"])) / 2.0 for d, w, l in zip(df["div"], df["w"], df["l"])]
    df["lead_alone"] = False
    for d, g in df.groupby("div"):
        g = g.sort_values(["pct", "pd"], ascending=False)
        if len(g) > 1 and g.iloc[0]["pct"] > g.iloc[1]["pct"] + 1e-9:
            df.loc[g.index[0], "lead_alone"] = True
    nl = df[df["div_rank"] > 1].sort_values(["conf", "pct", "pd"], ascending=[True, False, False]).copy()
    nl["wc_rank"] = nl.groupby("conf").cumcount() + 1
    df["wc_rank"] = df["team"].map(dict(zip(nl["team"], nl["wc_rank"])))
    df = df.set_index("team")
    for c in ("AFC", "NFC"):
        sub = df[(df["conf"] == c) & (df["wc_rank"] == 3)]
        df.loc[df["conf"] == c, "wc3_w"] = float(sub["w"].iloc[0]) if len(sub) else 0.0
        df.loc[df["conf"] == c, "wc3_l"] = float(sub["l"].iloc[0]) if len(sub) else 0.0
    return df


def position_label(st_, team):
    """(kind, phrase) describing where a team sits in the playoff race. Kinds: lead, tied, wc, bubble, out, early."""
    if team not in st_.index:
        return "early", ""
    r = st_.loc[team]
    div = TEAM_DIV[team]
    if r["g"] < 4:
        return "early", ""
    if r["div_rank"] == 1:
        return ("lead", f"lead the {div}") if r["lead_alone"] else ("tied", f"are tied for first in the {div}")
    if r["wc_rank"] <= 3:
        return "wc", "hold a wild-card spot"
    gap = ((r["wc3_w"] - r["w"]) + (r["l"] - r["wc3_l"])) / 2.0
    gap_d = min(r["gb"], gap) if r["gb"] > 0 else gap
    gtxt = "half a game" if abs(gap_d - 0.5) < 0.01 else (f"{gap_d:g} games" if gap_d != 1 else "a game")
    if gap_d <= 1.5:
        return "bubble", f"are {gtxt} out of a playoff spot"
    return "out", f"are {gtxt} out of a playoff spot"


@st.cache_data(show_spinner=False)
def epa_tables(_pbp, season, week_lt, n_final):
    """Offense and defense expected points added per play (overall, passing and rushing) for every team in games before `week_lt`, with ranks (1 = best)."""
    if _pbp is None or "epa" not in _pbp.columns or "week" not in _pbp.columns:
        return {}
    d = _pbp[_pbp["play_type"].isin(["run", "pass"]) & _pbp["epa"].notna() & (pd.to_numeric(_pbp["week"], errors="coerce") < week_lt)]
    if len(d) < 400:
        return {}
    out = {}
    cols = {}
    for nm, sub in (("all", d), ("pass", d[d["play_type"] == "pass"]), ("run", d[d["play_type"] == "run"])):
        cols[f"off_{nm}"] = sub.groupby("posteam")["epa"].mean()
        cols[f"def_{nm}"] = sub.groupby("defteam")["epa"].mean()
    tbl = pd.DataFrame(cols).dropna()
    ranks = pd.DataFrame({c: tbl[c].rank(ascending=c.startswith("def_"), method="min") for c in tbl.columns})
    for t in tbl.index:
        out[t] = {**{c: float(tbl.loc[t, c]) for c in tbl.columns}, **{"r_" + c: int(ranks.loc[t, c]) for c in tbl.columns}, "n_teams": int(len(tbl))}
    return out


def power_info(trend, team, week):
    """(rank, rating) from the weekly power ratings after the last week before `week`."""
    try:
        if trend is None or not len(trend):
            return None, None
        t = trend[(trend["Week"] <= week - 1) & (trend["Team"] == team)].sort_values("Week")
        if not len(t):
            return None, None
        r = t.iloc[-1]
        return int(r["Rank"]), float(r["Rating"])
    except Exception:
        return None, None


def _nm(names, pid, fallback=None):
    for v in (names.get(pid), fallback):
        if isinstance(v, str) and v:
            return v
    return None


def season_leaders(pbp, names, posmap, team, week_lt):
    """The passer, top runner, top receivers and top pass rusher for a team in games before `week_lt`."""
    if pbp is None or "week" not in pbp.columns:
        return {"qb": None, "rb": None, "wr": [], "dl": None, "passers": {}}
    d = pbp[pd.to_numeric(pbp["week"], errors="coerce") < week_lt]
    mine = d[d["posteam"] == team]
    passes = mine[mine["play_type"] == "pass"]
    passers = {}
    for pid, g in passes.groupby("passer_player_id"):
        att = _n(g["pass_attempt"].sum())
        if att < 1:
            continue
        nm = _nm(names, pid, g["passer_player_name"].iloc[0])
        if not nm:
            continue
        passers[nm] = {"att": int(att), "comp": int(_n(g["complete_pass"].sum())), "yds": int(_n(g["passing_yards"].sum())), "td": int(_n(g["pass_touchdown"].sum())),
                       "int": int(_n(g["interception"].sum())), "pid": pid}
    qb = max(passers.items(), key=lambda kv: kv[1]["att"]) if passers else None
    qb_pid = qb[1]["pid"] if qb else None
    runs = mine[mine["play_type"] == "run"]
    rb = None
    best = 0
    for pid, g in runs.groupby("rusher_player_id"):
        car = _n(g["rush_attempt"].sum())
        yds = _n(g["rushing_yards"].sum())
        if pid == qb_pid or car < 20:
            continue
        nm = _nm(names, pid, g["rusher_player_name"].iloc[0])
        if nm and yds > best:
            best = yds
            rb = {"name": nm, "car": int(car), "yds": int(yds), "td": int(_n(g["rush_touchdown"].sum())), "pid": pid}
    comp = passes[passes["complete_pass"] == 1]
    wr = []
    for pid, g in comp.groupby("receiver_player_id"):
        nm = _nm(names, pid, g["receiver_player_name"].iloc[0])
        if nm:
            wr.append({"name": nm, "rec": int(len(g)), "yds": int(_n(g["receiving_yards"].sum())), "td": int(_n(g["pass_touchdown"].sum())), "pos": posmap.get(pid, ""), "pid": pid})
    wr.sort(key=lambda x: -x["yds"])
    dl = None
    dm = d[(d["defteam"] == team) & (d["sack"] == 1)] if "sack" in d.columns else d.iloc[0:0]
    if len(dm):
        sk = {}
        for col, wgt in (("sack_player_id", 1.0), ("half_sack_1_player_id", 0.5), ("half_sack_2_player_id", 0.5)):
            if col in dm.columns:
                for pid, k in dm[col].dropna().value_counts().items():
                    sk[pid] = sk.get(pid, 0.0) + wgt * k
        if sk:
            pid, v = max(sk.items(), key=lambda kv: kv[1])
            nm = _nm(names, pid)
            if nm and v >= 3:
                dl = {"name": nm, "sacks": v}
    return {"qb": ({"name": qb[0], **qb[1]} if qb else None), "rb": rb, "wr": wr[:3], "dl": dl, "passers": passers}


def _injury_list(inj_df, team, week):
    """(posted, [(name, pos, status)]) for the most important players listed Out, Doubtful or Questionable, most severe first."""
    try:
        posted = bool(inj_df is not None and len(inj_df) and ((inj_df["week"] == week).any()))
        m = inj_lookup(inj_df, team, week) if posted else {}
    except Exception:
        return False, []
    sev = {"Out": 0, "Doubtful": 1, "Questionable": 2}
    pri = {"QB": 0, "RB": 1, "WR": 2, "TE": 3, "T": 4, "OT": 4, "G": 5, "OG": 5, "C": 5, "OL": 5, "DE": 6, "DT": 6, "DL": 6, "LB": 7, "ILB": 7, "OLB": 7, "CB": 8, "S": 9, "FS": 9, "SS": 9, "DB": 9, "K": 10, "P": 11}
    rows = [(v["name"], v["pos"], v["status"]) for v in m.values() if v["status"] in sev and v.get("name")]
    rows.sort(key=lambda x: (sev[x[2]], pri.get(str(x[1]), 12), x[0]))
    return posted, rows


# ---- the preview writer -----------------------------------------------------------------------------
def _lean(rank, n=32):
    if rank is None:
        return ""
    if rank <= 6:
        return "elite"
    if rank <= 12:
        return "good"
    if rank <= 20:
        return "middling"
    if rank <= 26:
        return "poor"
    return "among the league's worst"


def _line_phrase(rc_sp, home, away):
    """'SEA -7' style text for a home-spread (positive = home favored)."""
    if rc_sp is None:
        return None
    if abs(rc_sp) < 0.01:
        return "pick'em"
    return f"{home if rc_sp > 0 else away} -{abs(rc_sp):g}"


def _matchup_sentence(seed, tabs_a, tabs_h, a, h):
    """The most lopsided or most interesting offense-vs-defense pairing, as a sentence. Returns (sentence, edge_team or None)."""
    if not tabs_a or not tabs_h:
        return None, None
    cands = []
    for off_t, def_t, to, td in ((a, h, tabs_a, tabs_h), (h, a, tabs_h, tabs_a)):
        for unit, uname in (("pass", "passing game"), ("run", "running game")):
            ro, rd = to[f"r_off_{unit}"], td[f"r_def_{unit}"]
            dname = "pass defense" if unit == "pass" else "run defense"
            if ro <= 10 and rd >= 18:
                cands.append((rd - ro, "mismatch", off_t, def_t, uname, dname, ro, rd))
            elif ro <= 8 and rd <= 8:
                cands.append((12 - max(ro, rd) + 6, "clash", off_t, def_t, uname, dname, ro, rd))
            elif ro >= 22 and rd <= 10:
                cands.append((ro - rd - 4, "stifle", off_t, def_t, uname, dname, ro, rd))
    if not cands:
        return None, None
    sc, kind, o, dft, uname, dname, ro, rd = max(cands, key=lambda c: c[0])
    on, dn = _nick(o), _nick(dft)
    if kind == "mismatch":
        s = _pv(seed, "mm", [f"The matchup to watch: the {on}' {uname} ranks {_ord(ro)} in expected points per play, and the {dn} sit {_ord(rd)} against it.",
                             f"Look for the {on} to lean on their {uname} (No. {ro} in EPA per play) against a {dn} {dname} that ranks {_ord(rd)}.",
                             f"The {dn}' {dname} is ranked {_ord(rd)} in EPA per play allowed, which is good news for a {on} {uname} that ranks {_ord(ro)}."])
        return s, o
    if kind == "clash":
        s = _pv(seed, "mm", [f"Strength meets strength when the {on}' {uname} ({_ord(ro)} in EPA per play) faces the {dn}' {dname} ({_ord(rd)}).",
                             f"The best test of the day: the {on}' {uname}, ranked {_ord(ro)}, against a {dn} {dname} ranked {_ord(rd)}."])
        return s, None
    s = _pv(seed, "mm", [f"The {on}' {uname} ranks only {_ord(ro)} in EPA per play, and the {dn}' {dname} ({_ord(rd)}) is not the opponent to fix that against.",
                         f"The {dn}' {dname}, ranked {_ord(rd)}, should give the {on}' {uname} ({_ord(ro)}) all it can handle."])
    return s, dft


def _team_paragraph(seed, side, t, f, info, leaders, qb_now, home_flag):
    """3-4 sentences about one team: form, identity, quarterback and one extra trend."""
    nick = _nick(t)
    out = []
    n = f["n"]
    rec = _rec(f["w"], f["l"], f["t"])
    st_t, st_n = f["streak_t"], f["streak_n"]
    k = f"{seed}|{t}"
    if n == 0:
        out.append(f"The {nick} have yet to play this season.")
    elif st_t == "W" and st_n >= 3:
        out.append(_pv(k, "f", [f"The {nick} have won {st_n} in a row, scoring {f['streak_ppg']:.1f} points and allowing {f['streak_papg']:.1f} per game over the run.",
                                f"The {nick} arrive on a {st_n}-game winning streak, averaging {f['streak_ppg']:.1f} points over that stretch.",
                                f"The {nick} have rolled off {st_n} straight wins ({f['streak_ppg']:.1f} points a game for, {f['streak_papg']:.1f} against)."]))
    elif st_t == "L" and st_n >= 3:
        out.append(_pv(k, "f", [f"The {nick} have lost {st_n} straight, giving up {f['streak_papg']:.1f} points a game during the skid.",
                                f"The {nick} are mired in a {st_n}-game losing streak, scoring just {f['streak_ppg']:.1f} points a game over that span.",
                                f"It has been a rough stretch for the {nick}: {st_n} losses in a row, outscored by an average of {f['streak_papg'] - f['streak_ppg']:.1f} points."]))
    elif f["l4"][2] >= 3:
        w4, l4, n4 = f["l4"]
        out.append(_pv(k, "f", [f"The {nick} are {w4}-{l4} in their last {n4} games ({f['l4_str']}).",
                                f"Over their last {n4}, the {nick} are {w4}-{l4}, and the results have come in this order: {f['l4_str'].replace('-', ', ')}.",
                                f"The {nick} come in {w4}-{l4} over the past {n4} games."]))
    else:
        out.append(f"The {nick} are {rec} so far.")
    if info:
        ro, rd = info["r_off_all"], info["r_def_all"]
        if n:
            if ro <= 10 and rd <= 10:
                out.append(_pv(k, "i", [f"They have been strong on both sides: the offense is {_ord(ro)} in expected points per play and the defense {_ord(rd)}.",
                                        f"Both units rank in the top 10 in EPA per play (offense {_ord(ro)}, defense {_ord(rd)}), averaging {f['ppg']:.1f} points and allowing {f['papg']:.1f}."]))
            elif ro <= 10 and rd >= 20:
                out.append(_pv(k, "i", [f"The offense is the strength, ranking {_ord(ro)} in EPA per play and averaging {f['ppg']:.1f} points, while the defense ({_ord(rd)}) has given up {f['papg']:.1f} a game.",
                                        f"Scoring has not been the problem ({f['ppg']:.1f} points a game, {_ord(ro)} in EPA per play); stopping people has, with the defense ranked {_ord(rd)}."]))
            elif rd <= 10 and ro >= 20:
                out.append(_pv(k, "i", [f"The defense carries the team, ranking {_ord(rd)} in EPA per play allowed ({f['papg']:.1f} points a game), while the offense sits {_ord(ro)}.",
                                        f"Defense is the identity here: {_ord(rd)} in EPA per play allowed, against an offense ranked {_ord(ro)} that scores {f['ppg']:.1f} a game."]))
            elif ro >= 22 and rd >= 22:
                out.append(f"Nothing has come easily: the offense ranks {_ord(ro)} in EPA per play and the defense {_ord(rd)}.")
            else:
                better = "offense" if ro < rd else "defense"
                out.append(_pv(k, "i", [f"The {better} has been the steadier unit ({_ord(min(ro, rd))} in EPA per play), with the team scoring {f['ppg']:.1f} and allowing {f['papg']:.1f} per game.",
                                        f"They average {f['ppg']:.1f} points and allow {f['papg']:.1f}; by EPA per play the offense ranks {_ord(ro)} and the defense {_ord(rd)}."]))
    elif n:
        out.append(f"They are scoring {f['ppg']:.1f} points a game and allowing {f['papg']:.1f}.")
    ql = leaders.get("passers", {}) if leaders else {}
    qb_lead = leaders.get("qb") if leaders else None
    if qb_now and qb_now in ql:
        q = ql[qb_now]
        cp = 100.0 * q["comp"] / max(q["att"], 1)
        out.append(_pv(k, "q", [f"{qb_now} has completed {cp:.0f}% of his passes for {q['yds']:,} yards, {q['td']} touchdowns and {q['int']} interceptions.",
                                f"{qb_now} is at {q['yds']:,} passing yards with {q['td']} touchdowns against {q['int']} picks ({cp:.0f}% completions)."]))
    elif qb_now and qb_lead and qb_now != qb_lead["name"]:
        out.append(f"{qb_now} is expected to start; {qb_lead['name']} has taken most of the snaps this season ({qb_lead['yds']:,} yards, {qb_lead['td']} touchdowns).")
    elif qb_now:
        out.append(f"{qb_now} is the expected starter at quarterback.")
    elif qb_lead:
        out.append(f"{qb_lead['name']} has thrown for {qb_lead['yds']:,} yards and {qb_lead['td']} touchdowns.")
    aw, al, ap = f["ats"]
    if aw + al >= 6 and (aw / max(aw + al, 1) >= 0.65 or aw / max(aw + al, 1) <= 0.35):
        out.append(f"They have covered the spread in {aw} of {aw + al + ap} games this season.")
    elif home_flag and f["home_rec"][0] + f["home_rec"][1] >= 4:
        hw, hl, ht = f["home_rec"]
        out.append(f"At home they are {_rec(hw, hl, ht)} this season.")
    elif (not home_flag) and f["away_rec"][0] + f["away_rec"][1] >= 4:
        hw, hl, ht = f["away_rec"]
        out.append(f"On the road they are {_rec(hw, hl, ht)} this season.")
    elif f["one_score"][0] + f["one_score"][1] >= 4:
        out.append(f"They are {f['one_score'][0]}-{f['one_score'][1]} in games decided by a touchdown or less.")
    return " ".join(out)


def _series_sentence(sched, a, h, season, week):
    try:
        g = series_games(sched[~((sched["season"] == season) & (sched["week"] >= week))], a, h)
    except Exception:
        return ""
    if g.empty:
        return ""
    sm = series_summary(g)
    aw, hw = sm["a_w"], sm["b_w"]
    last = g.iloc[-1]
    who = last["home_team"] if last["home_score"] > last["away_score"] else (last["away_team"] if last["away_score"] > last["home_score"] else None)
    sc = f"{int(max(last['home_score'], last['away_score']))}-{int(min(last['home_score'], last['away_score']))}"
    meet = f"The last meeting came in {int(last['season'])}, when " + (f"the {_nick(who)} won {sc}." if who else f"the teams tied {sc}.")
    tail = f"-{sm['t']}" if sm["t"] else ""
    if aw == hw:
        lead = f"The teams are even at {aw}-{hw}{tail} since {int(g['season'].min())}. "
    else:
        lead_t, w_, l_ = (a, aw, hw) if aw > hw else (h, hw, aw)
        lead = f"The {_nick(lead_t)} lead the series {w_}-{l_}{tail} since {int(g['season'].min())}. "
    return lead + meet


def build_preview(g, pv):
    """An ESPN-style preview of one game, from data only. `g` is the schedule row; `pv` carries everything the writer needs:
    sched, season, week, pbp, names, posmap, trend, inj_df, standings (before the week), model {p_home, margin, total, qb_h, qb_a, rest}."""
    sched, season, week = pv["sched"], int(pv["season"]), int(pv["week"])
    h, a = g["home_team"], g["away_team"]
    seed = f"{season}|{week}|{a}|{h}"
    neutral = str(g.get("location", "")).lower() == "neutral"
    playoff = str(g.get("game_type", "REG")) != "REG"
    day, tm = _day_time(g)
    stadium = str(g.get("stadium") or "")
    fh, fa = team_form(sched, season, week, h), team_form(sched, season, week, a)
    tabs = pv.get("epa") or {}
    ih, ia = tabs.get(h), tabs.get(a)
    st_ = pv.get("standings")
    kh, ka = (position_label(st_, h), position_label(st_, a)) if st_ is not None and not playoff else (("early", ""), ("early", ""))
    pr_h, pw_h = power_info(pv.get("trend"), h, week)
    pr_a, pw_a = power_info(pv.get("trend"), a, week)
    m = pv.get("model") or {}
    sp, tot = _num(g.get("spread_line")), _num(g.get("total_line"))
    same_div = TEAM_DIV.get(h) == TEAM_DIV.get(a)
    contend_h, contend_a = (kh[0] in ("lead", "tied", "wc", "bubble")), (ka[0] in ("lead", "tied", "wc", "bubble"))
    div_name = TEAM_DIV.get(h, "")
    # ---- which story is this game? ----
    story = "default"
    if playoff:
        story = "playoff"
    elif same_div and (kh[0] in ("lead", "tied") or ka[0] in ("lead", "tied")):
        story = "div_lead"
    elif fh["pct"] >= 0.6 and fa["pct"] >= 0.6 and fh["n"] >= 6:
        story = "heavy"
    elif same_div:
        story = "div"
    elif fh["streak_t"] == "W" and fh["streak_n"] >= 4 or fa["streak_t"] == "W" and fa["streak_n"] >= 4:
        story = "streak_w"
    elif contend_h and contend_a and fh["n"] >= 6:
        story = "bubble"
    elif fh["streak_t"] == "L" and fh["streak_n"] >= 3 or fa["streak_t"] == "L" and fa["streak_n"] >= 3:
        story = "streak_l"
    elif m.get("p_home") is not None and abs(m["p_home"] - 0.5) >= 0.28:
        story = "mismatch"
    hn, an, hc, ac = _nick(h), _nick(a), _city(h), _city(a)
    amb = h in ("LA", "LAC", "NYG", "NYJ")
    if story == "div_lead":
        head = _pv(seed, "h", [f"{div_name} showdown: {an} at {hn}", f"First place in the {div_name} is on the line as {an} visit {hn}" if not neutral else f"{an} and {hn} meet with {div_name} position at stake",
                               f"{_cap(hn)} and {an} clash with the {div_name} race tightening"])
    elif story == "heavy":
        head = _pv(seed, "h", [f"Contenders collide: {an} at {hn}", f"Two winning teams meet as {an} visit {hc}", f"{_cap(an)} at {hn}: two of the league's better teams collide"])
    elif story == "div":
        head = _pv(seed, "h", [f"{div_name} rivals {an} and {hn} meet again", f"{_cap(an)} look for {div_name} bragging rights at {hn}", f"Familiar foes: {an} at {hn}"])
    elif story == "streak_w":
        sw_t = h if (fh["streak_t"] == "W" and fh["streak_n"] >= 4) else a
        o_t = a if sw_t == h else h
        n_ = (fh if sw_t == h else fa)["streak_n"]
        head = _pv(seed, "h", [f"{_cap(_nick(sw_t))} try to stretch their win streak to {n_ + 1} against the {_nick(o_t)}", f"Can anyone stop the {_nick(sw_t)}? {_cap(_nick(o_t))} get their shot",
                               f"{_cap(_nick(sw_t))}, winners of {n_} straight, face the {_nick(o_t)}"])
    elif story == "bubble":
        head = _pv(seed, "h", [f"Playoff hopes on the line as {an} visit {hn}", f"{_cap(an)}-{hn} could shape the playoff race", f"A game with real stakes: {an} at {hn}"])
    elif story == "streak_l":
        sl_t = h if (fh["streak_t"] == "L" and fh["streak_n"] >= 3) else a
        o_t = a if sl_t == h else h
        n_ = (fh if sl_t == h else fa)["streak_n"]
        head = _pv(seed, "h", [f"{_cap(_nick(sl_t))} try to snap a {n_}-game skid against the {_nick(o_t)}", f"The {_nick(sl_t)} need a win, and the {_nick(o_t)} are in the way",
                               f"Losers of {n_} in a row, the {_nick(sl_t)} face the {_nick(o_t)}"])
    elif story == "mismatch":
        fav, dog = (h, a) if m["p_home"] > 0.5 else (a, h)
        head = _pv(seed, "h", [f"The {_nick(fav)} are heavy favorites against the {_nick(dog)}", f"Can the {_nick(dog)} pull the upset on the {_nick(fav)}?", f"{_cap(_nick(fav))} look to take care of business against {_nick(dog)}"])
    elif story == "playoff":
        head = _pv(seed, "h", [f"{week_label(week)}: {an} at {hn}", f"{_cap(an)} and {hn} meet with a season on the line", f"Win or go home: {an} visit {hn}"])
    else:
        head = _pv(seed, "h", [f"{_cap(an)} at {hn}: what to know", f"Preview: {an} visit {hn}", f"{_cap(hn)} host {an}: how the matchup looks"])
    # ---- kicker label and dek ----
    kick_bits = [week_label(week).upper()]
    if same_div and not playoff:
        kick_bits.append(f"{div_name} RIVALRY")
    elif story == "heavy":
        kick_bits.append("CONTENDERS")
    elif story in ("bubble", "div_lead"):
        kick_bits.append("PLAYOFF RACE")
    elif story == "streak_w":
        kick_bits.append("WIN STREAK")
    elif story == "streak_l":
        kick_bits.append("LOSING STREAK")
    dek_bits = [b for b in (f"{day}, {tm}".strip(", ") if (day or tm) else "", stadium, _line_phrase(sp, h, a), (f"O/U {tot:g}" if tot is not None else "")) if b]
    # ---- paragraph 1: the setup ----
    loc = (f" at {stadium}" if stadium else "")
    when = f" {day}" if day else ""
    phrase = {"div_lead": f"a {div_name} game with first place in play", "div": f"a {div_name} rivalry game", "heavy": "a matchup of two teams with winning records",
              "bubble": "a game with playoff stakes for both teams", "playoff": "a playoff game", "streak_w": "a game with momentum on the line",
              "streak_l": "a game one side badly needs", "mismatch": "a game with a clear favorite"}.get(story, "an interconference game" if TEAM_DIV.get(h, "")[:3] != TEAM_DIV.get(a, "")[:3] else f"an {TEAM_DIV.get(h, '')[:3]} conference game")
    if neutral:
        s1 = _pv(seed, "p1", [f"The {an} and {hn} meet{when}{loc} in {phrase}.", f"{_cap(an)}-{hn} is set for{when}{loc}, {phrase}."])
    else:
        opts = [f"The {hn} host the {an}{when}{loc} in {phrase}.", f"The {an} travel to {hc}{when} to face the {hn}{loc} in {phrase}."]
        if not amb:
            opts.append(f"{_cap(hc)} welcomes the {an}{when}{loc} for {phrase}.")
        s1 = _pv(seed, "p1", opts)
    p1 = [s1]
    if not playoff and fh["n"] >= 4 and fa["n"] >= 4:
        if kh[1] and ka[1]:
            bh, ba = f"{_nick(h)} ({_rec(fh['w'], fh['l'], fh['t'])}) {kh[1]}", f"{_nick(a)} ({_rec(fa['w'], fa['l'], fa['t'])}) {ka[1]}"
            p1.append(_pv(seed, "p1b", [f"The {bh}, while the {ba}.", f"Entering the game, the {bh}; the {ba}."]))
        else:
            p1.append(f"The {hn} are {_rec(fh['w'], fh['l'], fh['t'])} and the {an} are {_rec(fa['w'], fa['l'], fa['t'])}" + (f"; the {_nick(h) if kh[1] else an} {kh[1] or ka[1]}." if (kh[1] or ka[1]) else "."))
    if sp is not None:
        if abs(sp) < 0.01:
            p1.append(f"The line is a pick'em" + (f" with the total at {tot:g}." if tot is not None else "."))
        else:
            fav_t = h if sp > 0 else a
            p1.append(_pv(seed, "line", [f"The {_nick(fav_t)} are {abs(sp):g}-point favorites" + (f" with the over/under at {tot:g}." if tot is not None else "."),
                                         f"The {_nick(fav_t)} are favored by {abs(sp):g}" + (f" in a game with a total of {tot:g}." if tot is not None else "."),
                                         f"Oddsmakers have the {_nick(fav_t)} {abs(sp):g} points better" + (f" and the total at {tot:g}." if tot is not None else ".")]))
    elif m.get("p_home") is not None:
        p1.append("No betting line has been posted yet.")
    p1 = [s for s in p1 if s]
    ser = _series_sentence(sched, a, h, season, week)
    if ser:
        p1.append(ser)
    # ---- paragraphs 2 and 3: the teams ----
    qb_h = m.get("qb_h") or (g.get("home_qb_name") if isinstance(g.get("home_qb_name"), str) else None)
    qb_a = m.get("qb_a") or (g.get("away_qb_name") if isinstance(g.get("away_qb_name"), str) else None)
    lh = season_leaders(pv.get("pbp"), pv["names"], pv["posmap"], h, week)
    la = season_leaders(pv.get("pbp"), pv["names"], pv["posmap"], a, week)
    pa_ = _team_paragraph(seed, "a", a, fa, ia, la, qb_a, False)
    ph_ = _team_paragraph(seed, "h", h, fh, ih, lh, qb_h, True)
    # ---- paragraph 4: matchup and conditions ----
    p4 = []
    ms, edge = _matchup_sentence(seed, ia, ih, a, h)
    if ms:
        p4.append(ms)
    posted_h, inj_h = _injury_list(pv.get("inj_df"), h, week)
    posted_a, inj_a = _injury_list(pv.get("inj_df"), a, week)
    def inj_txt(t, rows):
        outs = [f"{n_} ({p_})" if p_ else n_ for n_, p_, s_ in rows if s_ in ("Out", "Doubtful")][:3]
        qs = [f"{n_} ({p_})" if p_ else n_ for n_, p_, s_ in rows if s_ == "Questionable"][:2]
        verb = "is" if len(qs) == 1 else "are"
        if outs and qs:
            return [f"The {_nick(t)} are missing or likely without {_and(outs)}, and {_and(qs)} {verb} questionable."]
        if outs:
            return [f"The {_nick(t)} are missing or likely without {_and(outs)}."]
        if qs:
            return [f"{_cap(_and(qs))} {verb} questionable for the {_nick(t)}."]
        return []
    ib = inj_txt(a, inj_a) + inj_txt(h, inj_h)
    if ib:
        p4.append(" ".join(ib))
    elif (posted_h or posted_a):
        p4.append("Neither team lists a notable player as out or questionable.")
    elif g.get("home_score") is None or pd.isna(g.get("home_score")):
        p4.append("The injury report has not been posted yet, so lineups could still change the picture.")
    roof = str(g.get("roof") or "").lower()
    temp, wind = _num(g.get("temp")), _num(g.get("wind"))
    if roof in ("dome", "closed"):
        p4.append(f"The game is played indoors, so weather is not a factor.")
    elif roof in ("outdoors", "open") and ((temp is not None and temp <= 38) or (wind is not None and wind >= 14)):
        wb = " and ".join(([f"{temp:.0f} degrees"] if temp is not None and temp <= 38 else []) + ([f"{wind:.0f} mph wind"] if wind is not None and wind >= 14 else []))
        p4.append(f"Expect {wb} outdoors, which tends to favor the running game and hurt the kickers.")
    rh, ra = _n(g.get("home_rest")), _n(g.get("away_rest"))
    rb = []
    if 0 < rh <= 5 and 0 < ra <= 5:
        rb.append(f"both teams are on a short week ({int(ra)} days of rest each)" if int(ra) == int(rh) else f"both teams are on a short week ({int(ra)} and {int(rh)} days of rest)")
    else:
        for t_, r_ in ((h, rh), (a, ra)):
            if r_ >= 10:
                rb.append(f"the {_nick(t_)} are coming off a bye")
            elif 0 < r_ <= 5:
                rb.append(f"the {_nick(t_)} are on a short week ({int(r_)} days of rest)")
    if m.get("rest"):
        p4.append(f"Rest and travel: {m['rest']}.")
    elif rb:
        p4.append(_cap(_and(rb)) + ".")
    # ---- paragraph 5: the model ----
    p5 = []
    if m.get("p_home") is not None:
        ph = m["p_home"]
        fav_t, pf = (h, ph) if ph >= 0.5 else (a, 1 - ph)
        dog_t = a if fav_t == h else h
        word = "slim" if pf < 0.55 else ("solid" if pf < 0.7 else ("strong" if pf < 0.85 else "overwhelming"))
        tot_m = m.get("total")
        mg = m.get("margin")
        score = ""
        if tot_m is not None and mg is not None:
            sh, sa = (tot_m + mg) / 2, (tot_m - mg) / 2
            fs, ds = (sh, sa) if fav_t == h else (sa, sh)
            score = f", for a projected score of about {max(round(fs), round(ds))}-{min(round(fs), round(ds))}"
        if pf < 0.53:
            p5.append(_pv(seed, "m1", [f"The simulator sees a coin flip, giving the {_nick(fav_t)} {pf * 100:.0f}%{score}.", f"This is about as even as it gets: the simulator leans {_nick(fav_t)} at just {pf * 100:.0f}%{score}."]))
        else:
            p5.append(_pv(seed, "m1", [f"The simulator gives the {_nick(fav_t)} a {word} edge, {pf * 100:.0f}% to {(1 - pf) * 100:.0f}%{score}.",
                                       f"Our simulator likes the {_nick(fav_t)} at {pf * 100:.0f}%{score}.",
                                       f"The {_nick(fav_t)} win {pf * 100:.0f}% of the simulator's games{score}."]))
        if sp is not None and mg is not None:
            gap = mg - sp
            if abs(gap) >= 1.5:
                side = h if gap > 0 else a
                line_for = sp if side == h else -sp
                p5.append(_pv(seed, "m2", [f"That is {abs(gap):.1f} points more bullish on the {_nick(side)} than the market, so the model would take {side} {-line_for:+g}.",
                                           f"The model is {abs(gap):.1f} points higher on the {_nick(side)} than the betting line ({side} {-line_for:+g} is its lean against the spread)."]))
            else:
                p5.append("That is within a point or two of the betting line, so the model and the market agree on how good each team is.")
        if tot is not None and m.get("total") is not None and abs(m["total"] - tot) >= 2.5:
            p5.append(f"The simulator's total of {m['total']:.1f} points leans {'over' if m['total'] > tot else 'under'} the posted {tot:g}.")
        mp = devig(_num(g.get("home_moneyline")), _num(g.get("away_moneyline")))
        if mp is not None and abs(ph - mp) >= 0.15:
            sd = h if ph > mp else a
            ps_ = ph if sd == h else 1 - ph
            pm_ = mp if sd == h else 1 - mp
            p5.append(f"On the moneyline the two sides split: the model gives the {_nick(sd)} {ps_ * 100:.0f}% and the market only {pm_ * 100:.0f}%. Treat a gap that big as a reason to look closer, not as a bet by itself.")
    # ---- players to watch ----
    def watch(t, lead_, qb_now):
        out = []
        pm = lead_.get("passers", {}) if lead_ else {}
        q = pm.get(qb_now) if qb_now else None
        if q is None and lead_ and lead_.get("qb"):
            q = lead_["qb"]
            qb_now = lead_["qb"]["name"]
        if q:
            out.append({"name": qb_now, "pos": "QB", "line": f"{q['comp']}/{q['att']}, {q['yds']:,} yds, {q['td']} TD, {q['int']} INT"})
        if lead_ and lead_.get("rb"):
            r = lead_["rb"]
            out.append({"name": r["name"], "pos": "RB", "line": f"{r['car']} car, {r['yds']} yds ({r['yds'] / max(r['car'], 1):.1f}/carry), {r['td']} TD"})
        for w_ in (lead_ or {}).get("wr", [])[:1]:
            out.append({"name": w_["name"], "pos": w_["pos"] or "WR", "line": f"{w_['rec']} rec, {w_['yds']} yds, {w_['td']} TD"})
        if lead_ and lead_.get("dl"):
            d_ = lead_["dl"]
            out.append({"name": d_["name"], "pos": "DEF", "line": f"{d_['sacks']:g} sacks"})
        return out
    watch_a, watch_h = watch(a, la, qb_a), watch(h, lh, qb_h)
    # ---- the side-by-side numbers ----
    def val(t, f_, info, pr, key):
        if key == "rec":
            return _rec(f_["w"], f_["l"], f_["t"])
        if key == "ppg":
            return f"{f_['ppg']:.1f}" if f_["n"] else "-"
        if key == "papg":
            return f"{f_['papg']:.1f}" if f_["n"] else "-"
        if key == "off":
            return _ord(info["r_off_all"]) if info else "-"
        if key == "def":
            return _ord(info["r_def_all"]) if info else "-"
        if key == "pow":
            return _ord(pr) if pr else "-"
        if key == "l4":
            return f_["l4_str"] or "-"
        if key == "ats":
            return f"{f_['ats'][0]}-{f_['ats'][1]}" + (f"-{f_['ats'][2]}" if f_["ats"][2] else "") if (f_["ats"][0] + f_["ats"][1]) else "-"
    compare = []
    for lab, key in (("Record", "rec"), ("Points per game", "ppg"), ("Points allowed per game", "papg"), ("Offense (EPA per play)", "off"), ("Defense (EPA per play)", "def"),
                     ("Power rank", "pow"), ("Last four games", "l4"), ("Against the spread", "ats")):
        compare.append((lab, val(a, fa, ia, pr_a, key), val(h, fh, ih, pr_h, key)))
    para = {"setup": " ".join(p1), "away": pa_, "home": ph_, "matchup": " ".join(p4), "pick": " ".join(p5)}
    short = " ".join(p1[:2]) + ((" " + p5[0]) if p5 else "")
    return {"headline": head, "kicker": " · ".join(kick_bits), "dek": " · ".join(dek_bits), "paras": para, "short": short, "compare": compare, "watch": {a: watch_a, h: watch_h},
            "story": story, "away": a, "home": h}


# =====================================================================
# GAME CENTER (v15): deeper recaps written from the play-by-play
# =====================================================================
_QN = {1: "first", 2: "second", 3: "third", 4: "fourth", 5: "overtime"}


def _clk(t):
    s = str(t or "")
    m_ = _re2.match(r"^0?(\d{1,2}):(\d{2})$", s)
    if m_:
        return f"{int(m_.group(1))}:{m_.group(2)}"
    return s


def _left(qn, clock):
    """'with 6:12 left in the quarter' / 'on the first play of the fourth quarter'."""
    if clock in ("15:00", "10:00"):
        return f"on the first play of {'overtime' if qn == 5 else 'the ' + _QN.get(qn, 'next') + ' quarter'}"
    tail = {1: "in the quarter", 2: "in the half", 3: "in the quarter", 4: "in the game", 5: "in overtime"}.get(qn, "")
    return f"with {clock} left {tail}".strip() if clock else ""


def _tds(n):
    return "a touchdown" if n == 1 else f"{n} touchdowns"


def _lastname(n):
    return str(n or "").split(" ")[-1] if n else ""


def _pname(names, pid, fallback=None):
    v = names.get(pid)
    if isinstance(v, str) and v:
        return v
    return fallback if isinstance(fallback, str) and fallback else None


def _spotlabel(yl100, team_has_ball):
    """'the opponent's 35' or 'their own 20' from yards-to-goal."""
    try:
        y = float(yl100)
    except (TypeError, ValueError):
        return ""
    if math.isnan(y):
        return ""
    if y <= 50:
        return f"the opponent's {max(int(round(y)), 1)}"
    return f"their own {max(int(round(100 - y)), 1)}"


# ---- scoring plays and quarter-by-quarter story -------------------------------------------------------
def scoring_events(pg, names, home, away):
    d = pg.reset_index(drop=True)
    H = d["total_home_score"].ffill().fillna(0).to_numpy()
    A = d["total_away_score"].ffill().fillna(0).to_numpy()
    ev = []
    ph = pa = 0
    for i in range(len(d)):
        h_, a_ = H[i], A[i]
        if h_ == ph and a_ == pa:
            continue
        r = d.iloc[i]
        dh, da = h_ - ph, a_ - pa
        pt = str(r.get("play_type") or "")
        if ev and ((pt == "extra_point") or (_n(r.get("two_point_attempt")) == 1 and abs(dh + da) <= 2)) and ev[-1]["td"] and not ev[-1].get("pat_done"):
            ev[-1]["pat_done"] = True
            ev[-1]["pat"] = int(dh + da)
            ev[-1]["h_after"], ev[-1]["a_after"] = int(h_), int(a_)
            ph, pa = h_, a_
            continue
        team = home if dh > 0 else away
        e = {"i": i, "q": int(_n(r.get("qtr")) or 1), "clock": _clk(r.get("time")), "team": team, "pts": int(abs(dh) if dh else abs(da)), "h_before": int(ph), "a_before": int(pa),
             "h_after": int(h_), "a_after": int(a_), "td": False, "kind": "other", "yds": 0, "who": None, "qb": None, "pid": None if pd.isna(r.get("play_id")) else int(r["play_id"]), "pt": pt}
        yds = int(_n(r.get("yards_gained")))
        e["yds"] = abs(yds)
        if pt == "field_goal":
            e["kind"] = "fg"
            e["who"] = _pname(names, r.get("kicker_player_id"), r.get("kicker_player_name"))
            e["yds"] = int(_n(r.get("kick_distance")))
        elif _n(r.get("safety")) == 1 or (e["pts"] == 2 and pt in ("punt", "run", "pass") and _n(r.get("touchdown")) != 1):
            e["kind"] = "safety"
        elif _n(r.get("touchdown")) == 1 or e["pts"] >= 6:
            e["td"] = True
            tdt = str(r.get("td_team") or r.get("posteam") or "")
            if tdt and tdt != str(r.get("posteam")) and pt in ("pass", "run", "punt", "kickoff", "field_goal"):
                e["kind"] = "def_td"
                e["how"] = "interception" if _n(r.get("interception")) == 1 else ("fumble" if (_n(r.get("fumble_lost")) == 1 or "FUMBLE" in str(r.get("desc") or "").upper()) else ("punt" if pt == "punt" else ("kickoff" if pt == "kickoff" else "turnover")))
                e["who"] = _pname(names, r.get("td_player_id"), r.get("td_player_name"))
                e["yds"] = int(abs(_n(r.get("return_yards"))) or abs(yds))
            elif pt == "pass":
                e["kind"] = "pass_td"
                e["qb"] = _pname(names, r.get("passer_player_id"), r.get("passer_player_name"))
                e["who"] = _pname(names, r.get("receiver_player_id"), r.get("receiver_player_name"))
            elif pt == "run":
                e["kind"] = "run_td"
                e["who"] = _pname(names, r.get("rusher_player_id"), r.get("rusher_player_name"))
            else:
                e["kind"] = "def_td"
                e["how"] = "turnover"
                e["who"] = _pname(names, r.get("td_player_id"), r.get("td_player_name"))
        ev.append(e)
        ph, pa = h_, a_
    return ev


def _score_clause(e, home, away, seed):
    """How the score changed, from the scoring team's point of view. Worded to avoid echoing the lead-in."""
    t = e["team"]
    mine_b, opp_b = (e["h_before"], e["a_before"]) if t == home else (e["a_before"], e["h_before"])
    mine_a, opp_a = (e["h_after"], e["a_after"]) if t == home else (e["a_after"], e["h_after"])
    b, a_ = mine_b - opp_b, mine_a - opp_a
    hi, lo = max(mine_a, opp_a), min(mine_a, opp_a)
    if mine_b == 0 and opp_b == 0:
        return f"for a {hi}-{lo} lead"
    if a_ == 0:
        return _pv(seed, "sc1", [f"tying the game at {mine_a}", f"to knot it at {mine_a}"])
    if b <= 0 < a_:
        return _pv(seed, "sc2", [f"making it {hi}-{lo}", f"to make it {hi}-{lo}"])
    if b > 0 and a_ > 0:
        return _pv(seed, "sc3", [f"making it {hi}-{lo}", f"to make it {hi}-{lo}", f"for a {a_}-point cushion"])
    return _pv(seed, "sc4", [f"making it {hi}-{lo}", f"to make it {hi}-{lo}", f"to get within {abs(a_)}" if abs(a_) > 1 else "to get within a point"])


def _event_action(e, seed, names):
    k = e["kind"]
    who, qb, y = e.get("who"), e.get("qb"), e["yds"]
    if k == "pass_td":
        if qb and who:
            return _pv(seed, "pt", [f"{qb} hit {who} for a {y}-yard touchdown", f"{qb} found {who} for a {y}-yard score", f"{qb} connected with {who} on a {y}-yard touchdown pass",
                                    f"{qb} threw a {y}-yard touchdown to {who}"])
        return f"a {y}-yard touchdown pass found the end zone"
    if k == "run_td":
        if who:
            if y <= 2:
                return _pv(seed, "rt", [f"{who} pushed in from {_pl(y, 'yard')} out", f"{who} powered in from the {y}", f"{who} scored on a {y}-yard run"])
            return _pv(seed, "rt", [f"{who} broke free for a {y}-yard touchdown run", f"{who} ran {y} yards for a score", f"{who} scored on a {y}-yard run"])
        return f"a {y}-yard run found the end zone"
    if k == "def_td":
        how = e.get("how", "turnover")
        w = who or "a defender"
        if how == "interception":
            return f"{w} returned an interception {y} yards for a touchdown"
        if how == "fumble":
            return f"{w} returned a fumble {y} yards for a touchdown"
        if how == "punt":
            return f"{w} took a punt back {y} yards for a touchdown"
        if how == "kickoff":
            return f"{w} returned the kickoff {y} yards for a touchdown"
        return f"{w} scored on a {y}-yard return"
    if k == "fg":
        if who:
            return _pv(seed, "fg", [f"{who} kicked a {y}-yard field goal", f"{who} connected from {y} yards", f"{who} booted a {y}-yarder"])
        return f"a {y}-yard field goal was good"
    if k == "safety":
        return "the defense forced a safety"
    return "the team scored"


def quarter_story(rc, events, drives, seed):
    """One paragraph per period, built from the scoring plays and the drive results. Returns [(label, text)]."""
    home, away = rc["home"], rc["away"]
    qs = rc.get("quarters") or []
    out = []
    cum_h = cum_a = 0
    seen = set()
    used = set()

    def li(slot, opts, key):
        i = _zlib.crc32(f"{seed}|{key}|{slot}".encode()) % len(opts)
        for k in range(len(opts)):
            c = opts[(i + k) % len(opts)]
            if c not in used:
                used.add(c)
                return c
        return opts[i]
    for qd in qs:
        q = qd["q"]
        qn = 5 if q == "OT" else int(q[1:])
        evs = [e for e in events if e["q"] == qn]
        sents = []
        for j, e in enumerate(evs):
            t = e["team"]
            tn = _nick(t)
            first_game = not seen and e is events[0]
            seen.add(t)
            mine_b, opp_b = (e["h_before"], e["a_before"]) if t == home else (e["a_before"], e["h_before"])
            mine_a, opp_a = (e["h_after"], e["a_after"]) if t == home else (e["a_after"], e["h_after"])
            lead_in = ""
            key = f"{qn}{j}"
            if first_game:
                lead_in = li(0, [f"The {tn} struck first when ", f"The {tn} got on the board first when ", f"The {tn} opened the scoring when "], key)
            elif mine_b - opp_b <= 0 < mine_a - opp_a:
                lead_in = li(1, [f"The {tn} took the lead when ", f"The {tn} went in front when ", f"The {tn} moved ahead when "], key)
            elif mine_a == opp_a:
                lead_in = li(2, [f"The {tn} answered when ", f"The {tn} responded when ", f"The {tn} countered when "], key)
            elif mine_b - opp_b > 0:
                lead_in = li(3, [f"The {tn} added to the lead when ", f"The {tn} stretched the lead when ", f"The {tn} pulled further ahead when ", f"The {tn} widened the gap when "], key)
            else:
                lead_in = li(4, [f"The {tn} fought back when ", f"The {tn} got closer when ", f"The {tn} climbed back into it when ", f"The {tn} stayed in it when "], key)
            act = _event_action(e, f"{seed}{j}", None)
            clock = _left(qn, e["clock"])
            if e["kind"] in ("safety", "def_td") and not lead_in:
                lead_in = ""
            if lead_in:
                sents.append(f"{lead_in}{act} {clock}, {_score_clause(e, home, away, seed + str(j))}.".replace("  ", " ").replace(" ,", ","))
            else:
                sents.append(f"{_cap(act)} {clock}, {_score_clause(e, home, away, seed + str(j))}.".replace("  ", " ").replace(" ,", ","))
            if e["td"] and e.get("pat") == 0 and e.get("pat_done") is None:
                pass
        # drive color: turnovers and failed fourth downs in the period
        acts = {}
        for d in drives or []:
            if d["q"] == qn or (qn == 5 and d["q"] >= 5):
                if d["res"] == "Interception":
                    acts.setdefault("threw an interception", []).append(d["team"])
                elif d["res"] == "Fumble lost":
                    acts.setdefault("lost a fumble", []).append(d["team"])
                elif d["res"] == "Turned over on downs":
                    acts.setdefault("turned it over on downs", []).append(d["team"])
        notes = []
        per_team = {}
        for act_, ts_ in acts.items():
            ts_ = list(dict.fromkeys(ts_))
            if len(ts_) == 2:
                notes.append("both teams " + act_)
            else:
                per_team.setdefault(ts_[0], []).append(act_)
        for t_, a_ in per_team.items():
            notes.append(f"the {_nick(t_)} " + _and(a_))
        if not evs:
            nq = _QN.get(qn, "overtime")
            base = _pv(f"{seed}{qn}", "ns", [f"Neither team scored in the {nq} quarter" if qn != 5 else "Neither team scored in overtime", f"The {nq} quarter passed without a point" if qn != 5 else "Overtime ended without a score"])
            if notes:
                base += "; " + _and(notes[:2])
            sents.append(base + ".")
        elif notes:
            sents.append(_cap(_and(notes[:2])) + " along the way.")
        cum_h += qd["h"]
        cum_a += qd["a"]
        state = ""
        if qn in (1, 3) or qn == 2:
            lead_t = home if cum_h > cum_a else (away if cum_a > cum_h else None)
            sc = f"{max(cum_h, cum_a)}-{min(cum_h, cum_a)}"
            when = {1: "After one quarter", 2: "At halftime", 3: "After three quarters"}[qn]
            state = (f"{when}, the {_nick(lead_t)} led {sc}." if lead_t else (f"{when}, it was still scoreless." if cum_h == 0 else f"{when}, the game was tied {cum_h}-{cum_a}."))
        label = {1: "First quarter", 2: "Second quarter", 3: "Third quarter", 4: "Fourth quarter", 5: "Overtime"}[qn]
        out.append((label, " ".join(sents + ([state] if state else []))))
    return out


# ---- the turning point ------------------------------------------------------------------------------
def turning_point(rc, pg):
    sw = rc.get("swings") or []
    if not sw:
        return None
    b = max(sw, key=lambda s: s["pts"])
    row = None
    if b.get("pid") is not None and "play_id" in pg.columns:
        x = pg[pg["play_id"] == b["pid"]]
        if len(x):
            row = x.iloc[0]
    team = b["team"]
    home = rc["home"]
    wp0 = wp1 = None
    down_txt = ""
    if row is not None:
        h0, h1 = _n(row.get("home_wp")), _n(row.get("home_wp_post"))
        wp0, wp1 = (h0, h1) if team == home else (1 - h0, 1 - h1)
        dn, yd, yl = _n(row.get("down")), _n(row.get("ydstogo")), row.get("yardline_100")
        po = str(row.get("posteam") or "")
        if dn >= 1:
            ords = {1: "first", 2: "second", 3: "third", 4: "fourth"}
            spot = _spotlabel(yl, True)
            down_txt = f"The {_nick(po)} faced {ords.get(int(dn), '')} and {int(yd)}" + (f" from {spot}" if spot else "")
        hs_, as_ = int(_n(row.get("total_home_score"))), int(_n(row.get("total_away_score")))
    q = b["q"]
    when = f"in the {_QN.get(int(b['qn']), 'fourth')} quarter" if int(b["qn"]) <= 4 else "in overtime"
    parts = [f"The game turned {when}, with {_clk(b['t'])} left."]
    if down_txt:
        parts.append(f"{down_txt}.")
    parts.append(f"The play: {b['text']}")
    if wp0 is not None:
        parts.append(f"It moved the {_nick(team)}' win probability from {wp0 * 100:.0f}% to {wp1 * 100:.0f}%, a swing of {b['pts']:.0f} points.")
    else:
        parts.append(f"It was worth {b['pts']:.0f} points of win probability for the {_nick(team)}.")
    return {"text": " ".join(parts), "pid": b.get("pid") if b.get("pt") in ("run", "pass", "punt", "field_goal", "extra_point", "qb_kneel", "qb_spike") else None, "team": team}


# ---- players ------------------------------------------------------------------------------------------
def _rating(att, comp, yds, td, it):
    if att <= 0:
        return None
    a = max(0, min(2.375, (comp / att - 0.3) * 5))
    b = max(0, min(2.375, (yds / att - 3) * 0.25))
    c = max(0, min(2.375, td / att * 20))
    d = max(0, min(2.375, 2.375 - it / att * 25))
    return (a + b + c + d) / 6 * 100


def player_paragraphs(rc, pg, names, posmap):
    """For each team: quarterback, top runner, top receiver, kicker (if notable) and defensive standout. Returns {team: [sentences]}."""
    out = {}
    home, away = rc["home"], rc["away"]
    for t in (rc["winner"] or away, home if (rc["winner"] or away) == away else away):
        if t is None:
            continue
        o = pg[pg["posteam"] == t]
        sents = []
        pa = o[o["play_type"] == "pass"]
        if len(pa):
            top = pa.groupby("passer_player_id").size().sort_values(ascending=False)
            if len(top):
                pid = top.index[0]
                g = pa[pa["passer_player_id"] == pid]
                nm = _pname(names, pid, g["passer_player_name"].iloc[0])
                att, comp = int(_n(g["pass_attempt"].sum())), int(_n(g["complete_pass"].sum()))
                yds, td, it = int(_n(g["passing_yards"].sum())), int(_n(g["pass_touchdown"].sum())), int(_n(g["interception"].sum()))
                sk = int(_n(g["sack"].sum()))
                if nm and att >= 5:
                    rating = _rating(att, comp, yds, td, it)
                    tdt = _tds(td) if td else "no touchdowns"
                    itx = ("an interception" if it == 1 else f"{it} interceptions") if it else "no interceptions"
                    s = f"{nm} completed {comp} of {att} passes for {yds} yards, {tdt} and {itx}"
                    if rating is not None:
                        s += f" (passer rating {rating:.1f})"
                    s += f", and was sacked {sk} time{'s' if sk != 1 else ''}." if sk else "."
                    ru = o[(o["play_type"] == "run") & (o["rusher_player_id"] == pid)]
                    ry = int(_n(ru["rushing_yards"].sum()))
                    if len(ru) and (ry >= 30 or _n(ru["rush_touchdown"].sum()) > 0):
                        s = s[:-1] + f"; he also ran for {ry} yards" + (f" and {_tds(int(_n(ru['rush_touchdown'].sum())))}" if _n(ru["rush_touchdown"].sum()) else "") + "."
                    sents.append(s)
        ru = o[o["play_type"] == "run"]
        if len(ru):
            best = None
            for pid, g in ru.groupby("rusher_player_id"):
                car, yds = int(_n(g["rush_attempt"].sum())), int(_n(g["rushing_yards"].sum()))
                if posmap.get(pid) == "QB" or car < 5:
                    continue
                if best is None or yds > best[2]:
                    best = (pid, car, yds, int(_n(g["rush_touchdown"].sum())), g["rusher_player_name"].iloc[0])
            if best:
                nm = _pname(names, best[0], best[4])
                if nm:
                    s = f"{nm} carried {best[1]} times for {best[2]} yards ({best[2] / max(best[1], 1):.1f} per carry)"
                    s += f" and {_tds(best[3])}." if best[3] else "."
                    sents.append(s)
        if len(pa):
            best = None
            for pid, g in pa[pa["receiver_player_id"].notna()].groupby("receiver_player_id"):
                tg = int(len(g))
                comp = g[g["complete_pass"] == 1]
                yds = int(_n(comp["receiving_yards"].sum()))
                if best is None or yds > best[3]:
                    best = (pid, tg, len(comp), yds, int(_n(comp["pass_touchdown"].sum())), g["receiver_player_name"].iloc[0])
            if best and best[3] >= 25:
                nm = _pname(names, best[0], best[5])
                if nm:
                    s = f"{nm} caught {best[2]} of {best[1]} targets for {best[3]} yards" + (f" and {_tds(best[4])}." if best[4] else ".")
                    sents.append(s)
        fg = o[o["play_type"] == "field_goal"]
        if len(fg) >= 2 or (len(fg) and _n(fg["kick_distance"].max()) >= 50):
            made = fg[fg["field_goal_result"] == "made"]
            kid = fg["kicker_player_id"].dropna()
            kn = _pname(names, kid.iloc[0], fg["kicker_player_name"].iloc[0]) if len(kid) else None
            if kn:
                lg = int(_n(made["kick_distance"].max())) if len(made) else 0
                if len(fg) == 1:
                    sents.append(f"{kn} {'made' if len(made) else 'missed'} a {int(_n(fg['kick_distance'].iloc[0]))}-yard field goal.")
                else:
                    sents.append(f"{kn} made {len(made)} of {len(fg)} field goals" + (f", with a long of {lg}." if lg >= 45 else "."))
        # defense
        dd = pg[pg["defteam"] == t]
        sc = {}
        def add(pid, nm, k, v):
            x = sc.setdefault(pid, {"name": nm, "sk": 0.0, "int": 0, "ff": 0, "s": 0.0})
            x[k] += v
            x["s"] += {"sk": 2.0, "int": 3.0, "ff": 2.0}[k] * v
        for col, wgt in (("sack_player_id", 1.0), ("half_sack_1_player_id", 0.5), ("half_sack_2_player_id", 0.5)):
            if col in dd.columns:
                for pid in dd[col].dropna():
                    add(pid, None, "sk", wgt)
        if "interception_player_id" in dd.columns:
            for pid in dd["interception_player_id"].dropna():
                add(pid, None, "int", 1)
        if "forced_fumble_player_1_player_id" in dd.columns:
            for pid in dd["forced_fumble_player_1_player_id"].dropna():
                add(pid, None, "ff", 1)
        if sc:
            pid, x = max(sc.items(), key=lambda kv: kv[1]["s"])
            nm = _pname(names, pid)
            if nm and x["s"] >= 2:
                bits = []
                if x["sk"]:
                    bits.append(f"{x['sk']:g} sack{'s' if x['sk'] != 1 else ''}")
                if x["int"]:
                    bits.append("an interception" if x["int"] == 1 else f"{int(x['int'])} interceptions")
                if x["ff"]:
                    bits.append("a forced fumble" if x["ff"] == 1 else f"{int(x['ff'])} forced fumbles")
                sents.append(f"On defense, {nm} had {_and(bits)}.")
        out[t] = sents
    return out


# ---- unit grades ------------------------------------------------------------------------------------
_ST_TYPES = ("kickoff", "punt", "field_goal", "extra_point")


def _unit_values(pg, team, opp):
    """Offense pass/run EPA per play, defense pass/run EPA allowed per play and special-teams EPA for one team in one game."""
    e = pg[pg["epa"].notna()] if "epa" in pg.columns else pg.iloc[0:0]
    o = e[(e["posteam"] == team) & e["play_type"].isin(["run", "pass"])]
    d = e[(e["defteam"] == team) & e["play_type"].isin(["run", "pass"])]
    def mean_(x, pt):
        x = x[x["play_type"] == pt]
        return (float(x["epa"].mean()), int(len(x))) if len(x) >= 6 else (None, int(len(x)))
    st1 = e[(e["posteam"] == team) & e["play_type"].isin(_ST_TYPES)]["epa"].sum()
    st2 = e[(e["defteam"] == team) & e["play_type"].isin(["kickoff", "punt"])]["epa"].sum()
    return {"off_pass": mean_(o, "pass")[0], "off_run": mean_(o, "run")[0], "def_pass": mean_(d, "pass")[0], "def_run": mean_(d, "run")[0], "st": float(st1 - st2)}


@st.cache_data(show_spinner=False)
def grade_dist(_pbp, season, n_final):
    """Every team-game of the season so far, so a single game's efficiency can be ranked against all of them."""
    if _pbp is None or "epa" not in _pbp.columns:
        return None
    d = _pbp[_pbp["epa"].notna() & _pbp["posteam"].notna() & _pbp["game_id"].notna()]
    vals = {"off_pass": [], "off_run": [], "def_pass": [], "def_run": [], "st": []}
    for gid, g in d.groupby("game_id"):
        ts = [t for t in g["posteam"].dropna().unique() if t]
        if len(ts) != 2:
            continue
        for t, o in ((ts[0], ts[1]), (ts[1], ts[0])):
            u = _unit_values(g, t, o)
            for k in vals:
                if u[k] is not None:
                    vals[k].append(u[k])
    if min(len(v) for v in vals.values()) < 30:
        return None
    return {k: np.sort(np.asarray(v)) for k, v in vals.items()}


def _pctl(arr, x, higher_better=True):
    if x is None:
        return None
    p = float(np.searchsorted(arr, x, side="right")) / len(arr) * 100
    return p if higher_better else 100 - p + (100.0 / len(arr))


def _letter(p):
    if p is None:
        return "-"
    for cut, l in ((93, "A+"), (85, "A"), (77, "A-"), (68, "B+"), (58, "B"), (48, "B-"), (38, "C+"), (28, "C"), (20, "C-"), (12, "D")):
        if p >= cut:
            return l
    return "F"


def unit_grades(rc, pg, dist):
    """{team: [(unit, letter, percentile, detail)]}. A grade is the game's efficiency ranked against every team-game this season."""
    if not dist:
        return None
    out = {}
    home, away = rc["home"], rc["away"]
    for t, o in ((away, home), (home, away)):
        u = _unit_values(pg, t, o)
        rows = []
        for key, label, hib, unit_txt in (("off_pass", "Passing offense", True, "EPA per dropback"), ("off_run", "Rushing offense", True, "EPA per carry"),
                                          ("def_pass", "Pass defense", False, "EPA allowed per dropback"), ("def_run", "Run defense", False, "EPA allowed per carry"),
                                          ("st", "Special teams", True, "total EPA")):
            v = u[key]
            p = _pctl(dist[key], v, hib)
            rows.append((label, _letter(p), p, (f"{v:+.2f} {unit_txt}" if v is not None else "too few plays")))
        out[t] = rows
    return out


# ---- extended team stats ------------------------------------------------------------------------------
def deep_stats(rc, pg):
    home, away = rc["home"], rc["away"]
    drives = rc.get("drives") or []
    res = {}
    for t in (away, home):
        o = pg[(pg["posteam"] == t) & pg["play_type"].isin(["run", "pass"])]
        pa, ru = o[o["play_type"] == "pass"], o[o["play_type"] == "run"]
        mine = pg[pg["posteam"] == t]
        pen = pg[(pg["penalty"] == 1) & (pg["penalty_team"] == t)] if "penalty_team" in pg.columns else pg.iloc[0:0]
        dr = [d for d in drives if d["team"] == t]
        rz = [d for d in dr if d["inside20"]]
        y = pd.to_numeric(o["yards_gained"], errors="coerce").fillna(0)
        big = int((((o["play_type"] == "run") & (y >= 10)) | ((o["play_type"] == "pass") & (pd.to_numeric(o["complete_pass"], errors="coerce").fillna(0) == 1) & (y >= 20))).sum())
        top = sum(_mmss(d["top"]) for d in dr)
        yds = _n(pd.to_numeric(o["yards_gained"], errors="coerce").sum())
        sky = -_n(pd.to_numeric(pa[pa["sack"] == 1]["yards_gained"], errors="coerce").sum()) if "sack" in pa.columns else 0
        f4c, f4f = int(_n(mine["fourth_down_converted"].sum())) if "fourth_down_converted" in mine.columns else 0, int(_n(mine["fourth_down_failed"].sum())) if "fourth_down_failed" in mine.columns else 0
        res[t] = {"yds": yds, "plays": len(o), "ypp": yds / max(len(o), 1), "att": int(_n(pa["pass_attempt"].sum())), "comp": int(_n(pa["complete_pass"].sum())), "pyds": int(_n(pa["passing_yards"].sum())),
                  "sacks": int(_n(pa["sack"].sum())), "sky": int(sky), "car": int(len(ru)), "ryds": int(_n(ru["rushing_yards"].sum())), "third": (int(_n(mine["third_down_converted"].sum())), int(_n(mine["third_down_converted"].sum()) + _n(mine["third_down_failed"].sum()))),
                  "fourth": (f4c, f4c + f4f), "rz": (sum(1 for d in rz if d["res"] == "Touchdown"), len(rz)), "big": big, "to": int(_n(o["interception"].sum()) + _n(o["fumble_lost"].sum())),
                  "pen": (int(len(pen)), int(_n(pen["penalty_yards"].sum()))), "top": top, "ppd": (sum(d["pts"] for d in dr) / len(dr)) if dr else 0.0, "drives": len(dr),
                  "succ": (float(pd.to_numeric(o["success"], errors="coerce").mean()) if "success" in o.columns and len(o) else None), "epa": _epa(o)}
    a, h = res[away], res[home]
    def row(label, va, vh, fa, fh_, better=None):
        w = None
        if better is not None:
            ka, kh = better(a), better(h)
            if ka is not None and kh is not None and abs(ka - kh) > 1e-9:
                w = "a" if ka > kh else "h"
        return (label, fa(a), fh_(h), w)
    rows = [
        row("Total yards (net)", 0, 0, lambda x: f"{x['yds']:.0f}", lambda x: f"{x['yds']:.0f}", lambda x: x["yds"]),
        row("Yards per play", 0, 0, lambda x: f"{x['ypp']:.1f}", lambda x: f"{x['ypp']:.1f}", lambda x: x["ypp"]),
        row("Passing", 0, 0, lambda x: f"{x['comp']}/{x['att']}, {x['pyds']} yds", lambda x: f"{x['comp']}/{x['att']}, {x['pyds']} yds", lambda x: x["pyds"]),
        row("Rushing", 0, 0, lambda x: f"{x['car']} for {x['ryds']} ({x['ryds'] / max(x['car'], 1):.1f})", lambda x: f"{x['car']} for {x['ryds']} ({x['ryds'] / max(x['car'], 1):.1f})", lambda x: x["ryds"]),
        row("Sacks taken (yards lost)", 0, 0, lambda x: f"{x['sacks']} (-{x['sky']})", lambda x: f"{x['sacks']} (-{x['sky']})", lambda x: -x["sacks"]),
        row("Third downs", 0, 0, lambda x: f"{x['third'][0]}/{x['third'][1]}", lambda x: f"{x['third'][0]}/{x['third'][1]}", lambda x: (x["third"][0] / x["third"][1]) if x["third"][1] else None),
        row("Fourth downs", 0, 0, lambda x: f"{x['fourth'][0]}/{x['fourth'][1]}", lambda x: f"{x['fourth'][0]}/{x['fourth'][1]}"),
        row("Red zone touchdowns", 0, 0, lambda x: f"{x['rz'][0]}/{x['rz'][1]}", lambda x: f"{x['rz'][0]}/{x['rz'][1]}", lambda x: (x["rz"][0] / x["rz"][1]) if x["rz"][1] else None),
        row("Big plays (10+ run, 20+ catch)", 0, 0, lambda x: str(x["big"]), lambda x: str(x["big"]), lambda x: x["big"]),
        row("Giveaways", 0, 0, lambda x: str(x["to"]), lambda x: str(x["to"]), lambda x: -x["to"]),
        row("Penalties", 0, 0, lambda x: f"{x['pen'][0]}-{x['pen'][1]}", lambda x: f"{x['pen'][0]}-{x['pen'][1]}", lambda x: -x["pen"][1]),
        row("Time of possession", 0, 0, lambda x: f"{x['top'] // 60}:{x['top'] % 60:02d}", lambda x: f"{x['top'] // 60}:{x['top'] % 60:02d}", lambda x: x["top"]),
        row("Points per drive", 0, 0, lambda x: f"{x['ppd']:.2f}", lambda x: f"{x['ppd']:.2f}", lambda x: x["ppd"]),
        row("Success rate", 0, 0, lambda x: f"{x['succ'] * 100:.0f}%" if x["succ"] is not None else "-", lambda x: f"{x['succ'] * 100:.0f}%" if x["succ"] is not None else "-", lambda x: x["succ"]),
        row("EPA per play", 0, 0, lambda x: f"{x['epa']:+.2f}" if x["epa"] is not None else "-", lambda x: f"{x['epa']:+.2f}" if x["epa"] is not None else "-", lambda x: x["epa"]),
    ]
    return rows


# ---- headline, lede, what it means, preview vs reality ----------------------------------------------------
def recap_headline(rc, stars):
    w = rc.get("winner")
    home, away = rc["home"], rc["away"]
    seed = f"{rc['season']}|{rc['week']}|{away}|{home}|rc"
    hs, as_ = rc["hs"], rc["as"]
    if w is None:
        return f"{_cap(_nick(away))} and {_nick(home)} play to a {hs}-{as_} tie"
    l = away if w == home else home
    ws, ls = max(hs, as_), min(hs, as_)
    m = ws - ls
    W, L = _nick(w), _nick(l)
    sc = f"{ws}-{ls}"
    if rc.get("ot"):
        return _pv(seed, "h", [f"{W} survive {L} {sc} in overtime", f"{W} outlast {L} {sc} in overtime", f"Overtime belongs to the {W}, who beat the {L} {sc}"])
    if ls == 0:
        return _pv(seed, "h", [f"{W} blank {L} {sc}", f"{W} shut out {L} {sc}"])
    if rc.get("trailed_after_q3") and rc.get("max_deficit", 0) >= 7:
        return _pv(seed, "h", [f"{W} rally from {rc['max_deficit']} down to beat {L} {sc}", f"{W} storm back to top {L} {sc}", f"Fourth-quarter comeback lifts {W} past {L} {sc}"])
    if rc.get("upset"):
        return _pv(seed, "h", [f"{W} stun {L} {sc}", f"Upset alert: {W} knock off {L} {sc}", f"{W} pull the upset, beating {L} {sc}"])
    if m >= 21:
        return _pv(seed, "h", [f"{W} rout {L} {sc}", f"{W} cruise past {L} {sc}", f"{W} dominate {L} {sc}"])
    if ws + ls >= 58:
        return _pv(seed, "h", [f"{W} win a shootout over {L}, {sc}", f"{W} outscore {L} {sc} in a high-scoring game"])
    if m <= 3:
        return _pv(seed, "h", [f"{W} hold off {L} {sc}", f"{W} edge {L} {sc}", f"{W} survive a close one against {L}, {sc}"])
    if ws + ls <= 30:
        return _pv(seed, "h", [f"{W} win a defensive slugfest, {sc} over {L}", f"{W} grind out a {sc} win over {L}"])
    return _pv(seed, "h", [f"{W} beat {L} {sc}", f"{W} top {L} {sc}", f"{W} get past {L} {sc}", f"{W} defeat {L} {sc}"])


def recap_lede(rc, lines, stars, meta):
    """The opening paragraph: who won and where, what kind of game it was, how the lead moved, and who starred."""
    parts = []
    w = rc.get("winner")
    stadium = meta.get("stadium") or ""
    day = meta.get("day") or ""
    seed = f"{rc['season']}|{rc['week']}|{rc['home']}|lede"
    where = (f" {day}" if day else "") + (f" at {stadium}" if stadium else "")
    if w is None:
        parts.append(f"The {_nick(rc['away'])} and {_nick(rc['home'])} played to a {rc['as']}-{rc['hs']} tie{where}.")
    else:
        l = rc["away"] if w == rc["home"] else rc["home"]
        ws, ls = max(rc["hs"], rc["as"]), min(rc["hs"], rc["as"])
        verb = _pv(seed, "v", ["beat", "defeated", "got past", "topped"]) if ws - ls > 3 else _pv(seed, "v", ["edged", "held off", "outlasted", "squeaked past"])
        parts.append(f"The {_nick(w)} {verb} the {_nick(l)} {ws}-{ls}{' in overtime' if rc['ot'] else ''}{where}.")
        m, tot = ws - ls, ws + ls
        tone = []
        if m <= 3:
            tone.append("a one-possession nail-biter")
        elif m >= 21:
            tone.append("a blowout")
        elif m >= 14:
            tone.append("a comfortable win")
        if tot >= 55:
            tone.append(f"a shootout with {tot} combined points")
        elif tot <= 30:
            tone.append(f"a defensive grind with only {tot} combined points")
        if tone:
            parts.append("It was " + " and ".join(tone) + ".")
        if rc.get("has_pbp"):
            if rc.get("never_trailed") and rc.get("max_lead", 0) >= 7:
                parts.append(f"The {_nick(w)} never trailed" + (f" and led by as many as {rc['max_lead']}." if rc["max_lead"] >= 10 else "."))
            elif rc.get("max_deficit", 0) >= 7:
                parts.append(f"The {_nick(w)} came back from {rc['max_deficit']} down" + (" and trailed going into the fourth quarter." if rc.get("trailed_after_q3") else "."))
            if rc.get("lead_changes", 0) >= 3:
                parts.append(f"The lead changed hands {rc['lead_changes']} times.")
            st_ = rc.get("stats", {})
            if st_ and w in st_ and l in st_:
                sw, sl = st_[w], st_[l]
                if abs(sw["giveaways"] - sl["giveaways"]) >= 2:
                    t_ = w if sw["giveaways"] < sl["giveaways"] else l
                    parts.append(f"The {_nick(t_)} won the turnover battle, {min(sw['giveaways'], sl['giveaways'])} giveaway{'s' if min(sw['giveaways'], sl['giveaways']) != 1 else ''} to {max(sw['giveaways'], sl['giveaways'])}.")
                elif abs(sw["yards"] - sl["yards"]) >= 75:
                    big = w if sw["yards"] > sl["yards"] else l
                    parts.append(f"The {_nick(big)} outgained their opponent {max(sw['yards'], sl['yards']):.0f} yards to {min(sw['yards'], sl['yards']):.0f}.")
        if rc.get("weather"):
            parts.append(f"The game was played in {rc['weather']}.")
        if rc.get("upset"):
            pw = (rc["mkt_p_home"] if w == rc["home"] else 1 - rc["mkt_p_home"]) * 100
            parts.append(f"It was an upset: the betting market gave the {_nick(w)} only about {pw:.0f}% before kickoff.")
    if stars:
        s0 = stars[0]
        parts.append(f"{s0['name']} led the way for the {_nick(s0['team'])}: {s0['line']}.")
    return " ".join(p for p in parts if p)


def what_it_means(rc, sched, season, week, st_before, st_after, odds, R, ctx_extra):
    """Where each team stands now, how the playoff odds moved, and who is next."""
    home, away = rc["home"], rc["away"]
    sents = []
    teams = [rc["winner"], (away if rc["winner"] == home else home)] if rc["winner"] else [away, home]
    for t in teams:
        if t is None or st_after is None or t not in st_after.index:
            continue
        r = st_after.loc[t]
        kind, phrase = position_label(st_after, t)
        rec = _rec(int(r["w"]), int(r["l"]), int(r["t"]))
        verb = "improve to" if (rc["winner"] == t) else ("fall to" if rc["winner"] else "move to")
        s = f"The {_nick(t)} {verb} {rec}" + (f" and {phrase}." if phrase else ".")
        sents.append(s)
    od = []
    for t in teams:
        if t and odds is not None and t in odds.index:
            b, a = float(odds.loc[t, "playoffs_before"]), float(odds.loc[t, "playoffs_after"])
            db, da = float(odds.loc[t, "division_before"]), float(odds.loc[t, "division_after"])
            if abs(a - b) >= 1.0:
                s = f"{_nick(t)}' playoff odds went from {b:.0f}% to {a:.0f}%"
                if abs(da - db) >= 2.0 and TEAM_DIV.get(t):
                    s += f", and their chance of winning the {TEAM_DIV[t]} from {db:.0f}% to {da:.0f}%"
                od.append(s + ".")
    nxt = []
    for t in teams:
        if t is None:
            continue
        g = sched[(sched["season"] == season) & (sched["week"] > week) & ((sched["home_team"] == t) | (sched["away_team"] == t))].sort_values("week")
        if len(g):
            r = g.iloc[0]
            home_g = r["home_team"] == t
            opp = r["away_team"] if home_g else r["home_team"]
            txt = f"The {_nick(t)} next play {'the ' + _nick(opp) + ' at home' if home_g else 'at the ' + _nick(opp)} ({week_label(int(r['week']))})"
            if R is not None and opp in R.get("off", {}) and t in R.get("off", {}):
                try:
                    p = _quick_p(R, r["home_team"], r["away_team"], str(r.get("location", "")).lower() == "neutral")
                    pt = p if home_g else 1 - p
                    txt += f", where the ratings give them {pt * 100:.0f}%"
                except Exception:
                    pass
            nxt.append(txt + ".")
    return sents, od, nxt


def preview_vs_reality(rc, pg, tabs):
    """What the model expected before kickoff, and which pre-game strengths showed up on the field."""
    sents = []
    home, away = rc["home"], rc["away"]
    m = rc.get("model")
    hs, as_ = rc["hs"], rc["as"]
    if m:
        fav = home if m["p_home"] >= 0.5 else away
        pf = max(m["p_home"], 1 - m["p_home"])
        act = hs - as_
        right = (rc["winner"] == fav) if rc["winner"] else None
        s = f"Before kickoff the model made the {_nick(fav)} {pf * 100:.0f}% favorites, projecting {_nick(home if m['pred_m'] >= 0 else away)} by {abs(m['pred_m']):.1f} and {m['pred_total']:.0f} total points."
        if right is not None:
            s += f" The result: {'it had the winner right' if right else 'it had the winner wrong'}, missing the final margin by {abs(act - m['pred_m']):.1f} points and the total by {abs(hs + as_ - m['pred_total']):.1f}."
        sents.append(s)
        if rc.get("spread") is not None:
            em, el = abs(act - m["pred_m"]), abs(act - rc["spread"])
            sents.append(f"On the margin the model was {'closer' if em < el else 'further off'} than the betting line ({em:.1f} points off vs {el:.1f}).")
    if tabs and len(pg):
        cands = []
        for off_t, def_t in ((away, home), (home, away)):
            o = pg[(pg["posteam"] == off_t) & pg["play_type"].isin(["run", "pass"])]
            e = _epa(o)
            if e is None or off_t not in tabs or def_t not in tabs:
                continue
            exp = tabs[off_t]["off_all"]
            cands.append((abs(e - exp), off_t, def_t, e, exp, tabs[off_t]["r_off_all"], tabs[def_t]["r_def_all"]))
        if cands:
            _, o_t, d_t, e, exp, ro, rd = max(cands)
            better = e > exp
            sents.append(f"The {_nick(o_t)}' offense (ranked {_ord(ro)} in EPA per play coming in) produced {e:+.2f} per play against a {_nick(d_t)} defense ranked {_ord(rd)}, "
                         f"{'above' if better else 'below'} its season average of {exp:+.2f}.")
    return sents


# ---- the extra pieces as HTML ---------------------------------------------------------------------------
GRADE_CSS = """<style>
.gc-hl{font-size:1.25rem;font-weight:800;line-height:1.25;margin:.6rem 0 .25rem}
.gc-dek{font-size:.82rem;opacity:.75;margin:0 0 .5rem}
.gc-kick{font-size:.7rem;letter-spacing:.08em;font-weight:700;opacity:.7;margin-top:.4rem}
.gc-q b{display:block;font-size:.74rem;letter-spacing:.05em;text-transform:uppercase;opacity:.7;margin-top:.55rem}
.gc-p{font-size:.95rem;line-height:1.55;margin:.25rem 0 .55rem}
.gc-cmp{display:grid;grid-template-columns:1fr auto 1fr;gap:.2rem .7rem;align-items:center;font-size:.84rem;margin:.1rem 0}
.gc-cmp b{text-align:center;opacity:.75;font-weight:600;font-size:.76rem}
.gc-cmp span:first-child{text-align:right}
.gc-cmp .gc-win{font-weight:800;color:#16a34a}
.gc-watch{display:grid;grid-template-columns:1fr 1fr;gap:.6rem}
@media (max-width:640px){.gc-watch{grid-template-columns:1fr}}
.gc-wcard{border-radius:10px;padding:.5rem .7rem;background:rgba(148,163,184,.10);border-left:4px solid #64748b;font-size:.85rem}
.gc-wcard div{margin:.15rem 0}
.gc-wcard small{opacity:.7}
.gc-gr{width:100%;border-collapse:collapse;font-size:.84rem;border:none !important;color:inherit}
.gc-gr tr,.gc-gr th,.gc-gr td{background:transparent !important;border:none !important;border-bottom:1px solid rgba(255,255,255,.10) !important;color:inherit;padding:.3rem .4rem;text-align:center;vertical-align:middle}
.gc-gr th{font-size:.72rem;text-transform:uppercase;letter-spacing:.04em;opacity:.7;font-weight:600}
.gc-gr td:first-child{text-align:left;font-weight:600}
.gc-gr small{display:block;opacity:.6;font-size:.7rem}
.gc-g{display:inline-block;min-width:2.1rem;padding:.1rem .35rem;border-radius:7px;font-weight:800}
.gc-gA{background:rgba(22,163,74,.22);color:#16a34a}.gc-gB{background:rgba(101,163,13,.2);color:#65a30d}.gc-gC{background:rgba(202,138,4,.2);color:#ca8a04}
.gc-gD{background:rgba(234,88,12,.2);color:#ea580c}.gc-gF{background:rgba(220,38,38,.2);color:#dc2626}
.gc-turn{border-left:4px solid #facc15;background:rgba(250,204,21,.07);padding:.5rem .75rem;border-radius:6px;font-size:.93rem;line-height:1.5}
.gc-deciding{border-left:4px solid #22c55e;background:rgba(34,197,94,.07);padding:.45rem .75rem;border-radius:6px;font-size:.93rem;margin:.3rem 0}
.gc-wrap{border-radius:14px;padding:.8rem 1rem;background:linear-gradient(120deg,#1e293b 0%,#0f172a 100%);color:#e2e8f0;margin:.3rem 0 .8rem}
.gc-wrap h4{margin:.1rem 0 .4rem;font-size:1rem;color:#facc15}
.gc-wrap div{font-size:.88rem;line-height:1.45;margin:.3rem 0}
.gc-wrap b{color:#f8fafc}
</style>"""


def _gcls(letter):
    return "gc-g" + (letter[:1] if letter[:1] in "ABCDF" else "C")


def grades_html(rc, grades):
    if not grades:
        return ""
    a, h = rc["away"], rc["home"]
    esc = _html.escape
    rows = []
    for (la, ga, pa_, da), (lh, gh, ph, dh) in zip(grades[a], grades[h]):
        def cell(g, p, d):
            return f'<td><span class="gc-g {_gcls(g)}">{esc(g)}</span><small>{esc(d)}' + (f" · better than {p:.0f}% of team games" if p is not None else "") + "</small></td>"
        rows.append(f"<tr><td>{esc(la)}</td>{cell(ga, pa_, da)}{cell(gh, ph, dh)}</tr>")
    return ('<div class="rc-h">Unit grades</div><div class="rc-scroll"><table class="gc-gr"><tr><th></th>' + f"<th>{esc(a)}</th><th>{esc(h)}</th></tr>" + "".join(rows) + "</table></div>"
            '<p class="rc-p rc-dim" style="font-size:.78rem">Each grade ranks this game\'s efficiency (expected points added per play) against every team performance so far this season: A means among the best, F among the worst. '
            "Defense is graded on what it allowed.</p>")


def deep_stats_html(rc, rows):
    esc = _html.escape
    body = []
    for lab, va, vh, w in rows:
        ca = ' class="gc-win"' if w == "a" else ""
        ch = ' class="gc-win"' if w == "h" else ""
        body.append(f'<div class="gc-cmp"><span{ca} style="text-align:right">{esc(va)}</span><b style="text-align:center">{esc(lab)}</b><span{ch} style="text-align:left">{esc(vh)}</span></div>')
    return f'<div class="rc-h">Team stats · {esc(rc["away"])} left, {esc(rc["home"])} right</div>' + "".join(body) + '<p class="rc-p rc-dim" style="font-size:.78rem">The better number in each row is in green.</p>'


# =====================================================================
# GAME CENTER (v15): putting the pieces on the page
# =====================================================================
@st.cache_data(show_spinner=False)
def odds_shift(_R, _sched, season, week, decay, alpha, version):
    """Playoff and division odds for every team just before and just after a week's games, using the same ratings both times, so the change is purely the results."""
    def blank(from_week):
        m = _sched.copy()
        mask = (m["season"] == season) & (m["week"] >= from_week)
        m.loc[mask, ["home_score", "away_score"]] = np.nan
        return m
    out = {}
    for tag, frm, k in (("before", week, 0), ("after", week + 1, 1)):
        ss = sim_season(_R, blank(frm), season, 3000, 11, int(version) * 1000 + int(week) * 10 + k, decay, alpha)
        for i, t in enumerate(ss["teams"]):
            out.setdefault(t, {})[f"playoffs_{tag}"] = float(ss["stat"]["playoffs"][i]) * 100
            out.setdefault(t, {})[f"division_{tag}"] = float(ss["stat"]["division"][i]) * 100
    return pd.DataFrame.from_dict(out, orient="index")


def recap_hero(rc):
    """The score card: team colors, quarter-by-quarter table and how the final compared with the line."""
    esc = _html.escape
    home, away, hs, as_ = rc["home"], rc["away"], rc["hs"], rc["as"]
    ca, ch = card_color(away), card_color(home)
    wa, wh = ("", "rc-dim") if as_ > hs else (("rc-dim", "") if hs > as_ else ("", ""))
    tag = ("Final / OT" if rc["ot"] else "Final")
    top = [f'<div class="g7card g7hero" style="background:linear-gradient(100deg,{ca}d9 0%,#0f172a 46%,#0f172a 54%,{ch}d9 100%)">'
           f'<div class="g7top"><span>{esc(tag)} · {esc(week_label(rc["week"]))}</span><span>{esc(rc["date"])}</span></div>'
           f'<div class="g7row"><div class="g7team {wa}">{esc(away)}<div class="rc-score">{as_}</div></div><div class="g7at">@</div><div class="g7team r {wh}">{esc(home)}<div class="rc-score">{hs}</div></div></div>']
    if rc.get("quarters"):
        hd = "".join(f"<th>{esc(q['q'])}</th>" for q in rc["quarters"])
        top.append(f'<table class="rc-q"><tr><th></th>{hd}<th>T</th></tr><tr><td>{esc(away)}</td>' + "".join(f"<td>{q['a']}</td>" for q in rc["quarters"]) + f"<td>{as_}</td></tr>"
                   f'<tr><td>{esc(home)}</td>' + "".join(f"<td>{q['h']}</td>" for q in rc["quarters"]) + f"<td>{hs}</td></tr></table>")
    lr = line_result(rc)
    if lr:
        top.append(f'<div class="g7sub">{esc(lr)}</div>')
    top.append("</div>")
    return "".join(top)


def stars_html(stars):
    if not stars:
        return ""
    esc = _html.escape
    meds = ["#facc15", "#cbd5e1", "#f59e0b"]
    return ('<div class="rc-h">Players of the game</div><div class="g7grid">' + "".join(
        f'<div class="g7card" style="background:linear-gradient(120deg,{card_color(s["team"])}d9 0%,#0f172a 75%)"><div class="g7top"><span style="color:{meds[i]}">&#9733; STAR {i + 1}</span><span>{esc(s["team"])}</span></div>'
        f'<div class="g7row"><div class="g7team" style="font-size:1.25rem">{esc(str(s["name"]))}</div></div><div class="g7sub">{esc(s["line"])}</div></div>' for i, s in enumerate(stars)) + "</div>")


# ---- preview page ------------------------------------------------------------------------------------
def preview_html(pvw, full):
    esc = _html.escape
    a, h = pvw["away"], pvw["home"]
    out = [f'<div class="gc-kick">{esc(pvw["kicker"])}</div><div class="gc-hl">{esc(pvw["headline"])}</div>']
    if pvw["dek"]:
        out.append(f'<div class="gc-dek">{esc(pvw["dek"])}</div>')
    if not full:
        out.append(f'<p class="gc-p">{esc(pvw["short"])}</p>')
        return "".join(out)
    P = pvw["paras"]
    if P["setup"]:
        out.append(f'<p class="gc-p">{esc(P["setup"])}</p>')
    for t, key in ((a, "away"), (h, "home")):
        if P[key]:
            out.append(f'<div class="rc-h">{esc(_city(t))} {esc(_nick(t))}</div><p class="gc-p">{esc(P[key])}</p>')
    if P["matchup"]:
        out.append(f'<div class="rc-h">Matchup and conditions</div><p class="gc-p">{esc(P["matchup"])}</p>')
    if P["pick"]:
        out.append(f'<div class="rc-h">What the simulator says</div><p class="gc-p">{esc(P["pick"])}</p>')
    rows = "".join(f'<div class="gc-cmp"><span style="text-align:right">{esc(va)}</span><b style="text-align:center">{esc(lab)}</b><span style="text-align:left">{esc(vh)}</span></div>' for lab, va, vh in pvw["compare"])
    out.append(f'<div class="rc-h">By the numbers · {esc(a)} left, {esc(h)} right</div>{rows}')
    w = pvw["watch"]
    cards = []
    for t in (a, h):
        if w.get(t):
            lines = "".join(f'<div><b>{esc(x["name"])}</b> <small>{esc(x["pos"])}</small><br><small>{esc(x["line"])}</small></div>' for x in w[t])
            cards.append(f'<div class="gc-wcard" style="border-left-color:{card_color(t)}"><div style="font-weight:800">{esc(_nick(t))}</div>{lines}</div>')
    if cards:
        out.append('<div class="rc-h">Players to watch (season numbers)</div><div class="gc-watch">' + "".join(cards) + "</div>")
    return "".join(out)


# ---- recap page --------------------------------------------------------------------------------------
def deep_segments(rc, stars, lines, results, deep):
    """The full recap as an ordered list of pieces. ('html', text), ('watch', play_id), ('charts', None) and ('swings', [(html, play_id)]) so the app can place buttons between them."""
    esc = _html.escape
    seg = [("html", recap_hero(rc))]
    seg.append(("html", f'<div class="gc-hl">{esc(deep["headline"])}</div>' + (f'<div class="gc-dek">{esc(deep["dek"])}</div>' if deep.get("dek") else "") + f'<p class="gc-p">{esc(deep["lede"])}</p>'))
    if not rc["has_pbp"]:
        seg.append(("html", '<p class="rc-p rc-dim">Play-by-play for this game has not been published yet (it usually posts the next morning). The quarter-by-quarter story, player paragraphs, unit grades, '
                            'extended stats and the replay will fill in then.</p>'))
        seg.append(("html", bet_html(rc)))
        if deep.get("pvr"):
            seg.append(("html", '<div class="rc-h">Preview vs reality</div>' + "".join(f'<p class="gc-p">{esc(s)}</p>' for s in deep["pvr"])))
        seg.append(("html", deep.get("means_html", "")))
        if results:
            seg.append(("html", '<div class="rc-h">Your results</div>' + "".join(f'<p class="rc-p">{esc(s)}</p>' for s in results)))
        return seg
    if deep.get("quarters"):
        seg.append(("html", '<div class="rc-h">Quarter by quarter</div><div class="gc-q">' + "".join(f"<b>{esc(l)}</b><p class='gc-p'>{esc(t)}</p>" for l, t in deep["quarters"]) + "</div>"))
    tp = deep.get("turn")
    if tp:
        seg.append(("html", f'<div class="rc-h">The turning point</div><div class="gc-turn">{esc(tp["text"])}</div>'))
        if tp.get("pid") is not None:
            seg.append(("watch", tp["pid"]))
    if rc.get("why"):
        seg.append(("html", f'<div class="rc-h">What decided it</div>' + f'<div class="gc-deciding"><b>{esc(rc["why"][0])}</b></div>' + ("<ul class=\"rc-why\">" + "".join(f"<li>{esc(s)}</li>" for s in rc["why"][1:]) + "</ul>" if len(rc["why"]) > 1 else "")))
    svg = _wp_svg(rc)
    if svg:
        seg.append(("html", '<div class="rc-h">How the win chance moved</div>' + svg))
    if deep.get("players"):
        body = ""
        for t, ss in deep["players"].items():
            if ss:
                body += f'<div class="rc-h">{esc(_nick(t))}</div><p class="gc-p">{esc(" ".join(ss))}</p>'
        seg.append(("html", '<div class="rc-h" style="font-size:.9rem;opacity:1">The performances</div>' + body + stars_html(stars)))
    elif stars:
        seg.append(("html", stars_html(stars)))
    if deep.get("grades_html"):
        seg.append(("html", deep["grades_html"]))
    if deep.get("stats_html"):
        seg.append(("html", deep["stats_html"]))
    seg.append(("html", bet_html(rc)))
    if deep.get("pvr"):
        seg.append(("html", '<div class="rc-h">Preview vs reality</div>' + "".join(f'<p class="gc-p">{esc(s)}</p>' for s in deep["pvr"])))
    seg.append(("charts", None))
    p = recap_parts(rc, [], [], [])
    if p["swings"]:
        seg.append(("swings", (p["swings_head"], p["swings"])))
    dh = drives_html(rc)
    if dh:
        seg.append(("html", dh))
    seg.append(("html", deep.get("means_html", "")))
    if results:
        seg.append(("html", '<div class="rc-h">Your results</div>' + "".join(f'<p class="rc-p">{esc(s)}</p>' for s in results)))
    return seg


def means_html(sents, odds_s, nxt):
    esc = _html.escape
    if not (sents or odds_s or nxt):
        return ""
    body = ""
    if sents:
        body += f'<p class="gc-p">{esc(" ".join(sents))}</p>'
    if odds_s:
        body += f'<p class="gc-p">{esc(" ".join(odds_s))}</p><p class="rc-p rc-dim" style="font-size:.78rem">Odds come from the season simulation with today\'s ratings; the "before" number replays the standings as if this week\'s games had not been played, so the change is just the results.</p>'
    if nxt:
        body += f'<p class="gc-p">{esc(" ".join(nxt))}</p>'
    return '<div class="rc-h">What it means</div>' + body


# ---- the weekly wrap-up --------------------------------------------------------------------------------
def week_wrapup(items, week, partial=False):
    """items: [{'rc': recap dict (with model attached), 'stars': [...]}]. Returns HTML or ''."""
    esc = _html.escape
    fin = [x for x in items if x["rc"]]
    if not fin:
        return ""
    lines = []
    tot_pts = sum(x["rc"]["hs"] + x["rc"]["as"] for x in fin)
    mk = [x["rc"] for x in fin if x["rc"].get("mkt_p_home") is not None and x["rc"]["winner"]]
    fav_w = sum(1 for r in mk if (r["mkt_p_home"] >= 0.5) == (r["winner"] == r["home"]))
    summ = f"{_pl(len(fin), 'game')}, {tot_pts / len(fin):.1f} points per game"
    if mk:
        summ += f"; the betting favorite won {fav_w} of {len(mk)}"
    lines.append(f"<div><b>This week:</b> {esc(summ)}.</div>")
    ups = []
    for r in mk:
        wp = r["mkt_p_home"] if r["winner"] == r["home"] else 1 - r["mkt_p_home"]
        if wp < 0.45:
            ups.append((wp, r))
    if ups:
        wp, r = min(ups, key=lambda t: t[0])
        l = r["away"] if r["winner"] == r["home"] else r["home"]
        lines.append(f"<div><b>Upset of the week:</b> {esc(_nick(r['winner']))} beat the {esc(_nick(l))} {max(r['hs'], r['as'])}-{min(r['hs'], r['as'])}; the market gave them {wp * 100:.0f}%.</div>")
    elif len(mk) >= 4:
        lines.append("<div><b>Upset of the week:</b> none, since every winner with a posted line was the favorite or close to a coin flip.</div>")
    best, best_sc = None, -1
    for x in fin:
        r = x["rc"]
        if not r.get("has_pbp"):
            continue
        wpv = r.get("wp") or []
        wp_total = sum(abs(wpv[i + 1] - wpv[i]) for i in range(len(wpv) - 1)) if len(wpv) > 2 else 0.0
        m = abs(r["hs"] - r["as"])
        sc = 2 * r.get("lead_changes", 0) + (4 if r["ot"] else 0) + (4 if m <= 3 else (2 if m <= 7 else 0)) + 1.5 * wp_total
        if sc > best_sc:
            best, best_sc = r, sc
    if best:
        why = []
        if best["ot"]:
            why.append("it went to overtime")
        if abs(best["hs"] - best["as"]) <= 3:
            why.append(f"it was decided by {abs(best['hs'] - best['as'])}")
        if best.get("lead_changes", 0) >= 2:
            why.append(f"the lead changed hands {best['lead_changes']} times")
        lines.append(f"<div><b>Game of the week:</b> {esc(best['away'])} {best['as']} @ {esc(best['home'])} {best['hs']}" + (f" ({esc(', '.join(why))})" if why else "") + ".</div>")
    stars = [(s["s"], s, x["rc"]) for x in fin for s in x["stars"][:1] if "s" in s]
    if stars:
        _, s, r = max(stars, key=lambda t: t[0])
        lines.append(f"<div><b>Player of the week:</b> {esc(str(s['name']))} ({esc(s['team'])}): {esc(s['line'])}.</div>")
    md = [x["rc"] for x in fin if x["rc"].get("model") and x["rc"]["winner"]]
    if md:
        right = [r for r in md if (r["model"]["p_home"] >= 0.5) == (r["winner"] == r["home"])]
        lines.append(f"<div><b>The model:</b> {len(right)}-{len(md) - len(right)} picking winners.")
        def conf(r):
            return max(r["model"]["p_home"], 1 - r["model"]["p_home"])
        ok = [r for r in right]
        bad = [r for r in md if r not in right]
        extra = ""
        if ok:
            r = max(ok, key=conf)
            extra += f" Best call: the {esc(_nick(r['winner']))} at {conf(r) * 100:.0f}%."
        if bad:
            r = max(bad, key=conf)
            fav = r["home"] if r["model"]["p_home"] >= 0.5 else r["away"]
            extra += f" Worst miss: the {esc(_nick(fav))} at {conf(r) * 100:.0f}%, who lost {r['as'] if fav == r['away'] else r['hs']}-{r['hs'] if fav == r['away'] else r['as']}."
        lines[-1] += extra + "</div>"
    top = max(fin, key=lambda x: x["rc"]["hs"] + x["rc"]["as"])["rc"]
    big = max(fin, key=lambda x: abs(x["rc"]["hs"] - x["rc"]["as"]))["rc"]
    lines.append(f"<div><b>By the numbers:</b> most points, {esc(top['away'])} @ {esc(top['home'])} ({top['hs'] + top['as']}); biggest margin, "
                 f"{esc(_nick(big['winner'] or big['home']))} by {abs(big['hs'] - big['as'])}.</div>")
    return f'<div class="gc-wrap"><h4>{esc(week_label(week))} {"so far" if partial else "wrap-up"}</h4>' + "".join(lines) + "</div>"


# =====================================================================
# APP
# =====================================================================
sched, pl, seasons = load_data()
_fs, _fs_at = load_sched_fresh(tuple(seasons))          # re-checked every few minutes; the big player-stats download is not
if _fs is not None and len(_fs) >= 0.9 * len(sched):
    sched = _fs
version = int(sched["home_score"].notna().sum())
latest = seasons[-1]
pool0 = build_pool(pl, len(pl))
qbs0, qb_prior = build_qbs(pl, len(pl))
pool, qbs = pool0, qbs0
inj_df = load_injuries(latest)
ros_df = load_rosters(latest)
rst = roster_state(ros_df)
ros_week = int(ros_df["week"].max()) if not ros_df.empty else None
S_all = load_style(latest, version)

CSS = '\n<style>\n.block-container{padding-top:3.6rem;padding-bottom:4rem;max-width:1240px}\nh1{font-size:1.7rem !important;padding:0 0 .2rem 0 !important}\ndiv[data-testid="stMetricValue"]{font-size:1.6rem}\n.st-key-matchbar [data-testid="stHorizontalBlock"]{flex-wrap:nowrap !important;gap:.6rem}\n.st-key-matchbar [data-testid="stColumn"]{min-width:0 !important;width:auto !important;flex:1 1 0 !important}\n.st-key-matchbar [data-testid="stButton"] button{width:100%;font-weight:700}\n.st-key-matchbar div[data-testid="stButton"]{width:100%}\n.stTabs [data-baseweb="tab-list"]{gap:.15rem;overflow-x:auto}\n.stTabs [data-baseweb="tab"]{padding:.45rem .8rem;white-space:nowrap}\n[class*="st-key-kpis"] [data-testid="stHorizontalBlock"]{flex-wrap:wrap !important}\n@media (max-width:640px){\n  [class*="st-key-kpis"] [data-testid="stColumn"]{min-width:calc(50% - .5rem) !important;flex:1 1 calc(50% - .5rem) !important;width:auto !important}\n  .block-container{padding:3.3rem .55rem 4rem}\n  .st-key-topcap{display:none}\n  h1{font-size:1.35rem !important}\n  div[data-testid="stMetricValue"]{font-size:1.15rem}\n  div[data-testid="stMetricLabel"]{font-size:.72rem}\n  .stTabs [data-baseweb="tab"]{padding:.4rem .55rem;font-size:.85rem}\n  div[data-testid="stHorizontalBlock"]{gap:.4rem}\n  .stButton>button,.stDownloadButton>button{width:100%;min-height:2.6rem}\n  div[data-testid="stDataFrame"]{font-size:.8rem}\n}\n</style>\n'
st.markdown(CSS, unsafe_allow_html=True)
st.markdown(G7_CSS, unsafe_allow_html=True)
st.title("🏈 NFL Simulator")
with st.container(key="topcap"):
    st.caption(f"{seasons[0]}-{seasons[-1]} data, {version:,} completed games. Simulate any game, watch it play out on the field, and track your predictions and bets.")
def score_status(sched_df, season):
    """Counts the games that finished in the last day, and the ones that have kicked off but have no final score yet."""
    now = _dt.now(_tz.utc)
    cur = sched_df[sched_df["season"] == season]
    gd = pd.to_datetime(cur["gameday"], errors="coerce")
    near = cur[(gd >= pd.Timestamp(now.date()) - pd.Timedelta(days=2)) & (gd <= pd.Timestamp(now.date()) + pd.Timedelta(days=1))]
    fin, live, soon = 0, [], 0
    for r in near.to_dict("records"):
        k = kickoff_utc(r)
        if k is None:
            continue
        age = (now - k).total_seconds() / 3600.0
        done = pd.notna(r["home_score"]) and pd.notna(r["away_score"])
        if done and 0 <= age < 30:
            fin += 1
        elif not done and 0 <= age < 6:
            live.append(f"{r['away_team']} @ {r['home_team']}")
        elif not done and -1 <= age < 0:
            soon += 1
    return {"final": fin, "live": live, "soon": soon}


_frag = getattr(st, "fragment", None)
if _frag is not None:
    @_frag(run_every=150)
    def _live_watch(seasons_t, n_known):
        """While a game is on, quietly re-checks the schedule and refreshes the whole page the moment a new final score appears."""
        if not score_status(sched, latest)["live"]:
            return
        f, _ = load_sched_fresh(seasons_t)
        if f is not None and int(f["home_score"].notna().sum()) != n_known:
            st.rerun()

_ss = score_status(sched, latest)
with st.container(key="scorebar"):
    _sb1, _sb2 = st.columns([4, 1])
    _age = int((pd.Timestamp.now(tz="UTC") - _fs_at).total_seconds() // 60) if _fs_at is not None else None
    _bits = [("Scores checked just now" if (_age is not None and _age < 1) else (f"Scores checked {_age} min ago" if _age is not None else "Scores not checked"))]
    if _ss["final"]:
        _bits.append(f"{_ss['final']} final in the last day")
    if _ss["live"]:
        _bits.append(f"{len(_ss['live'])} in progress or waiting for the final score (checking every few minutes)")
    elif _ss["soon"]:
        _bits.append(f"{_ss['soon']} about to start")
    _sb1.caption(" · ".join(_bits))
    if _sb2.button("🔄 Check scores", key="chk_scores", help="Looks for new final scores right now."):
        try:
            nfl.clear_cache()
        except Exception:
            pass
        load_sched_fresh.clear()
        st.rerun()
if _frag is not None:
    _live_watch(tuple(seasons), version)
teams = fit_ratings(sched, 0.75, 20.0, version)["teams"]
with st.container(key="matchbar"):
    mb1, mb2 = st.columns(2)
    away = mb1.selectbox("Away team", teams, index=teams.index("SEA") if "SEA" in teams else 1)
    home = mb2.selectbox("Home team", teams, index=teams.index("CHI") if "CHI" in teams else 0)
    mb3, mb4 = st.columns([1, 1])
    neutral = mb3.checkbox("Neutral site")
    run = mb4.button("▶ Simulate game", type="primary", key="run_btn")
t_today, t_myteam, t_game, t_field, t_players, t_bets, t_gc, t_pickem, t_season, t_teams, t_setup = st.tabs(["Today", "My team", "Game", "Field", "Players", "Bets", "Game Center", "Pick'em", "Season", "Teams", "Setup"])
with t_gc:
    gc_main, gc_tools = st.tabs(["Games", "Week table and tools"])
with t_season:
    tab_season, tab_race, tab_riv = st.tabs(["Odds", "Race", "Rivalries"])
with t_players:
    tab_players, tab_box, tab_pbp = st.tabs(["Projections", "Box score", "Plays"])
with t_bets:
    tab_props, tab_slip, tab_sgp, tab_mybets, tab_bet, tab_track = st.tabs(["Props board", "Place a bet", "Parlay", "My bets", "Value finder", "Model picks"])
with t_teams:
    tab_bt, tab_roster, tab_inj, tab_style, tab_ratings, tab_charts = st.tabs(["Backtest", "Rosters", "Injuries", "Team style", "Ratings", "Charts"])
tab_game, tab_anim, tab_slate, tab_drives = t_game, t_field, gc_tools, tab_pbp

with t_setup:
    with st.expander("Keep my bets and picks permanently (one-time setup)", expanded=not _gh_cfg()):
        if _gh_cfg():
            st.success("Done. Bets, tracker picks and Pick'em picks are saved on your GitHub data branch.")
        else:
            st.markdown("""Streamlit Cloud erases files whenever the app restarts, and your phone and PC don't share them. To fix that, the app can save to a separate branch of your GitHub repo.

1. On github.com open **Settings** (your profile picture, top right), then **Developer settings**, then **Personal access tokens**, then **Fine-grained tokens**, then **Generate new token**.
2. Name it `nfl-app`, set the expiration to the longest allowed, and under **Repository access** choose **Only select repositories** and pick `nfl-sim`.
3. Under **Permissions**, then **Repository permissions**, set **Contents** to **Read and write**. Click **Generate token** and copy it (it starts with `github_pat_`).
4. In your Streamlit app open **Manage app**, then **Settings**, then **Secrets**, and paste these two lines, using your token and repo name:

```
GH_TOKEN = "github_pat_your_token_here"
GH_REPO = "yourname/nfl-sim"
```
5. Click **Save** and wait for the app to restart. This page will then say Done.""")
    st.subheader("Model settings")
    decay = st.slider("How much recent seasons matter", 0.4, 1.0, 0.75, 0.05, help="Lower = older seasons count less")
    alpha = st.slider("Rating smoothing", 1.0, 60.0, 20.0, 1.0, help="Higher = ratings pulled harder toward average")
    R = fit_ratings(sched, decay, alpha, version)
    teams = R["teams"]

    st.subheader("Rosters")
    ov_all = st.session_state.setdefault("ros_ov", {})
    ov_eff = {}
    for _pid, _v in list(ov_all.items()):
        if rst.get(_pid, (None, None))[0] == _v["team"]:
            del ov_all[_pid]          # the data caught up, so the manual move is no longer needed
        else:
            ov_eff[_pid] = _v
    rst_eff = dict(rst)
    for _pid, _v in ov_eff.items():
        rst_eff[_pid] = (_v["team"], "ACT")
    use_ros = st.checkbox("Use current team rosters", value=not ros_df.empty, disabled=ros_df.empty, help="Moves traded or newly signed players to their new team and keeps players on IR, the practice squad, or off a roster out of the default lineups.")
    with st.expander("Manual roster moves (trades the data doesn't show yet)"):
        if ros_df.empty:
            st.caption("Needs the roster data, which could not be loaded right now.")
        else:
            st.caption("Pick a player and the team he is now on. The simulator treats him as active there (and as the starter, for a QB). A move disappears by itself once the roster data shows him on that team.")
            names = {}
            for _t, _by in pool0.items():
                for _lst in _by.values():
                    for _c in _lst:
                        names[f"{_c['name']} ({_t})"] = _c["pid"]
            for _t, _lst in qbs0.items():
                for _q in _lst:
                    names[f"{_q['name']} ({_t})"] = _q["pid"]
            who = st.selectbox("Player (type to search)", [""] + sorted(names), key="ov_who")
            to_team = st.selectbox("Now plays for", teams, key="ov_to")
            if st.button("Add move", key="ov_add") and who:
                ov_all[names[who]] = {"team": to_team, "name": who.rsplit(" (", 1)[0]}
                st.rerun()
            for _pid, _v in list(ov_all.items()):
                c1, c2 = st.columns([3, 1])
                c1.write(f"{_v['name']} to {_v['team']}")
                if c2.button("Undo", key=f"ov_rm_{_pid}"):
                    del ov_all[_pid]
                    st.rerun()
    if ros_df.empty:
        st.caption("Roster data could not be loaded, so lineups use each player's last team.")
    elif use_ros:
        pool, qbs = rehome_pool(pool0, rst_eff, set(ov_eff)), rehome_qbs(qbs0, rst_eff, set(ov_eff))
        st.caption(f"Rosters as of week {ros_week} (rechecked hourly)" + (f", plus {len(ov_eff)} manual move(s)." if ov_eff else "."))

    depth = load_depth(latest)
    use_depth = st.checkbox("Use depth chart starters", value=bool(depth), disabled=not depth, help="Puts each team's official depth chart starters first: the QB, the top RB, the top three WRs and the TE. Players who are Out or Doubtful are still skipped for the next man up.")
    if not depth:
        st.caption("The depth chart could not be loaded right now, so lineups use recent usage.")
    elif use_depth:
        pool, qbs = apply_depth(pool, qbs, depth)
        st.caption("Default lineups follow the latest nflverse depth chart (rechecked hourly). You can still change any lineup below.")

    use_situ = st.checkbox("Rest and bye weeks", value=True, help="Moves the margin a little when one team is coming off a bye and the other is not. The size is measured from past games (see below).")
    SITU = situ_fit(sched, R, version, decay, alpha)
    with st.expander("What past games say about rest and travel"):
        if SITU["rows"]:
            st.dataframe(pd.DataFrame(SITU["rows"]), hide_index=True, column_config={"Points for the home side": st.column_config.NumberColumn(format="%+.2f"), "Std. error": st.column_config.NumberColumn(format="%.2f"), "Typical season": st.column_config.NumberColumn(format="%+.2f")})
            st.caption(f"Each row is how many points that factor moved the home team's margin beyond what the ratings predicted, across {SITU['n']:,} games. An effect smaller than about twice its standard error is just noise. "
                       f"Only the bye-week effect is applied, using the average of each completed season's own estimate (the Typical season column) and damped by 20%: currently {SITU['applied']:.1f} points when exactly one team is off a bye. Short weeks, miles and time zones are shown on the game cards but do not change the odds, because the data doesn't show a reliable effect.")
        else:
            st.caption("Not enough games with rest data yet.")

    st.subheader("Injuries")
    weeks = sorted(int(w) for w in inj_df["week"].dropna().unique()) if len(inj_df) else []
    gw = game_week(sched, latest, home, away)
    use_inj = False
    inj_week = None
    if weeks:
        use_inj = st.checkbox("Use official injury report", value=True, help="Players listed Out or Doubtful are removed from the default lineups.")
        cand = [w for w in weeks if gw is None or w <= gw] or weeks
        default_week = cand[-1]
        inj_week = st.selectbox("Injury report week", weeks[::-1], index=weeks[::-1].index(default_week), key=f"injwk_{home}_{away}")
        if gw is not None:
            st.caption(f"{away} @ {home} is on the schedule for week {gw}." if sched[(sched['season'] == latest) & (sched['week'] == gw) & (sched['home_team'] == home)].shape[0] else f"{home} and {away} play each other in week {gw}.")
    else:
        st.caption("No injury report data found yet.")
    inj = {home: inj_lookup(inj_df, home, inj_week) if use_inj else {}, away: inj_lookup(inj_df, away, inj_week) if use_inj else {}}
    wk_key = f"{inj_week}_{int(use_inj)}_{int(bool(use_ros))}_{abs(hash(tuple(sorted((k, v['team']) for k, v in ov_eff.items())))) % 100000}"

    st.subheader("Quarterbacks")
    st.caption("The usual starter is the QB with the most recent snaps. If he is Out or Doubtful on the injury report, the next QB is selected for you.")

    def tag_for(team, pid):
        e = inj[team].get(pid)
        if not e:
            return ""
        return f" [{e['status'].upper()}" + (f": {e['injury']}" if e["injury"] else "") + "]"

    def pick_qb(team, side):
        mine = qbs.get(team, [])
        others = sorted([q for t2, lst in qbs.items() if t2 != team for q in lst], key=lambda z: -z["db"])[:80]
        plist = mine + others
        if not plist:
            return None, None
        labels = []
        for i, q in enumerate(plist):
            base = q["name"] + (" (usual starter)" if (i == 0 and q["team"] == team and not q.get("blocked") and not q.get("moved_from")) else ("" if q["team"] == team else f" ({q['team']})"))
            labels.append(base + roster_tag(q) + (tag_for(team, q["pid"]) if q["team"] == team else ""))
        di = 0
        for i, q in enumerate(mine):
            if not unavailable(inj[team].get(q["pid"], {}).get("status")) and not q.get("blocked"):
                di = i
                break
        choice = st.selectbox(f"{team} quarterback", labels, index=di, key=f"qb_{side}_{team}_{wk_key}")
        base_list = qbs0.get(team, []) if (use_ros or use_depth) else mine
        return plist[labels.index(choice)], (base_list[0] if base_list else (mine[0] if mine else plist[0]))

    qb_h, s0_h = pick_qb(home, "home")
    qb_a, s0_a = pick_qb(away, "away")
    qb_adj = {home: 0.0, away: 0.0}
    for t, q, s0 in ((home, qb_h, s0_h), (away, qb_a, s0_a)):
        if q is not None and s0 is not None:
            qb_adj[t] = (q["rate"] - s0["rate"]) * DROPBACKS * QB_WEIGHT
            if q["pid"] != s0["pid"]:
                st.caption(f"{t}: {q['name']} instead of {s0['name']} = {qb_adj[t]:+.1f} pts/game")

    st.subheader("Skill players")
    st.caption("Defaults are each team's top players by recent usage, skipping anyone Out or Doubtful, and (with current rosters on) anyone on IR, the practice squad, or not on a roster. Add or remove anyone you like.")

    def pick_skill(team, side):
        by_pos = pool.get(team, {})
        chosen, changed = {}, []
        with st.expander(f"{team} running backs, receivers, tight ends", expanded=True):
            for pos, title in (("RB", "Running backs"), ("WR", "Wide receivers"), ("TE", "Tight ends")):
                cands = by_pos.get(pos, [])
                labels = {}
                for c in cands:
                    lab = c["name"] + (f" (missed last {c['missed']} games)" if c["missed"] > 0 else "") + roster_tag(c) + tag_for(team, c["pid"])
                    labels[lab] = c
                avail = [lab for lab, c in labels.items() if not unavailable(inj[team].get(c["pid"], {}).get("status")) and not c.get("blocked")]
                default = avail[:SLOTS[pos]]
                sel = st.multiselect(f"{title} (usual: {SLOTS[pos]})", list(labels), default=default, key=f"skill_{side}_{team}_{pos}_{wk_key}")
                chosen[pos] = [labels[s] for s in sel]
                if set(sel) != set(default):
                    changed.append(pos)
        return chosen, changed

    ch_h, chg_h = pick_skill(home, "home")
    ch_a, chg_a = pick_skill(away, "away")

    with st.expander("Other injuries / adjustments (points per game)"):
        st.caption("Offense: + means the team scores more. Defense: + means the team allows more. Defenders and linemen on the injury report are not modeled automatically, so use these sliders for them.")
        oh = st.slider(f"{home} offense", -10.0, 10.0, 0.0, 0.5, key="adj_off_home")
        dh = st.slider(f"{home} defense", -10.0, 10.0, 0.0, 0.5, key="adj_def_home")
        oa = st.slider(f"{away} offense", -10.0, 10.0, 0.0, 0.5, key="adj_off_away")
        da = st.slider(f"{away} defense", -10.0, 10.0, 0.0, 0.5, key="adj_def_away")
    adj = {home: qb_adj[home] + oh + da, away: qb_adj[away] + oa + dh}
    _sa, _sn = situ_adj(dict(SITU, apply=use_situ), find_game(sched, latest, home, away), home, away, neutral)
    for _t_, _v_ in _sa.items():
        adj[_t_] = adj.get(_t_, 0.0) + _v_

    st.subheader("Model options")
    use_style = st.checkbox("Team style (from play-by-play)", value=S_all is not None, disabled=S_all is None, help="Each team's pace, turnover rate, field-goal vs touchdown mix, and passing share, learned from the last two seasons of drives.")
    if S_all is None:
        st.caption("Play-by-play style data could not be loaded, so league-average style is used.")
    use_flow = st.checkbox("Game flow", value=True, help="Trailing teams hurry up and throw more, leaders run the clock, and the leader kneels at the end.")

    game_sims = st.select_slider("Game simulations", [10000, 50000, 100000, 250000], value=100000)
    drive_sims = st.select_slider("Games for 'typical game'", [500, 1000, 2000], value=1000)


if run:
    if home == away:
        st.error("Pick two different teams.")
    else:
        with st.spinner("Simulating..."):
            S_use = S_all if (use_style and S_all) else None
            prof_used, notes = {}, []
            for t, q, s0, chosen, changed in ((home, qb_h, s0_h, ch_h, chg_h), (away, qb_a, s0_a, ch_a, chg_a)):
                rows = []
                if q is not None:
                    r0 = qb_row(q, pl)
                    if r0 is not None:
                        rows.append(r0)
                    if s0 is not None and q["pid"] != s0["pid"]:
                        notes.append(f"{t}: {q['name']} at QB instead of {s0['name']} ({qb_adj[t]:+.1f} pts per game)")
                prof_used[t] = rows + skill_rows(chosen)
                for pos in changed:
                    notes.append(f"{t} {pos} lineup: " + (", ".join(c["name"] for c in chosen[pos]) or "none"))
                if use_inj:
                    outs = [e for e in inj[t].values() if unavailable(e["status"])]
                    if outs:
                        notes.append(f"{t} injury report (week {inj_week}), Out/Doubtful: " + ", ".join(f"{e['name']} ({e['pos']})" for e in outs))
            for t, o, d in ((home, oh, dh), (away, oa, da)):
                if o or d:
                    notes.append(f"{t}: other adjustments, offense {o:+.1f} / defense {d:+.1f} pts")
            if use_ros and not ros_df.empty and ov_eff:
                notes.append("Manual roster moves in effect: " + ", ".join(f"{v['name']} to {v['team']}" for v in ov_eff.values()))
            if _sn:
                notes.append("Rest and travel: " + "; ".join(_sn) + (f" (moves the margin {_sa.get(home, 0.0) * 2:+.1f} for {home})" if _sa else " (shown for context, no change to the odds)"))
            notes.append("Team style: " + ("on" if S_use else "off (league-average style)") + " | Game flow: " + ("on" if use_flow else "off") + " | Rosters: " + (f"current through week {ros_week}" if (use_ros and not ros_df.empty) else "each player's last team"))
            prep = prepare(R, S_use, prof_used, home, away, neutral, adj, use_flow)
            typ, avg_df = typical_game(prep, drive_sims, use_flow)
            game = simulate_game(R, S_use, home, away, game_sims, neutral, adj)
            st.session_state["res"] = {"adj": dict(adj), "qbcur": {home: qb_h, away: qb_a}, "rest_note": "; ".join(_sn), "home": home, "away": away, "neutral": neutral, "notes": notes, "prep": prep, "flow": use_flow, "S": S_use, "inj_week": inj_week, "use_inj": use_inj,
                                       "game": game, "line": market_from_row(find_game(sched, latest, home, away)), "players": sim_players(R, prof_used, home, away, game), "typical": typ, "avg": avg_df, "drive_sims": drive_sims, "one": run_game(prep, use_flow), "anim": None}

res = st.session_state.get("res")
pass

_ctx14 = None
try:
    _qt = st.query_params.get("team", "SEA")
    _fd = _qt if _qt in teams else ("SEA" if "SEA" in teams else teams[0])
    if st.session_state.get("fav_team") not in teams:
        st.session_state["fav_team"] = _fd
    if "follow_teams" not in st.session_state:
        _qf = [x for x in str(st.query_params.get("follow", "")).split(",") if x in teams]
        st.session_state["follow_teams"] = _qf or [st.session_state["fav_team"]]
    _ctx14 = {"sched": sched, "latest": latest, "teams": teams, "R": R, "decay": decay, "alpha": alpha, "version": version, "S_all": S_all, "use_style": use_style, "qbs": qbs, "qbs0": qbs0,
              "use_ros_eff": bool((use_ros and not ros_df.empty) or use_depth), "inj_df": inj_df, "use_inj": use_inj, "weeks": weeks, "SITU": SITU, "use_situ": use_situ, "pl": pl, "ros_df": ros_df,
              "fav_default": _fd}
except Exception as _e14:
    st.error(f"Could not set up the Today and My team pages: {_e14}")

with t_today:
    if _ctx14 is not None:
        try:
            render_today(_ctx14)
        except Exception as _e:
            st.error(f"The Today page hit a problem: {_e}")

with t_myteam:
    if _ctx14 is not None:
        try:
            render_myteam(_ctx14)
        except Exception as _e:
            st.error(f"The My team page hit a problem: {_e}")

with tab_charts:
    try:
        _n_fin = int(len(sched[(sched["season"] == latest) & sched["home_score"].notna()]))
        _tbl = team_epa_table(load_recap_pbp(int(latest), _n_fin), int(latest), _n_fin)
        _trend = power_trend(sched, latest, decay, alpha, version)
        league_charts(_tbl, _trend, [st.session_state.get("fav_team", "SEA")], "teams")
    except Exception as _e:
        st.error(f"The charts hit a problem: {_e}")

with tab_slate:
    open_weeks = sorted(int(w) for w in sched[(sched["season"] == latest) & sched["home_score"].isna()]["week"].unique())
    if not open_weeks:
        st.info("There are no unplayed games left on this season's schedule.")
    else:
        st.caption("Simulates every game in a week at once using the same settings as the Setup tab (ratings, team style, current rosters, depth chart, and each team's default quarterback from the injury report). Skill players don't change the score, so the slate only needs the QB. Lines come from the schedule data when they are posted.")
        s1, s2 = st.columns([1, 1])
        sl_week = s1.selectbox("Week", open_weeks, index=0, key="slate_week")
        sl_sims = s2.select_slider("Simulations per game", [2000, 5000, 10000, 20000], value=5000, key="slate_sims")
        if st.button("Simulate this week", type="primary", key="slate_go"):
            with st.spinner("Simulating every game..."):
                compute_slate(sl_week, sl_sims)
        sl = st.session_state.get("slate")
        if sl is None:
            st.info("Pick a week and press Simulate this week.")
        else:
            sdf = sl["df"]
            st.subheader(f"Week {sl['week']} ({sl['sims']:,} simulations per game)")
            if sdf.empty:
                st.write("No games found.")
            else:
                if (sdf["Injury report"] == "not posted yet").all():
                    st.caption("The injury report for this week isn't posted yet, so default lineups only reflect the rosters. Re-run after the report comes out (usually Wednesday or Thursday).")
                _wp = weekly_picks(sdf)
                if _wp:
                    st.markdown('<div class="g7grid">' + "".join(pick_card_html(k, _wp[k]) for k in ("lock", "upset", "coin") if k in _wp) + '</div>', unsafe_allow_html=True)
                    if "upset" not in _wp:
                        st.caption("No upset alert: the model sides with the market's favorite in every game that has a line.")
                    _gm = grade_preds(load_preds(), sched)
                    _gd = _gm[_gm["done"] & (_gm["act_m"] != 0)]
                    if len(_gd):
                        _w_ = int(((_gd["p_home"] > 0.5) == (_gd["act_m"] > 0)).sum())
                        st.caption(f"Model record on picks saved before kickoff: {_w_}-{len(_gd) - _w_} ({100.0 * _w_ / len(_gd):.0f}%).")
                    else:
                        st.caption("The model's record will appear here once saved picks have been graded. The daily robot saves them automatically.")
                with st.expander("Check a price from your sportsbook"):
                    _pg = st.selectbox("Game", [r_["Game"] for r_ in sdf.to_dict("records")], key="pc_game")
                    _pr = [r_ for r_ in sdf.to_dict("records") if r_["Game"] == _pg][0]
                    _ps = st.radio("Side", [_pr["_home"], _pr["_away"]], horizontal=True, key="pc_side")
                    _po = st.number_input("American odds you were offered", value=-110.0, step=5.0, key="pc_odds")
                    _pw = _pr["_p_home"] if _ps == _pr["_home"] else 1 - _pr["_p_home"]
                    _pm = bet_math(_pw, 0.0, 1 - _pw, _po, 10.0, float(st.session_state.get("bet_bank0", 1000.0)), float(st.session_state.get("bet_frac", 0.25)))
                    _pk = st.container(key="kpis_pc")
                    _pc = _pk.columns(4)
                    _pc[0].metric("Model win chance", f"{_pw * 100:.1f}%")
                    _pc[1].metric("Break-even chance", f"{_pm['be'] * 100:.1f}%", help="The win chance this price needs just to break even")
                    _pc[2].metric("Profit per $100 (model)", f"{_pm['ev'] * 100:+.1f}", help="Expected profit on a $100 bet if the model's chance were exactly right")
                    _pc[3].metric("Kelly stake", f"${_pm['stake_k']:,.0f}" if _pm["kelly"] > 0 else "$0", help="Fractional-Kelly size for your bankroll; zero means the model sees no edge")
                    st.caption("Win chance is the simulator's moneyline chance for that side. A positive profit number means the model thinks the price is too generous; the model has trailed the market in the Backtest, so treat it as a prompt to look closer.")
                _cards = "".join(game_card_html(r["_away"], r["_home"], r["_p_home"], (r["_sim_t"] - r["_sim_m"]) / 2, (r["_sim_t"] + r["_sim_m"]) / 2, r.get("_spread"), r.get("_total"), r.get("_mkt_p"),
                                                 r.get("_qb_a"), r.get("_qb_h"), str(r.get("Date", "")), r.get("Rest & travel", "")) for r in sdf.to_dict("records"))
                st.markdown('<div class="g7grid">' + _cards + '</div>', unsafe_allow_html=True)
                cfg = {
                    "Home win %": st.column_config.NumberColumn(format="%.1f"),
                    "Sim margin (home)": st.column_config.NumberColumn(format="%.1f", help="Average home-team margin in the simulations"),
                    "Sim total": st.column_config.NumberColumn(format="%.1f"),
                    "Line (home margin)": st.column_config.NumberColumn(format="%.1f", help="Points the home team is favored by (negative = away favored)"),
                    "Sim minus line": st.column_config.NumberColumn(format="%+.1f", help="Positive = the simulator likes the home team more than the market does"),
                    "Home covers %": st.column_config.NumberColumn(format="%.1f"),
                    "Total line": st.column_config.NumberColumn(format="%.1f"),
                    "Over %": st.column_config.NumberColumn(format="%.1f"),
                    "Market home win %": st.column_config.NumberColumn(format="%.1f"),
                    "Win % vs market": st.column_config.NumberColumn(format="%+.1f"),
                }
                cols = [c for c in ["Date", "Game", "Sim favorite", "Home win %", "Sim score (away-home)", "Sim margin (home)", "Line (home margin)", "Sim minus line", "Home covers %", "Sim total", "Total line", "Over %", "Market home win %", "Win % vs market", "QBs used"] if c in sdf.columns]
                cols = cols + (["Rest & travel"] if "Rest & travel" in sdf.columns else [])
                st.dataframe(sdf[cols], hide_index=True, column_config=cfg, height=min(36 * (len(sdf) + 1) + 3, 700))
                b1, b2 = st.columns([1, 1])
                b1.download_button("Download as CSV", sdf[[c for c in sdf.columns if not c.startswith("_")]].to_csv(index=False).encode("utf-8"), file_name=f"nfl_week_{sl['week']}_sim.csv", mime="text/csv")
                if b2.button("Save these picks to my tracker", key="slate_save"):
                    _allp, _ok = add_preds(slate_to_preds(sl, latest))
                    st.success(f"Saved {len(sdf)} picks for week {sl['week']}. See the Prediction tracker tab." + (" Stored on GitHub, so they stay after a restart." if (_ok and st.session_state.get("pred_where") == "github") else ("" if _ok else " (Could not save them permanently, so they are kept for this session only; download a backup from the tracker tab.)")))
                st.caption("Sim minus line: positive means the simulator likes the home team more than the market does. QBs used shows each team's default starter, with the points-per-game effect in brackets when it isn't the QB the team ratings were built around. Not betting advice: the market knows things the model doesn't.")

with tab_bet:
    open_w = sorted(int(w) for w in sched[(sched["season"] == latest) & sched["home_score"].isna()]["week"].unique())
    if not open_w:
        st.info("There are no unplayed games left on this season's schedule.")
    else:
        st.caption("Turns the week slate's simulated probabilities into bets: how likely each side is to win, what price the book offers, and whether the gap is big enough to matter. Prices come from the schedule data (usually standard -110 on spreads and totals when a specific price isn't listed).")
        bc1, bc2 = st.columns([1, 1])
        bet_week = bc1.selectbox("Week", open_w, key="bet_week")
        bet_sims = bc2.select_slider("Simulations per game", [2000, 5000, 10000, 20000], value=5000, key="bet_sims")
        if st.button("Simulate this week", type="primary", key="bet_go"):
            with st.spinner("Simulating every game..."):
                compute_slate(bet_week, bet_sims)
        slb = st.session_state.get("slate")
        if slb is None:
            st.info("Pick a week and press Simulate this week (or run it on the Week slate tab).")
        else:
            st.subheader(f"Week {slb['week']} bets ({slb['sims']:,} simulations per game)")
            btt, btm = backtest(sched, decay, alpha, "cur", version)
            mkt = bt_market(btt) if len(btt) else None
            if mkt is not None and len(mkt["ats"]):
                r0 = mkt["ats"].iloc[0]
                st.warning(f"Reality check from the backtest: this season, on {mkt['n']} games with a posted line, the model's side covered {r0['Hit rate']} of the time ({r0['Model right']} of {r0['Bets']}). Breaking even at -110 takes 52.4%. The market was also more accurate than the model at picking winners and margins, so most of the 'edges' below are likely the model's blind spots, not real advantages.")
            k1, k2, k3 = st.columns(3)
            bankroll = k1.number_input("Bankroll ($)", min_value=10.0, value=1000.0, step=100.0, key="bet_bank")
            kfrac = k2.select_slider("Kelly fraction", [0.1, 0.25, 0.5, 1.0], value=0.25, key="bet_kelly", help="Full Kelly is very aggressive. Most people use a quarter or less.")
            min_edge = k3.slider("Minimum edge (points)", 0.0, 15.0, 3.0, 0.5, key="bet_edge", help="Edge = the simulator's win chance minus the chance the price needs to break even.")
            bets = make_bets(slb["df"], bankroll, kfrac)
            if bets.empty:
                st.write("No lines are posted for these games yet.")
            else:
                shown_b = bets[(bets["Edge (pts)"] >= min_edge) & (bets["_ev"] > 0)]
                st.write(f"{len(shown_b)} of {len(bets)} possible bets clear a {min_edge:g}-point edge.")
                cfgb = {"Sim win %": st.column_config.NumberColumn(format="%.1f"), "Needed to break even %": st.column_config.NumberColumn(format="%.1f"), "Edge (pts)": st.column_config.NumberColumn(format="%+.1f"),
                        "Expected profit per $100": st.column_config.NumberColumn(format="%+.1f"), "Stake ($)": st.column_config.NumberColumn(format="%.0f")}
                st.dataframe(shown_b.drop(columns=["_ev"]), hide_index=True, column_config=cfgb, height=min(36 * (len(shown_b) + 1) + 3, 650))
                with st.expander("Every bet, including the ones with no edge"):
                    st.dataframe(bets.drop(columns=["_ev"]), hide_index=True, column_config=cfgb)
            st.caption("Expected profit per $100 = simulated win chance times the payout, minus the loss chance (pushes count as zero). Stake is the Kelly-criterion size scaled by your fraction, capped at zero when there is no edge. This is a model's opinion, not advice, and betting can lose money.")

with tab_season:
    left = sched[(sched["season"] == latest) & sched["home_score"].isna()]
    st.caption("Plays out every remaining regular-season game thousands of times using the team ratings, then seeds the playoffs and plays them out too. Ties between teams are broken by wins, then net points (a simplification of the NFL's real tiebreakers), and quarterback and injury changes aren't included.")
    s1, s2 = st.columns([1, 1])
    ss_sims = s1.select_slider("Simulated seasons", [2000, 5000, 10000, 20000], value=5000, key="ss_sims")
    seed_n = st.session_state.setdefault("ss_seed", 1)
    if s2.button("Run season simulation", type="primary", key="ss_go"):
        st.session_state["ss_seed"] = seed_n + 1
        st.session_state["ss_on"] = True
    if len(left) == 0:
        st.info("The regular season is over. Use the bracket section below with the final seeds.")
    if st.session_state.get("ss_on"):
        ss = sim_season(R, sched, latest, ss_sims, st.session_state["ss_seed"], version, decay, alpha)
        teams_s = ss["teams"]
        st.write(f"{ss['games_left']} regular-season games left, {ss['sims']:,} simulated seasons.")
        rows = []
        for i, t in enumerate(teams_s):
            c = "AFC" if t in CONFS["AFC"] else "NFC"
            rec = f"{int(ss['W0'][i])}-{int(ss['L0'][i])}" + (f"-{int(ss['T0'][i])}" if ss["T0"][i] else "")
            stt = ss["stat"]
            rows.append({"Conf": c, "Division": TEAM_DIV.get(t, ""), "Team": t, "Record": rec, "Proj wins": float(ss["exp_wins"][i]), "Playoffs %": stt["playoffs"][i] * 100, "Win division %": stt["division"][i] * 100,
                         "#1 seed %": stt["seed1"][i] * 100, "Reach conf final %": stt["conf_final"][i] * 100, "Reach Super Bowl %": stt["super_bowl"][i] * 100, "Win Super Bowl %": stt["champion"][i] * 100})
        df_s = pd.DataFrame(rows)
        st.session_state["ss_df"] = df_s
        cfgs = {c: st.column_config.NumberColumn(format="%.1f") for c in df_s.columns if "%" in c or c == "Proj wins"}
        for conf in ("AFC", "NFC"):
            st.subheader(conf)
            show = df_s[df_s["Conf"] == conf].sort_values(["Playoffs %", "Proj wins"], ascending=False).drop(columns=["Conf"])
            st.dataframe(show, hide_index=True, column_config=cfgs, height=36 * 17 + 3)
        top = df_s.sort_values("Win Super Bowl %", ascending=False).head(12).set_index("Team")["Win Super Bowl %"]
        st.subheader("Super Bowl favorites")
        st.bar_chart(top)
        with st.expander("Most common Super Bowl matchups"):
            sp = ss["sb_pairs"].rename("Share of seasons").to_frame()
            sp["Share of seasons"] = (sp["Share of seasons"] * 100).round(1)
            st.dataframe(sp.rename(columns={"Share of seasons": "% of seasons"}))
        with st.expander("Seed odds (chance of finishing in each playoff seed)"):
            sd_tbl = pd.DataFrame(ss["seedprob"] * 100, index=teams_s, columns=[f"Seed {k}" for k in range(1, 8)]).round(1)
            sd_tbl.insert(0, "Conf", ["AFC" if t in CONFS["AFC"] else "NFC" for t in teams_s])
            sd_tbl["Any seed"] = sd_tbl[[f"Seed {k}" for k in range(1, 8)]].sum(axis=1).round(1)
            st.dataframe(sd_tbl.sort_values(["Conf", "Any seed"], ascending=[True, False]))
        st.subheader("Playoff bracket simulator")
        st.caption("Starts from the most likely seeds from the simulation above. Change any seed to test a scenario (for example, who wins if a particular team gets the #1 seed), then simulate that bracket on its own.")
        proj = projected_seeds(ss)
        bracket = {}
        for conf in ("AFC", "NFC"):
            st.markdown(f"**{conf} seeds**")
            cols_b = st.columns(7)
            sel = []
            for k in range(7):
                opts = CONFS[conf]
                sel.append(cols_b[k].selectbox(f"Seed {k + 1}", opts, index=opts.index(proj[conf][k]), key=f"br_{conf}_{k}_{st.session_state['ss_seed']}"))
            bracket[conf] = sel
        dup = [c for c in bracket if len(set(bracket[c])) < 7]
        if dup:
            st.error(f"Each team can only be used once per conference ({', '.join(dup)} has a repeat).")
        elif st.button("Simulate this bracket", key="br_go"):
            br_stat, br_games = run_bracket(R, bracket, 20000, int(st.session_state["ss_seed"]) + 7)
            rows_b = []
            for conf in ("AFC", "NFC"):
                for k, t in enumerate(bracket[conf]):
                    i = teams_s.index(t)
                    rows_b.append({"Conf": conf, "Seed": k + 1, "Team": t, "Win first game / bye %": br_stat["divisional"][i] * 100, "Reach conf final %": br_stat["conf_final"][i] * 100, "Reach Super Bowl %": br_stat["super_bowl"][i] * 100, "Win Super Bowl %": br_stat["champion"][i] * 100})
            st.session_state["br_res"] = (pd.DataFrame(rows_b), br_games)
        brr = st.session_state.get("br_res")
        if brr is not None and not dup:
            cfgb2 = {c: st.column_config.NumberColumn(format="%.1f") for c in brr[0].columns if "%" in c}
            st.dataframe(brr[0], hide_index=True, column_config=cfgb2, height=36 * 15 + 3)
            st.markdown("**Wild card round**")
            st.dataframe(brr[1], hide_index=True)
            st.caption("Single-elimination: the #1 seed gets a first-round bye, the higher seed hosts, the divisional round reseeds, and the Super Bowl is at a neutral site. 20,000 simulated playoffs.")
    else:
        st.info("Press Run season simulation.")

with t_pickem:
    st.subheader("Beat the Bot")
    st.caption("Pick the winner of every game before kickoff and see if you can beat the simulator. The Bot's pick is the model's favorite, saved by the daily robot before the games. "
               "The Bot's pick stays hidden until you've saved yours (or the game has started), so nobody can copy it.")
    _mode = store_mode()
    _need_code = _secret("PICKEM_CODE")
    _preds = load_preds()
    _preds = _preds[~_preds["late"].astype(bool)] if len(_preds) else _preds
    if len(_preds):
        _bot = _preds[["season", "week", "home", "away", "p_home"]].copy()
        _bot["pick"] = np.where(_bot["p_home"] >= 0.5, _bot["home"], _bot["away"])
        _bot = _bot[["season", "week", "home", "away", "pick"]].drop_duplicates(["season", "week", "home", "away"], keep="last")
    else:
        _bot = pd.DataFrame(columns=["season", "week", "home", "away", "pick"])
    _all = store_read(PICKEM_FILE, tuple(PICKEM_COLS), _mode)
    pe_weeks = sorted(int(w) for w in sched[sched["season"] == latest]["week"].unique())
    _open_w = [w for w in pe_weeks if sched[(sched["season"] == latest) & (sched["week"] == w) & sched["home_score"].isna()].shape[0] > 0]
    c1, c2, c3 = st.columns([2, 1, 1])
    pe_name = c1.text_input("Your name", key="pe_name", max_chars=20, placeholder="e.g. Alan").strip()
    pe_week = c2.selectbox("Week", _open_w or pe_weeks, key="pe_week")
    pe_code = c3.text_input("Group code", key="pe_code", type="password") if _need_code else ""
    _g = sched[(sched["season"] == latest) & (sched["week"] == pe_week)].sort_values(["gameday", "gametime", "home_team"])
    _mine = _all[(_all["player"].astype(str) == pe_name) & (_all["season"] == latest) & (_all["week"] == pe_week)] if pe_name else _all.iloc[0:0]
    _mine_map = {(r["home"], r["away"]): r["pick"] for r in _mine.to_dict("records")}
    _botmap = {(r["home"], r["away"]): r["pick"] for r in _bot[(_bot["season"] == latest) & (_bot["week"] == pe_week)].to_dict("records")}
    if not pe_name:
        st.info("Type your name to make picks. Use the same name each week so your record adds up.")
    choices = {}
    st.markdown("**Your picks**")
    for r in _g.to_dict("records"):
        hh, aa = r["home_team"], r["away_team"]
        final = pd.notna(r["home_score"])
        locked = final or is_locked(r)
        saved = _mine_map.get((hh, aa))
        lab = f"{aa} @ {hh}  ({str(r['gameday'])[5:]} {r.get('gametime') or ''} ET)" + ("  locked" if locked else "")
        idx = [aa, hh].index(saved) if saved in (aa, hh) else None
        sel = st.radio(lab, [aa, hh], index=idx, horizontal=True, key=f"pe_{pe_name}_{pe_week}_{hh}_{aa}", disabled=(locked or not pe_name))
        if not locked and sel:
            choices[(hh, aa)] = sel
        bp = _botmap.get((hh, aa))
        if bp and (saved or locked):
            tail = ""
            if final:
                win = hh if r["home_score"] > r["away_score"] else (aa if r["away_score"] > r["home_score"] else None)
                tail = f"  | final {aa} {int(r['away_score'])}-{int(r['home_score'])}: Bot {'right' if bp == win else 'wrong'}" + (f", you {'right' if saved == win else 'wrong'}" if saved else "")
            st.caption(f"Bot picked {bp}{tail}")
        elif not bp and (saved or locked):
            st.caption("The Bot has no saved pick for this game.")
    if st.button("Save my picks", type="primary", key="pe_save", disabled=not pe_name):
        if _need_code and pe_code != str(_need_code):
            st.error("That group code isn't right.")
        elif not choices:
            st.warning("Pick at least one game that hasn't started.")
        else:
            now = _dt.now(_tz.utc).strftime("%Y-%m-%d %H:%M")
            new = pd.DataFrame([{"saved_at": now, "season": int(latest), "week": int(pe_week), "player": pe_name, "home": k[0], "away": k[1], "pick": v} for k, v in choices.items()])
            ok, where = store_append(PICKEM_FILE, PICKEM_COLS, new, ["season", "week", "player", "home", "away"], msg=f"pick'em: {pe_name} week {pe_week}")
            if ok:
                st.success(f"Saved {len(new)} picks for {pe_name}." + (" Stored safely on GitHub." if where == "github" else " Stored in this app's own file, which can reset when the app restarts (see the setup notes to keep picks permanently)."))
                show_html(CONFETTI_HTML, 160)
            else:
                st.error("Couldn't save the picks.")
    st.markdown("---")
    st.subheader("Leaderboard")
    _all = store_read(PICKEM_FILE, tuple(PICKEM_COLS), _mode)
    if _all.empty:
        st.info("No picks yet. Be the first!")
    else:
        lb, brow, pk_g = pickem_score(_all, _bot, sched, latest)
        if brow["Picks"]:
            st.caption(f"The Bot is {brow['Right']}-{brow['Picks'] - brow['Right']} ({100.0 * brow['Right'] / brow['Picks']:.0f}%) on the graded games it has picks for.")
        if lb.empty:
            st.info("Nothing to grade yet. Scores appear once the games you picked have finished.")
        else:
            st.dataframe(lb, hide_index=True, column_config={"Win %": st.column_config.NumberColumn(format="%.1f")})
            if pe_name and pe_name in set(lb["Player"]) and "Bot slayer" in lb.loc[lb["Player"] == pe_name, "Badges"].iloc[0] and not st.session_state.get("pe_celebrated"):
                st.session_state["pe_celebrated"] = True
                st.success(f"{pe_name}, you've beaten the Bot in a week!")
                show_html(CONFETTI_HTML, 160)
        st.markdown("**This week's picks (shown once each game has started)**")
        wk_rows = []
        for r in _g.to_dict("records"):
            hh, aa = r["home_team"], r["away_team"]
            if not (pd.notna(r["home_score"]) or is_locked(r)):
                continue
            win = None
            if pd.notna(r["home_score"]) and r["home_score"] != r["away_score"]:
                win = hh if r["home_score"] > r["away_score"] else aa
            row_ = {"Game": f"{aa} @ {hh}"}
            bp = _botmap.get((hh, aa))
            row_["Bot"] = (bp + (" ok" if bp == win else "") if bp and win else bp) if bp else "-"
            for pl_name, gg in _all[(_all["season"] == latest) & (_all["week"] == pe_week) & (_all["home"] == hh) & (_all["away"] == aa)].groupby("player"):
                p_ = gg.iloc[-1]["pick"]
                row_[str(pl_name)] = p_ + (" ok" if (win and p_ == win) else "")
            wk_rows.append(row_)
        if wk_rows:
            st.dataframe(pd.DataFrame(wk_rows).fillna("-"), hide_index=True)
            st.caption('"ok" marks a correct pick once the game is final.')
        else:
            st.caption("No games from this week have started yet.")
    if _mode == "local":
        st.caption("Picks are being saved to a file inside the app. On Streamlit Cloud that file can reset when the app restarts. Add GH_TOKEN and GH_REPO in the app's Secrets to keep them permanently on a separate GitHub branch (setup notes included).")

with tab_race:
    st.caption("Watch the title race unfold. For every completed week, the ratings are rebuilt using only the games played by then, the rest of the season is simulated, and the odds are plotted. Nothing here looks ahead.")
    _done = sched[(sched["season"] == latest) & sched["home_score"].notna()]
    _lw = int(_done["week"].max()) if len(_done) else 0
    if _lw < 2:
        st.info("The race starts once two weeks have been played.")
    else:
        r1, r2 = st.columns(2)
        rc_metric = r1.selectbox("Race for", ["Win the Super Bowl", "Make the playoffs", "Win the division", "Get the #1 seed", "Reach the Super Bowl", "Projected wins"], key="race_metric")
        rc_conf = r2.selectbox("Teams", ["All 32", "AFC", "NFC"], key="race_conf")
        if st.button("Build the race", type="primary", key="race_go") or st.session_state.get("race_on"):
            st.session_state["race_on"] = True
            _rdf = retro_odds(sched, latest, decay, alpha, 3000, _lw, version)
            show_html(race_html(_rdf, rc_metric, rc_conf, f"{rc_metric}: {rc_conf}"), 440)
            st.caption("Press Play to watch it move week by week, or drag the slider. Each bar is a team's chance in the simulated seasons after that week.")
            with st.expander("Table: odds after the latest week"):
                _lt = _rdf[_rdf["week"] == _lw].drop(columns=["week"]).set_index("team").sort_values("Win the Super Bowl", ascending=False)
                st.dataframe(_lt.style.format("{:.1f}") if hasattr(_lt, "style") else _lt)
        else:
            st.info("Press Build the race. The first time takes a few seconds per week of football; after that it's saved.")
    _hist = load_odds_history()
    if _hist is not None and _hist["date"].nunique() >= 2:
        st.subheader("Daily snapshots")
        st.caption("Taken each morning by the daily robot, so they include moves from injuries, lineups and rest as well as results.")
        _pick = st.multiselect("Teams", sorted(_hist["team"].unique()), default=list(_hist.sort_values("super_bowl", ascending=False)["team"].drop_duplicates().head(5)), key="race_hist_teams")
        if _pick:
            _snap_piv = _hist[_hist["team"].isin(_pick)].pivot_table(index="date", columns="team", values="super_bowl")
            st.line_chart(_snap_piv)
            st.caption("Chance to win the Super Bowl (%).")

with tab_riv:
    st.caption(f"Results since 2017 (the seasons in this app's data), plus what the simulator says about the next meeting.")
    _tl = sorted(R["off"].keys())
    ra, rb = st.columns(2)
    _ra = ra.selectbox("Team", _tl, index=_tl.index(home) if home in _tl else 0, key="riv_a")
    _rb = rb.selectbox("Rival", [t for t in _tl if t != _ra], index=0 if away == _ra or away not in _tl else [t for t in _tl if t != _ra].index(away), key="riv_b")
    _sg = series_games(sched, _ra, _rb)
    _ss = series_summary(_sg)
    if _ss is None:
        st.info("No completed games between these teams in the data.")
    else:
        kc = st.container(key="kpis_riv")
        c = kc.columns(4)
        c[0].metric("Series", f"{_ra} {_ss['a_w']}-{_ss['b_w']}" + (f"-{_ss['t']}" if _ss["t"] else ""))
        c[1].metric(f"Avg margin ({_ra})", f"{_ss['avg_margin']:+.1f}")
        c[2].metric("Avg total points", f"{_ss['avg_total']:.1f}")
        c[3].metric("Decided by 7 or less", f"{_ss['close']} of {_ss['games']}")
        _chart = _sg.assign(label=_sg["season"].astype(int).astype(str) + " wk" + _sg["week"].astype(int).astype(str)).set_index("label")["a_margin"]
        st.bar_chart(_chart)
        st.caption(f"Margin in each game, {_ra} perspective (above zero means {_ra} won).")
        _tbl = _sg.assign(Game=_sg["away_team"] + " @ " + _sg["home_team"], Score=_sg["away_score"].astype(int).astype(str) + "-" + _sg["home_score"].astype(int).astype(str))[["season", "week", "Game", "Score"]].rename(columns={"season": "Season", "week": "Week"})
        st.dataframe(_tbl.iloc[::-1], hide_index=True)
    _nx = sched[(sched["season"] == latest) & sched["home_score"].isna() & (((sched["home_team"] == _ra) & (sched["away_team"] == _rb)) | ((sched["home_team"] == _rb) & (sched["away_team"] == _ra)))].sort_values("week")
    st.markdown("**What the simulator says**")
    _S_r = S_all if (use_style and S_all) else None
    _sims = []
    for _h2, _a2 in ((_ra, _rb), (_rb, _ra)):
        _g2 = simulate_game(R, _S_r, _h2, _a2, 10000, False)
        _sims.append(f"At {_h2}: {_h2} {float((_g2['hs'] > _g2['as']).mean()) * 100:.0f}% / {_a2} {float((_g2['as'] > _g2['hs']).mean()) * 100:.0f}% (avg {_h2} {_g2['hs'].mean():.0f} - {_a2} {_g2['as'].mean():.0f})")
    st.write("  \n".join(_sims))
    if len(_nx):
        _r0 = _nx.iloc[0]
        st.caption(f"Next meeting: week {int(_r0['week'])}, {_r0['away_team']} @ {_r0['home_team']} ({str(_r0['gameday'])[5:]}).")
    else:
        st.caption("These teams don't meet again this regular season.")
    with st.expander("Every division rivalry"):
        _dv = division_rivalry_table(sched)
        st.dataframe(_dv, hide_index=True, column_config={"Avg margin (first team)": st.column_config.NumberColumn(format="%+.1f"), "Avg total": st.column_config.NumberColumn(format="%.1f"),
                                                        "Decided by 7 or less %": st.column_config.NumberColumn(format="%.0f")})


with gc_main:
    st.markdown(RECAP_CSS + GRADE_CSS, unsafe_allow_html=True)
    st.caption("Every game of the week in one place: an ESPN-style preview before kickoff and a full recap after the final whistle. Your teams are listed first with the longest write-ups. "
               "The app writes these itself from the data (records, efficiency stats, injuries, the simulator and the play-by-play), so there are no quotes or news in them.")
    _gc1, _gc2, _gc3 = st.columns([1, 1, 1.5])
    gc_season = _gc1.selectbox("Season", [latest, latest - 1], key="gc_season")
    _gs = sched[sched["season"] == gc_season]
    _wks = sorted(int(w) for w in _gs["week"].unique())
    _open_gc = sorted(int(w) for w in _gs[_gs["home_score"].isna()]["week"].unique())
    _defw = _open_gc[0] if _open_gc else _wks[-1]
    gc_week = _gc2.selectbox("Week", _wks, index=(_wks.index(_defw) if _defw in _wks else len(_wks) - 1), format_func=week_label, key=f"gc_week_{gc_season}")
    gc_len = _gc3.radio("Write-up length", ["Full", "Short"], horizontal=True, key="gc_len", help="Short is a few lines per game. Games with the teams you follow always get the full write-up.")
    _follow = set(st.session_state.get("follow_teams") or []) | ({st.session_state.get("fav_team")} if st.session_state.get("fav_team") else set())
    try:
        _fin_all = _gs[_gs["home_score"].notna() & _gs["away_score"].notna()]
        _nfin = int(len(_fin_all))
        _wg = _gs[_gs["week"] == gc_week].copy()
        _wg["_f"] = [0 if (r_["home_team"] in _follow or r_["away_team"] in _follow) else 1 for r_ in _wg.to_dict("records")]
        _wg = _wg.sort_values(["_f", "gameday", "gametime", "home_team"])
        _pbp_gc = load_recap_pbp(int(gc_season), _nfin)
        _names_gc, _pos_gc = recap_names(pl, len(pl)), recap_pos(pl, len(pl))
        _inj_gc = load_injuries(int(gc_season))
        _trend_gc = power_trend(sched, gc_season, decay, alpha, version)
        _stb, _sta = standings_table(sched, gc_season, gc_week - 1), standings_table(sched, gc_season, gc_week)
        _epa_gc = epa_tables(_pbp_gc, int(gc_season), int(gc_week), _nfin)
        try:
            _bt_gc, _ = backtest(sched, decay, alpha, "cur" if int(gc_season) == int(latest) else "two", version)
        except Exception:
            _bt_gc = None
        _dist_gc = grade_dist(_pbp_gc, int(gc_season), _nfin) if _pbp_gc is not None else None
        _slmap = {}
        if _wg["home_score"].isna().any() and int(gc_season) == int(latest) and _ctx14 is not None:
            with st.spinner("Simulating the week's unplayed games..."):
                _slmap = {(r_["_home"], r_["_away"]): r_ for r_ in _ctx_slate(_ctx14, gc_week).to_dict("records")}
        _odds_gc = None
        if _wg["home_score"].notna().any():
            try:
                _odds_gc = odds_shift(R, sched, int(gc_season), int(gc_week), decay, alpha, version)
            except Exception:
                _odds_gc = None
        _preds_gc = load_preds()
        _pe_gc = str(st.session_state.get("pe_name", "") or "").strip()
        _picks_gc = store_read(PICKEM_FILE, tuple(PICKEM_COLS), store_mode()) if _pe_gc else None
        _bets_gc = load_bets(safe_profile(st.session_state.get("bet_profile", "me")))
        _gcc = st.session_state.setdefault("gc15", {})
        _gc_ok = True
    except Exception as _e:
        _gc_ok = False
        st.error(f"The Game Center could not load this week: {_e}")

    def _gc_entry(g):
        key = (str(g.get("game_id")), _nfin, int(version), round(float(decay), 3), round(float(alpha), 2), int(bool(use_inj)), int(gc_week), int(bool(g.get("_slate_key", 0))))
        if key in _gcc:
            return _gcc[key]
        h, a = g["home_team"], g["away_team"]
        done = pd.notna(g["home_score"]) and pd.notna(g["away_score"])
        ent = {"done": done, "rc": None, "stars": [], "lines": [], "deep": None, "deep_err": None}
        mdl, rc, gp = None, None, None
        if done:
            gp = _pbp_gc[_pbp_gc["game_id"] == g["game_id"]] if (_pbp_gc is not None and "game_id" in g) else None
            rc = build_recap(g, gp)
            attach_model(rc, _bt_gc)
            m_ = rc.get("model")
            if m_:
                mdl = {"p_home": m_["p_home"], "margin": m_["pred_m"], "total": m_["pred_total"]}
            ent["rc"] = rc
            ent["stars"] = _stars_pbp(gp, _names_gc, {h, a}) if rc["has_pbp"] else []
            ent["lines"] = recap_lines(rc)
        else:
            r_ = _slmap.get((h, a))
            if r_ is not None:
                mdl = {"p_home": r_["_p_home"], "margin": r_["_sim_m"], "total": r_["_sim_t"], "qb_h": r_.get("_qb_h"), "qb_a": r_.get("_qb_a"), "rest": r_.get("Rest & travel") or ""}
                ent["card"] = _card_from_row(r_)
        pv_ = {"sched": sched, "season": int(gc_season), "week": int(gc_week), "pbp": _pbp_gc, "names": _names_gc, "posmap": _pos_gc, "trend": _trend_gc, "inj_df": _inj_gc,
               "standings": _stb, "epa": _epa_gc, "model": mdl}
        try:
            ent["pvw"] = build_preview(g, pv_)
        except Exception as e_:
            ent["pvw"] = None
            ent["pv_err"] = str(e_)
        if done:
            try:
                seed_ = f"{gc_season}|{gc_week}|{a}|{h}"
                day_ = ""
                try:
                    day_ = pd.to_datetime(g.get("gameday")).strftime("%A")
                except Exception:
                    pass
                dp = {"headline": recap_headline(rc, ent["stars"]), "lede": recap_lede(rc, ent["lines"], ent["stars"], {"stadium": g.get("stadium"), "day": day_})}
                if rc["has_pbp"]:
                    ev_ = scoring_events(gp, _names_gc, h, a)
                    dp["quarters"] = quarter_story(rc, ev_, rc.get("drives"), seed_) if rc.get("quarters") else []
                    dp["turn"] = turning_point(rc, gp)
                    dp["players"] = player_paragraphs(rc, gp, _names_gc, _pos_gc)
                    gr_ = unit_grades(rc, gp, _dist_gc)
                    dp["grades_html"] = grades_html(rc, gr_) if gr_ else ""
                    dp["stats_html"] = deep_stats_html(rc, deep_stats(rc, gp))
                    dp["pvr"] = preview_vs_reality(rc, gp, _epa_gc)
                else:
                    dp["pvr"] = preview_vs_reality(rc, pd.DataFrame(), _epa_gc)
                try:
                    s_, o_, n_ = what_it_means(rc, sched, int(gc_season), int(gc_week), _stb, _sta, _odds_gc, R, {})
                    dp["means_html"] = means_html(s_, o_, n_)
                except Exception:
                    dp["means_html"] = ""
                ent["deep"] = dp
            except Exception as e_:
                ent["deep_err"] = str(e_)
        _gcc[key] = ent
        for k_ in list(_gcc)[:-60]:
            del _gcc[k_]
        return ent

    if _gc_ok:
        _entries = []
        for _g in _wg.to_dict("records"):
            _g["_slate_key"] = 1 if (_g["home_team"], _g["away_team"]) in _slmap else 0
            _entries.append((_g, _gc_entry(_g)))
        _wu = week_wrapup([{"rc": e_["rc"], "stars": e_["stars"]} for _, e_ in _entries if e_["done"]], gc_week, partial=any(not e_["done"] for _, e_ in _entries))
        if _wu:
            st.markdown(_wu, unsafe_allow_html=True)
        _only_gc = st.checkbox("Only upsets and close games (decided by 3 or fewer)", key="gc_only") if any(e_["done"] for _, e_ in _entries) else False
        _shown_gc = 0
        _last_f = None
        for _k, (_g, _e) in enumerate(_entries):
            _h, _a = _g["home_team"], _g["away_team"]
            _fol = (_h in _follow) or (_a in _follow)
            _rc = _e["rc"]
            if _only_gc and _e["done"] and not (_rc["upset"] or abs(_rc["hs"] - _rc["as"]) <= 3):
                continue
            if _fol != _last_f and _follow:
                st.markdown("**Your teams**" if _fol else "**Other games**")
                _last_f = _fol
            _wid = str(_g.get("game_id"))
            _watch = st.session_state.get("rc_watch") == _wid
            _share = st.session_state.get("rc_share") == _wid
            _full = _fol or gc_len == "Full"
            _star = "★ " if _fol else ""
            if _e["done"]:
                _tag = ("  ⚡ upset" if _rc["upset"] else "") + ("  (OT)" if _rc["ot"] else "")
                _title = f"{_star}{_a} {_rc['as']} @ {_h} {_rc['hs']}  ·  Final{_tag}"
            else:
                _dy, _tm = _day_time(_g)
                _title = f"{_star}{_a} @ {_h}  ·  {_dy} {_tm}".strip() + "  ·  Preview"
            with st.expander(_title, expanded=(_shown_gc == 0 or _fol or _watch or _share)):
                _pvw = _e.get("pvw")
                if _e["done"]:
                    _t_rc, _t_pv = st.tabs(["Recap", "Preview"])
                else:
                    _t_pv, _t_rc = st.container(), None
                with _t_pv:
                    if _e.get("card"):
                        st.markdown('<div class="g7grid">' + _e["card"] + "</div>", unsafe_allow_html=True)
                    if _pvw:
                        st.markdown(preview_html(_pvw, _full), unsafe_allow_html=True)
                        st.caption("Written by the app from the data available before kickoff" + ("" if not _e["done"] else " (what the preview would have said before this game)") + ". The simulator's numbers come from team ratings, injuries and rest; the market knows things the model doesn't.")
                    else:
                        st.info(f"The preview could not be written for this game ({_e.get('pv_err', 'no data')}).")
                if _t_rc is not None:
                    with _t_rc:
                        _gp = _pbp_gc[_pbp_gc["game_id"] == _g.get("game_id")] if _pbp_gc is not None and "game_id" in _g else None
                        _pr = None
                        if _picks_gc is not None and len(_picks_gc):
                            _pr = _picks_gc[(_picks_gc["player"].astype(str) == _pe_gc) & (pd.to_numeric(_picks_gc["season"], errors="coerce") == _rc["season"]) & (pd.to_numeric(_picks_gc["week"], errors="coerce") == _rc["week"])
                                            & (_picks_gc["home"] == _rc["home"]) & (_picks_gc["away"] == _rc["away"])]
                        _br = _bets_gc[(_bets_gc["season"] == _rc["season"]) & (_bets_gc["week"] == _rc["week"]) & (_bets_gc["home"] == _rc["home"]) & (_bets_gc["away"] == _rc["away"])] if len(_bets_gc) else None
                        _res = your_results(_rc, _preds_gc, _pr, _br)
                        if _rc["has_pbp"]:
                            if _watch:
                                if st.button("Close the replay", key=f"rc_close_{_wid}"):
                                    st.session_state["rc_watch"] = None
                                    st.session_state["rc_start"] = None
                                    st.rerun()
                                _rh = build_replay_html(_g, _gp, _names_gc, _pos_gc, jersey_numbers(ros_df, (_rc["home"], _rc["away"])), st.session_state.get("rc_start"))
                                if _rh:
                                    st.caption("Every play below is a real play from this game: the real down and distance, yards, players, clock and win chance. The player positions are drawn by the simulator's animation, since free data has no tracking.")
                                    show_html(_rh, 1500)
                                else:
                                    st.info("This game's plays could not be read.")
                            elif st.button("▶ Watch this game on the field", key=f"rc_watch_{_wid}"):
                                st.session_state["rc_watch"] = _wid
                                st.session_state["rc_start"] = None
                                st.rerun()
                        else:
                            st.caption("The replay becomes available once the play-by-play is published (usually the next morning).")

                        def _gc_charts():
                            if _rc["has_pbp"] and st.checkbox("Show game charts (expected points and drives)", key=f"rc_ch_{_wid}"):
                                try:
                                    _ce = cum_epa_df(_gp, _rc["home"], _rc["away"])
                                    if _ce is not None:
                                        st.markdown('<div class="rc-h">Which offense was winning the game</div>', unsafe_allow_html=True)
                                        show_chart(cum_epa_chart(_ce, _rc["home"], _rc["away"]))
                                        st.caption("The running total of expected points added by each offense. The team whose line is higher was moving the ball better at that point, whatever the scoreboard said.")
                                    if _rc.get("drives"):
                                        st.markdown('<div class="rc-h">Yards on every drive</div>', unsafe_allow_html=True)
                                        for _tm2 in (_rc["away"], _rc["home"]):
                                            _dc = drive_chart(_rc["drives"], _tm2)
                                            if _dc is not None:
                                                show_chart(_dc)
                                        st.caption("Green = touchdown, light green = field goal, red = turnover or turned over on downs, grey = punt or end of half.")
                                except Exception as _e2:
                                    st.caption(f"The charts could not be drawn: {_e2}")

                        def _gc_swings(head, cards):
                            st.markdown(head, unsafe_allow_html=True)
                            for _kk, (_card, _pid) in enumerate(cards):
                                st.markdown(_card, unsafe_allow_html=True)
                                if _pid is not None and st.button("▶ Watch this play", key=f"rc_sw_{_wid}_{_kk}"):
                                    st.session_state["rc_watch"] = _wid
                                    st.session_state["rc_start"] = int(_pid)
                                    st.rerun()
                        if _full and _e.get("deep"):
                            for _kind, _pl_ in deep_segments(_rc, _e["stars"], _e["lines"], _res, _e["deep"]):
                                if _kind == "html":
                                    if _pl_:
                                        st.markdown(_pl_, unsafe_allow_html=True)
                                elif _kind == "watch":
                                    if st.button("▶ Watch the turning point", key=f"gc_tp_{_wid}"):
                                        st.session_state["rc_watch"] = _wid
                                        st.session_state["rc_start"] = int(_pl_)
                                        st.rerun()
                                elif _kind == "charts":
                                    _gc_charts()
                                elif _kind == "swings":
                                    _gc_swings(*_pl_)
                        else:
                            if _full and _e.get("deep_err"):
                                st.caption(f"The full write-up hit a problem, so this is the short version: {_e['deep_err']}")
                            _pt = recap_parts(_rc, _e["stars"], _e["lines"], _res)
                            st.markdown(_pt["top"], unsafe_allow_html=True)
                            _gc_charts()
                            if _pt["swings"]:
                                _gc_swings(_pt["swings_head"], _pt["swings"])
                            if _pt["bottom"]:
                                st.markdown(_pt["bottom"], unsafe_allow_html=True)
                        if _share:
                            try:
                                _png = share_png(_rc, _e["lines"], _e["stars"])
                            except Exception:
                                _png = None
                            st.markdown('<div class="rc-h">Share this recap</div>', unsafe_allow_html=True)
                            if _png:
                                try:
                                    st.image(_png, width="stretch")
                                except TypeError:
                                    st.image(_png, use_container_width=True)
                                st.download_button("Download the picture", _png, file_name=f"recap_{_rc['away']}_at_{_rc['home']}_wk{_rc['week']}.png", mime="image/png", key=f"rc_dl_{_wid}")
                                st.caption("On a phone you can also press and hold the picture to save or share it.")
                            else:
                                st.info("The picture could not be made here, but the text below still works.")
                            st.caption("Or copy this text (the copy button is at the top right of the box):")
                            st.code(share_text(_rc, _e["lines"], _e["stars"]), language=None)
                            if st.button("Hide the share picture", key=f"rc_unshare_{_wid}"):
                                st.session_state["rc_share"] = None
                                st.rerun()
                        elif st.button("📤 Make a picture to share", key=f"rc_share_{_wid}"):
                            st.session_state["rc_share"] = _wid
                            st.rerun()
            _shown_gc += 1
        if _shown_gc == 0:
            st.info("No upsets or close games that week." if _only_gc else "No games found for this week.")


with tab_track:
    st.caption("Save a week's slate picks before kickoff, and the tracker grades them against the real results as games finish: how often the simulator picked the winner, how good its percentages were, and its record against the spread and totals.")
    preds = load_preds()
    inc_late = st.checkbox("Include picks saved after the game day", value=False, key="trk_late", help="Picks saved a day or more after the game day are flagged late and left out by default, since the result may have been known.")
    pcol = st.columns([1, 1, 1])
    pcol[0].download_button("Download my picks (backup)", preds.to_csv(index=False).encode("utf-8"), file_name="nfl_predictions.csv", mime="text/csv", disabled=preds.empty)
    up = pcol[1].file_uploader("Restore from a backup file", type=["csv"], key="trk_up", label_visibility="collapsed")
    if up is not None and st.session_state.get("trk_up_done") != getattr(up, "file_id", up.name):
        try:
            add_preds(pd.read_csv(up))
            st.session_state["trk_up_done"] = getattr(up, "file_id", up.name)
            st.rerun()
        except Exception:
            st.error("That file didn't look like a picks backup.")
    storage_note("saved picks")
    st.caption("Picks the daily robot saves live in nfl_predictions.csv in your GitHub repo; picks you save here are kept alongside them and the tracker shows both.")
    if preds.empty:
        st.info("No saved picks yet. Simulate a week on the Week slate tab and press Save these picks to my tracker.")
    else:
        gm = grade_preds(preds, sched, inc_late)
        sm = tracker_summary(gm)
        if sm["n"] == 0:
            st.info(f"{len(preds)} picks saved, but none of those games have finished yet.")
        else:
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Graded games", sm["n"])
            if "acc" in sm:
                k2.metric("Picked the winner", f"{sm['acc'] * 100:.1f}%")
                k3.metric("Brier score", f"{sm['brier']:.3f}", help="Lower is better. Always saying 50% scores 0.250.")
            if "ats" in sm:
                w, l, pu = sm["ats"]
                k4.metric("Against the spread", f"{w}-{l}" + (f"-{pu}" if pu else ""), help="Wins-losses-pushes for backing the side the simulator liked versus the posted line")
            if "n_m" in sm:
                st.write(f"Versus the market on the {sm['n_m']} graded games with moneylines: model picked the winner {sm['acc_model_m'] * 100:.1f}% (market {sm['acc_mkt_m'] * 100:.1f}%), Brier {sm['brier_model_m']:.3f} (market {sm['brier_mkt_m']:.3f}).")
            extra = []
            if "ats" in sm:
                extra.append(f"Spread picks at -110: {units_110(sm['ats']):+.1f} units")
            if "ou" in sm:
                w, l, pu = sm["ou"]
                extra.append(f"Over/under picks: {w}-{l}" + (f"-{pu}" if pu else "") + f" ({units_110(sm['ou']):+.1f} units at -110)")
            if extra:
                st.write(" | ".join(extra) + ". One unit is one bet's stake. A small sample like this says very little.")
        g2 = gm.copy()
        g2["Game"] = g2["away"] + " @ " + g2["home"]
        g2["Sim home win %"] = g2["p_home"] * 100
        g2["Sim pick"] = np.where(g2["p_home"] >= 0.5, g2["home"], g2["away"])
        g2["Result"] = np.where(g2["done"], g2["away"] + " " + g2["away_score"].fillna(0).astype(int).astype(str) + " - " + g2["home"] + " " + g2["home_score"].fillna(0).astype(int).astype(str), "not played")
        g2["Correct"] = np.where(~g2["done"], "", np.where(g2["act_m"] == 0, "tie", np.where((g2["p_home"] > 0.5) == (g2["act_m"] > 0), "yes", "no")))
        g2 = g2.sort_values(["season", "week", "Game"], ascending=[False, False, True])
        cfg_t = {"Sim home win %": st.column_config.NumberColumn(format="%.1f"), "week": st.column_config.NumberColumn("Week", format="%d")}
        st.dataframe(g2[["week", "Game", "Sim pick", "Sim home win %", "Result", "Correct", "saved_at", "late"]].rename(columns={"saved_at": "Saved (UTC)", "late": "Saved late"}), hide_index=True, column_config=cfg_t, height=min(36 * (len(g2) + 1) + 3, 600))
        with st.expander("Delete all saved picks"):
            if st.checkbox("Yes, delete everything I've saved", key="trk_del_ok") and st.button("Delete", key="trk_del"):
                clear_preds()
                st.rerun()

with tab_bt:
    st.caption("A fair test of the team ratings: for every week, the ratings are refit using only games played before that week, then used to predict that week's games. Injury, QB and team-style adjustments can't be replayed from history, so this tests the core ratings, not those add-ons. Win chances come from each predicted margin and the model's typical miss.")
    scope_lab = st.radio("Games to replay", ["This season", "Last season and this season"], horizontal=True, key="bt_scope")
    scope = "cur" if scope_lab == "This season" else "two"
    bt, bt_sigma = backtest(sched, decay, alpha, scope, version)
    if bt.empty:
        st.info("Not enough finished games to replay yet.")
    else:
        sm = bt_summary(bt)
        mk = bt_market(bt)
        st.subheader("Model results")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Games replayed", f"{sm['n']}")
        k2.metric("Picked the winner", f"{sm['acc'] * 100:.1f}%")
        k3.metric("Average miss on the margin", f"{sm['mae']:.1f} pts", help="Average of |actual margin - predicted margin|")
        k4.metric("Brier score", f"{sm['brier']:.3f}", help="Lower is better. Always saying 50% scores 0.250.")
        st.caption(f"Settings used: recent-season weight {decay}, smoothing {alpha:g} (your sidebar sliders). Typical miss on a game's margin: {bt_sigma:.1f} points.")
        if mk is not None and mk["n"] >= 10:
            st.subheader(f"Against the market ({mk['n']} games with a posted line)")
            rows = [{"": "Average miss on the margin", "Model": f"{mk['mae_model']:.2f} pts", "Market": f"{mk['mae_mkt']:.2f} pts"}]
            if mk.get("acc_model") is not None:
                rows.append({"": "Picked the winner", "Model": f"{mk['acc_model'] * 100:.1f}%", "Market": f"{mk['acc_mkt'] * 100:.1f}%"})
            if "brier_model" in mk:
                rows.append({"": "Brier score (lower is better)", "Model": f"{mk['brier_model']:.3f}", "Market": f"{mk['brier_mkt']:.3f}"})
            st.dataframe(pd.DataFrame(rows), hide_index=True)
            if len(mk["ats"]):
                st.markdown("**Picking sides against the spread** (the model backs whichever side it rates better than the line; pushes are left out)")
                st.dataframe(mk["ats"], hide_index=True)
                st.caption("A bet needs about 52.4% to break even at -110. With this few games a hit rate within a few points of 50% is noise, and the closing market is very hard to beat.")
        st.subheader("Are the percentages honest?")
        cal = bt_calibration(bt)
        st.dataframe(cal, hide_index=True)
        if len(cal):
            st.bar_chart(cal.set_index("Favorite predicted chance")[["Predicted", "Actual"]])
        st.caption("Each row groups games by how likely the model said the favorite was to win, then shows how often the favorite really won. Predicted and Actual should be close.")
        wk = bt.assign(right=((bt["pred_m"] > 0) == (bt["act_m"] > 0)) & (bt["act_m"] != 0)).groupby(["Season", "Week"]).agg(Games=("right", "size"), Right=("right", "sum"), MAE=("act_m", lambda s: 0.0)).reset_index()
        wk["MAE"] = bt.assign(e=(bt["act_m"] - bt["pred_m"]).abs()).groupby(["Season", "Week"])["e"].mean().values.round(1)
        wk["Accuracy"] = (wk["Right"] / wk["Games"] * 100).round(1)
        with st.expander("Week by week"):
            st.dataframe(wk.rename(columns={"MAE": "Avg miss (pts)", "Right": "Winners picked", "Accuracy": "Accuracy %"}), hide_index=True)
        with st.expander("Every game"):
            g = bt.assign(Predicted=(bt["pred_m"]).round(1), Actual=bt["act_m"].round(0), **{"Home win %": (bt["p_home"] * 100).round(1)})
            st.dataframe(g[["Season", "Week", "Away", "Home", "Predicted", "Actual", "Home win %", "spread"]].rename(columns={"Predicted": "Predicted home margin", "Actual": "Actual home margin", "spread": "Line (home margin)"}), hide_index=True)
        st.subheader("Try other settings")
        st.caption("Replays the same games with different recent-season weights and smoothing. It takes a short while. Treat small differences as noise: with this many games, gaps under about 0.003 in Brier score don't mean much, and tuning hard on a few hundred games just fits luck.")
        if st.button("Compare settings", key="bt_tune"):
            with st.spinner("Replaying with 25 setting combinations..."):
                st.session_state["bt_grid"] = (scope, tune_grid(sched, scope, version))
        gd = st.session_state.get("bt_grid")
        if gd is not None and gd[0] == scope and len(gd[1]):
            grid = gd[1]
            best = grid.loc[grid["brier"].idxmin()]
            st.write(f"Best Brier score in this test: recent-season weight {best['decay']:g}, smoothing {best['alpha']:g} (Brier {best['brier']:.3f}). You are using {decay}, {alpha:g}.")
            pv = grid.pivot(index="decay", columns="alpha", values="brier").round(4)
            pv.index.name, pv.columns.name = "Recent-season weight", "Smoothing"
            st.markdown("Brier score (lower is better)")
            st.dataframe(pv)
            pm = grid.pivot(index="decay", columns="alpha", values="mae").round(2)
            pm.index.name, pm.columns.name = "Recent-season weight", "Smoothing"
            st.markdown("Average miss on the margin, points (lower is better)")
            st.dataframe(pm)

with tab_roster:
    if ros_df.empty:
        st.info("Roster data could not be loaded right now. Try again in a few minutes.")
    else:
        moves_all = roster_moves(ros_df)
        if ov_eff:
            st.info("Manual moves active in the simulator (not shown in the tables below): " + ", ".join(f"{v['name']} to {v['team']}" for v in ov_eff.values()))
        st.caption(f"Built from the nflverse weekly rosters, which currently run through week {ros_week}. The app rechecks hourly, so new signings, trades, cuts and IR moves appear as soon as nflverse publishes them. Moves are found by comparing each week's roster with the one before it, so a move shows up in the first week it is visible in the data.")
        cA, cB = st.columns([1, 1])
        rteam = cA.selectbox("Team", teams, index=teams.index(home), key="ros_team")
        only_model = cB.checkbox("Only QB / RB / WR / TE (the positions the simulator uses)", value=True, key="ros_model")
        team_rows = ros_df[ros_df["team"] == rteam]
        team_wk = int(team_rows["week"].max()) if len(team_rows) else ros_week
        cur = team_rows[team_rows["week"] == team_wk].copy()
        if only_model:
            cur = cur[cur["position"].isin(MODELED)]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Active", int(cur["status"].isin(ON_ROSTER).sum()))
        m2.metric("Injured reserve", int((cur["status"] == "RES").sum()))
        m3.metric("Practice squad", int((cur["status"] == "DEV").sum()))
        m4.metric("Other", int((~cur["status"].isin(list(ON_ROSTER) + ["RES", "DEV"])).sum()))

        st.subheader(f"{rteam} roster (week {team_wk})")
        joined = {}
        if not moves_all.empty:
            arr = moves_all[(moves_all["To"] == rteam) & moves_all["Move"].isin(["Changed teams", "Added to roster"])]
            joined = arr.groupby("gsis_id")["week"].max().to_dict()
            frm = arr.sort_values("week").groupby("gsis_id")["From"].last().to_dict()
        else:
            frm = {}
        order = {p: i for i, p in enumerate(["QB", "RB", "FB", "WR", "TE", "T", "G", "C", "OL", "DE", "DT", "DL", "NT", "LB", "OLB", "ILB", "MLB", "CB", "S", "SS", "FS", "DB", "K", "P", "LS"])}
        cur["o1"] = cur["position"].map(order).fillna(99)
        cur["o2"] = cur["status"].map({"ACT": 0, "INA": 1, "RES": 2, "DEV": 3}).fillna(4)
        cur = cur.sort_values(["o1", "o2", "full_name"])
        tbl = pd.DataFrame({
            "Player": cur["full_name"].values,
            "Pos": cur["position"].values,
            "#": cur["jersey_number"].values,
            "Status": [STAT_TXT.get(s, s).capitalize() for s in cur["status"]],
            "On team since": [(f"week {joined[p]}" + (f" (from {frm[p]})" if isinstance(frm.get(p), str) else "")) if p in joined else "start of season" for p in cur["gsis_id"]],
            "Years": cur["years_exp"].values,
        })
        st.dataframe(tbl, hide_index=True, height=min(36 * (len(tbl) + 1), 600))

        st.subheader("Recent moves")
        f1, f2 = st.columns([1, 1])
        scope = f1.radio("Show moves for", [f"{rteam} only", "Every team"], horizontal=True, key="ros_scope")
        span = f2.slider("How many recent weeks", 1, max(ros_week, 1), min(3, max(ros_week, 1)), key="ros_span")
        mv = moves_all[moves_all["week"] > ros_week - span].copy()
        if scope != "Every team":
            mv = mv[(mv["From"] == rteam) | (mv["To"] == rteam)]
        if only_model:
            mv = mv[mv["Pos"].isin(MODELED)]
        mv["Team"] = np.where(mv["To"].notna(), mv["To"], mv["From"])
        if mv.empty:
            st.write("No moves found for these filters.")
        else:
            st.dataframe(mv.rename(columns={"week": "Week"})[["Week", "Team", "Player", "Pos", "Move", "Detail"]], hide_index=True, height=min(36 * (len(mv) + 1), 600))

        with st.expander("Official trades list (nflverse)"):
            tr = load_trade_list(latest)
            if tr.empty:
                st.write("No trades found for this season in the trades table.")
            else:
                st.caption("Players only (draft picks left out). This list can lag behind the weekly rosters, so a recent trade may show up in Recent moves first.")
                if scope != "Every team":
                    tr = tr[(tr["From"] == rteam) | (tr["To"] == rteam)]
                st.dataframe(tr.head(60), hide_index=True)

with tab_ratings:
    rt = pd.DataFrame({"Offense": R["off"], "Defense (pts allowed)": R["dfn"]})
    rt["Net"] = rt["Offense"] - rt["Defense (pts allowed)"]
    rt = rt.sort_values("Net", ascending=False).round(2)
    st.caption("Offense = points per game above average scored. Defense = points above average allowed (lower is better). Net = offense minus defense.")
    st.bar_chart(rt["Net"])
    st.dataframe(rt)

with tab_inj:
    if not weeks:
        st.info("No injury report data is available yet.")
    else:
        st.caption(f"Official injury report, week {inj_week}. Out/Doubtful players are removed from the default lineups when 'Use official injury report' is checked. Only quarterbacks, running backs, receivers and tight ends affect the simulation; everyone else is shown for reference.")
        for t in (home, away):
            st.subheader(t)
            x = inj_df[(inj_df["team"] == t) & (inj_df["week"] == inj_week) & inj_df["report_status"].notna()].copy()
            if x.empty:
                st.write("No players listed.")
            else:
                x["Modeled"] = np.where(x["position"].isin(["QB", "RB", "FB", "WR", "TE"]), "Yes", "No")
                x["o"] = x["report_status"].map({"Out": 0, "Doubtful": 1, "Questionable": 2}).fillna(3)
                x = x.sort_values(["o", "position"])
                st.dataframe(x.rename(columns={"full_name": "Player", "position": "Pos", "report_status": "Status", "report_primary_injury": "Injury", "practice_status": "Practice"})[["Player", "Pos", "Status", "Injury", "Practice", "Modeled"]], hide_index=True)

with tab_style:
    if S_all is None:
        st.info("Team style data is not available.")
    else:
        st.caption(f"Learned from {latest - 1}-{latest} regular-season drives (the current season counts double). Each team's numbers are blended with league average so small samples don't swing wildly. Style changes how a team scores and how fast it plays; the team ratings still set how many points it is expected to score.")
        st.dataframe(style_table(S_all, home, away), hide_index=True)

def game_view(res):
    """The game the Field, Box score and Plays tabs are showing, with its expanded plays (built once per game)."""
    mode = st.session_state.get("gsel", "Most typical game")
    key = "typical" if mode.startswith("Most") else "random"
    g = res["typical"] if key == "typical" else res["one"]
    fx = res.setdefault("fx", {})
    if key not in fx or fx[key][0] is not g:
        fx[key] = (g, expand_game(g, res["prep"]))
    return g, fx[key][1], key


def _slip_odds_default(mk, market, pick, home):
    if market == "Moneyline" and mk:
        v = mk.get("ml_home") if pick == home else mk.get("ml_away")
        if v:
            return float(v)
    return -110.0


def show_math(pw, pp, pl, odds, stake, bankroll, frac):
    m = bet_math(pw, pp, pl, odds, stake, bankroll, frac)
    kc = st.container(key="kpis_math")
    c = kc.columns(4)
    c[0].metric("Model win chance", f"{pw * 100:.1f}%", help="From the simulated games for this matchup" + (f" (push {pp * 100:.1f}%)" if pp > 0.002 else ""))
    c[1].metric("Break-even chance", f"{m['be'] * 100:.1f}%", help="The win chance this price needs just to break even")
    c[2].metric("Profit per $100 (model)", f"{m['ev'] * 100:+.1f}", help="Expected profit on a $100 bet if the model's chances were exactly right")
    c[3].metric("Kelly stake", f"${m['stake_k']:,.0f}" if m["kelly"] > 0 else "$0", help="Fractional-Kelly size for your bankroll; zero means the model sees no edge")
    return m


if res is None:
    for t in (tab_game, tab_anim, tab_box, tab_pbp, tab_players, tab_props, tab_slip, tab_sgp):
        with t:
            st.info("Pick the two teams at the top and press Simulate game.")
else:
    h, a = res["home"], res["away"]
    with tab_game:
        hs, as_ = res["game"]["hs"], res["game"]["as"]
        for note in res["notes"]:
            st.info(note)
        _mk = res.get("line") or {}
        _ph = float((res["game"]["hs"] > res["game"]["as"]).mean())
        st.markdown(game_card_html(a, h, _ph, float(res["game"]["as"].mean()), float(res["game"]["hs"].mean()), _mk.get("spread"), _mk.get("total"), _mk.get("p_home"),
                                   date="Neutral site" if res.get("neutral") else "Home field: " + h, note=res.get("rest_note", "")).replace('class="g7card"', 'class="g7card g7hero"'), unsafe_allow_html=True)
        with st.container(key="kpis_game"):
            c1, c2, c3, c4 = st.columns(4)
            c1.metric(f"{a} win", f"{(as_ > hs).mean() * 100:.1f}%")
            c2.metric(f"{h} win", f"{(hs > as_).mean() * 100:.1f}%")
            c3.metric(f"Avg score ({a}-{h})", f"{as_.mean():.1f} - {hs.mean():.1f}")
            c4.metric("Most common final", f"{res['game']['common'][1]} - {res['game']['common'][0]}", help=f"{a} - {h}")
        margin = (hs - as_).astype(int)
        top = pd.Series(np.abs(margin)).value_counts(normalize=True).head(3)
        st.caption(f"Average margin ({h}): {(hs - as_).mean():+.1f} | Average total points: {(hs + as_).mean():.1f} | {len(hs):,} simulations | most common margins: " + ", ".join(f"{int(k)} pts ({v * 100:.1f}%)" for k, v in top.items()))
        mc = np.clip(margin, -40, 40)
        dist = pd.Series(mc).value_counts().sort_index().reindex(range(-40, 41), fill_value=0)
        st.subheader(f"How often each margin happens (positive = {h} wins)")
        show_chart(margin_chart(dist / len(mc) * 100, h, a, _mk.get("spread")))
        st.subheader("How many points are scored")
        show_chart(total_chart(hs + as_, h, a, _mk.get("total")))
        st.caption("Scores are built from touchdowns, extra points, field goals, and the occasional defensive score, so common football numbers (3, 7, 10, 14) show up more often than in a smooth bell curve. Watch a full game play out on the Field tab.")
        show_line_box(res)
        st.subheader("What-if lab")
        st.caption("Change one thing and see how the odds move. This quick version re-simulates the game from the team ratings (and team style, if it's on) but skips the play-by-play game flow, so it's best for comparing scenarios against each other.")
        _base_adj = dict(res.get("adj") or {h: 0.0, a: 0.0})
        _qd = {}
        wq = st.columns(2)
        for _col, _t in zip(wq, (h, a)):
            _cur = (res.get("qbcur") or {}).get(_t)
            _opts = ["Same QB"] + [q["name"] for q in qbs.get(_t, []) if not _cur or q["name"] != _cur["name"]]
            _ch = _col.selectbox(f"{_t} quarterback", _opts, key=f"wif_qb_{_t}")
            _qd[_t] = 0.0
            if _ch != "Same QB" and _cur is not None:
                _q2 = next(q for q in qbs[_t] if q["name"] == _ch)
                _qd[_t] = (_q2["rate"] - _cur["rate"]) * DROPBACKS * QB_WEIGHT
        wo = st.columns(4)
        _oh = wo[0].slider(f"{h} offense", -7.0, 7.0, 0.0, 0.5, key="wif_oh")
        _dh = wo[1].slider(f"{h} defense", -7.0, 7.0, 0.0, 0.5, key="wif_dh", help="+ means the defense allows more points")
        _oa = wo[2].slider(f"{a} offense", -7.0, 7.0, 0.0, 0.5, key="wif_oa")
        _da = wo[3].slider(f"{a} defense", -7.0, 7.0, 0.0, 0.5, key="wif_da", help="+ means the defense allows more points")
        _neu = st.checkbox("Play it at a neutral site", value=bool(res["neutral"]), key="wif_neu")
        if st.button("Run what-if", key="wif_go"):
            _new = {h: _base_adj.get(h, 0.0) + _qd[h] + _oh + _da, a: _base_adj.get(a, 0.0) + _qd[a] + _oa + _dh}
            _b0 = simulate_game(R, res["S"], h, a, 20000, res["neutral"], _base_adj)
            _b1 = simulate_game(R, res["S"], h, a, 20000, _neu, _new)
            st.session_state["wif"] = {"h": h, "a": a, "b0": (_b0["hs"], _b0["as"]), "b1": (_b1["hs"], _b1["as"])}
        _w = st.session_state.get("wif")
        if _w and _w["h"] == h and _w["a"] == a:
            def _sm(hs_, as_):
                return {f"{h} win %": float((hs_ > as_).mean()) * 100, f"{a} win %": float((as_ > hs_).mean()) * 100, f"Avg margin ({h})": float((hs_ - as_).mean()), "Avg total": float((hs_ + as_).mean())}
            _s0, _s1 = _sm(*_w["b0"]), _sm(*_w["b1"])
            _tb = pd.DataFrame({"Metric": list(_s0), "Now": [_s0[k] for k in _s0], "What-if": [_s1[k] for k in _s0], "Change": [_s1[k] - _s0[k] for k in _s0]})
            st.dataframe(_tb, hide_index=True, column_config={c_: st.column_config.NumberColumn(format="%.1f") for c_ in ("Now", "What-if")} | {"Change": st.column_config.NumberColumn(format="%+.1f")})
            _d = _s1[f"{h} win %"] - _s0[f"{h} win %"]
            st.caption(f"The change moves {h}'s win chance by {_d:+.1f} points.")
    with tab_anim:
        st.radio("Game to watch", ["Most typical game", "A new random game"], horizontal=True, key="gsel", help="The typical game is the simulated game closest to the averages. A random game is one draw from the same simulator.")
        if st.session_state.get("gsel", "").startswith("A new"):
            if st.button("Simulate another random game", key="new_rand"):
                res["one"] = run_game(res["prep"], res["flow"])
                res.setdefault("fx", {}).pop("random", None)
        g_view, plays_view, vkey = game_view(res)
        st.caption(f"{a} @ {h}" + (" (OT)" if g_view["ot"] else "") + f" final: {a} {g_view['score'][a]}, {h} {g_view['score'][h]}. Tap a player for his stats.")
        show_html(build_field_html(g_view, res["prep"], float(res["game"]["mu"][0] - res["game"]["mu"][1]), plays_view, jersey_numbers(ros_df, (h, a)), latest), 1500)
    with tab_players:
        st.caption("Format: average (10th-90th percentile range). Based on each selected player's last 6 games played, scaled to the simulated score.")
        for t in (h, a):
            st.subheader(f"{t}  (avg simulated score {res['players']['avg_pts'][t]:.1f})")
            st.dataframe(res["players"]["tables"][t], hide_index=True)
    with tab_box:
        g_view, plays_view, vkey = game_view(res)
        st.caption(f"Box score of the {'most typical' if vkey == 'typical' else 'random'} simulated game (switch games on the Field tab). Every number is added up from the individual plays you can watch there.")
        bx = box_score(plays_view, h, a)
        fr = box_frames(bx, plays_view, h, a)
        st.markdown('**Players of the game**')
        st.markdown(stars_html(three_stars(bx, h, a)), unsafe_allow_html=True)
        k1, k2 = st.columns(2)
        k1.metric(a, g_view["score"][a])
        k2.metric(h, g_view["score"][h])
        team_df = pd.DataFrame({a: pd.Series(fr[a]["team"]).astype(str), h: pd.Series(fr[h]["team"]).astype(str)})
        st.dataframe(team_df)
        for t in (a, h):
            st.subheader(t)
            for lab, key in (("Passing", "pass"), ("Rushing", "rush"), ("Receiving", "rec")):
                if len(fr[t][key]):
                    st.caption(lab)
                    st.dataframe(fr[t][key], hide_index=True)
    with tab_pbp:
        g_view, plays_view, vkey = game_view(res)
        if vkey == "typical":
            st.subheader(f"Averages across {res['drive_sims']:,} simulated games")
            st.dataframe(res["avg"], hide_index=True)
        st.subheader(f"{a} @ {h}" + ("  (went to OT)" if g_view["ot"] else ""))
        st.dataframe(summary_df(g_view), hide_index=True)
        if st.checkbox("Broadcast commentary", key="pbp_comm", help="A play-by-play call of the key moments in this simulated game."):
            _all_c = st.checkbox("Call every play, not just the big ones", key="pbp_comm_all")
            _cl = commentary_lines(plays_view, h, a, only_key=not _all_c)
            st.markdown("\n\n".join(_cl[:80]) if _cl else "Nothing to call yet.", unsafe_allow_html=True)
            if len(_cl) > 80:
                st.caption(f"Showing the first 80 of {len(_cl)} calls.")
        opts = ["All drives"] + [f"{i + 1}. {d['team']} - {d['text']}" for i, d in enumerate(g_view["drives"])]
        pick_d = st.selectbox("Show plays from", opts, key="pbp_drive")
        only_key = st.checkbox("Key plays only", key="pbp_key")
        rows = []
        for p in plays_view:
            if pick_d != "All drives" and p["d"] != int(pick_d.split(".")[0]) - 1:
                continue
            if only_key and not p["key"]:
                continue
            rows.append({"Drive": p["d"] + 1, "Clock": f"{p['per']} {p['clock'] // 60}:{p['clock'] % 60:02d}", "Team": p["team"], "Situation": p.get("at", ""), "Play": p["text"], "Score": f"{a} {p['as']} - {h} {p['hs']}"})
        st.dataframe(pd.DataFrame(rows), hide_index=True, height=min(36 * (len(rows) + 1) + 3, 600))
        with st.expander("Drive summary table"):
            ddf = drive_df(g_view)
            st.dataframe(ddf, hide_index=True, height=36 * (len(ddf) + 1))
    draws = res["players"]["draws"]
    with tab_props:
        board = prop_board(draws)
        st.caption("Every number here comes from simulating the game thousands of times. The line is the model's own fair line (the over is about 50/50). No sportsbook prop lines are in the free data, so to price a line you actually see, open Place a bet.")
        if board.empty:
            st.info("No player projections for this game.")
        else:
            f1, f2, f3 = st.columns(3)
            tsel = f1.selectbox("Team", ["Both", h, a], key="pb_team")
            psel = f2.selectbox("Prop", ["All"] + sorted(board["Prop"].unique()), key="pb_prop")
            qsel = f3.text_input("Player search", key="pb_q")
            b2 = board
            if tsel != "Both":
                b2 = b2[b2["Team"] == tsel]
            if psel != "All":
                b2 = b2[b2["Prop"] == psel]
            if qsel:
                b2 = b2[b2["Player"].str.contains(qsel, case=False, regex=False)]
            st.dataframe(b2, hide_index=True, column_config={"Line": st.column_config.NumberColumn(format="%.1f"), "Over %": st.column_config.NumberColumn(format="%.0f"), "Under %": st.column_config.NumberColumn(format="%.0f")}, height=min(36 * (len(b2) + 1) + 3, 620))
    with tab_slip:
        prof = safe_profile(st.session_state.get("bet_profile", "me"))
        bankroll = float(st.session_state.get("bet_bank0", 1000.0))
        frac = float(st.session_state.get("bet_frac", 0.25))
        gm = find_any_game(sched, latest, h, a)
        mk = res.get("line")
        st.caption(f"Betting as **{prof}** (change the profile name, bankroll and Kelly fraction on My bets). The model prices any line you type against this simulated game. It is a model's opinion, not advice, and bets can lose money.")
        kind = st.radio("What are you betting on?", ["Game", "Player prop"], horizontal=True, key="slip_kind")
        row = None
        if kind == "Game":
            market = st.selectbox("Bet type", ["Moneyline", "Spread", "Total points"], key="slip_market")
            if market == "Total points":
                pick = st.radio("Pick", ["Over", "Under"], horizontal=True, key="slip_pick_t")
                dflt_line = float(mk["total"]) if mk and mk.get("total") is not None else float(np.round((res["game"]["hs"] + res["game"]["as"]).mean() * 2) / 2)
                line = st.number_input("Total", value=dflt_line, step=0.5, key=f"slip_line_t_{dflt_line}")
                mname = "Total"
            else:
                pick = st.radio("Pick", [h, a], horizontal=True, key=f"slip_pick_{market}")
                if market == "Spread":
                    base = (-float(mk["spread"]) if pick == h else float(mk["spread"])) if mk and mk.get("spread") is not None else 0.0
                    line = st.number_input(f"{pick} spread (as the sportsbook shows it, e.g. -3.5 or +7)", value=base, step=0.5, key=f"slip_line_{pick}_{base}")
                else:
                    line = 0.0
                mname = market
            odds = st.number_input("Odds (American, e.g. -110 or +150)", value=_slip_odds_default(mk, market, pick, h), step=5.0, key=f"slip_odds_{market}_{pick}")
            stake = st.number_input("Stake ($)", min_value=1.0, value=10.0, step=5.0, key="slip_stake")
            pw, pp, pl_ = p_game(res["game"]["hs"], res["game"]["as"], mname if mname != "Total" else "Total", pick, float(line), h, a)
            m = show_math(pw, pp, pl_, odds, stake, bankroll, frac)
            desc = f"{pick} {line:+g} (spread)" if market == "Spread" else (f"{pick} {line:g} total points" if market == "Total points" else f"{pick} moneyline")
            row = {"kind": "game", "market": mname if market != "Total points" else "Total", "pick": pick, "line": float(line), "player": None, "team": None, "stat": None, "desc": desc}
        else:
            opts = sorted({(t, n) for (t, n, s_) in draws}, key=lambda z: (z[0], z[1]))
            who = st.selectbox("Player", [f"{n} ({t})" for t, n in opts], key="slip_player")
            pname_, pteam = who.rsplit(" (", 1)[0], who.rsplit(" (", 1)[1][:-1]
            stats = [s_ for (t, n, s_) in draws if t == pteam and n == pname_]
            stat = st.selectbox("Stat", stats, key=f"slip_stat_{who}")
            d = draws[(pteam, pname_, stat)]
            side = st.radio("Pick", ["Over", "Under"], horizontal=True, key="slip_side")
            dflt = 0.5 if stat == "Anytime TD" else best_line(d)
            line = st.number_input("Line", value=dflt, step=0.5, key=f"slip_pline_{who}_{stat}")
            odds = st.number_input("Odds (American, e.g. -110 or +150)", value=-110.0, step=5.0, key=f"slip_podds_{who}_{stat}")
            stake = st.number_input("Stake ($)", min_value=1.0, value=10.0, step=5.0, key="slip_stake_p")
            pw, pp, pl_ = p_from_draws(d, float(line), side)
            st.caption(f"Simulated average for {pname_}: {float(np.mean(d)):.1f} {stat}.")
            m = show_math(pw, pp, pl_, odds, stake, bankroll, frac)
            row = {"kind": "prop", "market": "Prop", "pick": side, "line": float(line), "player": pname_, "team": pteam, "stat": stat, "desc": f"{pname_} {side} {line:g} {stat}"}
        if gm is None:
            st.warning(f"{a} @ {h} isn't on this season's schedule, so this bet can't be graded automatically. You can mark its result yourself on My bets.")
        else:
            if pd.notna(gm["home_score"]):
                st.warning(f"{gm['away_team']} @ {gm['home_team']} (week {int(gm['week'])}) has already been played, so a bet added now will grade right away from the real result. That is fine for practice, but it isn't a real prediction.")
            else:
                st.caption(f"Scheduled: {gm['away_team']} @ {gm['home_team']}, week {int(gm['week'])}. The bet grades itself from the real result once the game is final.")
        if st.button("Add to my bets", type="primary", key="slip_add"):
            row.update({"season": int(latest), "week": int(gm["week"]) if gm is not None else None, "home": gm["home_team"] if gm is not None else h, "away": gm["away_team"] if gm is not None else a,
                        "gameday": str(gm["gameday"]) if gm is not None else None, "odds": float(odds), "stake": float(stake), "model_p": float(pw), "ev": float(m["ev"])})
            ok = add_bet(prof, row)
            st.success("Saved to My bets." + ("" if ok else " (Kept in this session only; the file could not be written.)"))

    with tab_sgp:
        prof = safe_profile(st.session_state.get("bet_profile", "me"))
        bankroll = float(st.session_state.get("bet_bank0", 1000.0))
        frac = float(st.session_state.get("bet_frac", 0.25))
        gm = find_any_game(sched, latest, h, a)
        mk = res.get("line")
        if not draws:
            st.info("No player projections for this game, so only game legs are available.")
        n_sim = min([len(res["game"]["hs"])] + [len(v) for v in draws.values()]) if draws else len(res["game"]["hs"])
        HS, AS = np.asarray(res["game"]["hs"])[:n_sim], np.asarray(res["game"]["as"])[:n_sim]
        st.caption(f"Build a same-game parlay for {a} @ {h}. All legs are scored on the same {n_sim:,} simulated games, so legs that move together (a team winning and its QB throwing for a lot) are priced as a group, not as separate coin flips. "
                   "Only the game score and a shared passing-game factor link the players, so treat the correlation as a rough guide, not what a sportsbook's own model would price.")
        legs = st.session_state.setdefault(f"sgp_legs_{h}_{a}", [])
        lk = st.radio("Add a leg", ["Game", "Player prop"], horizontal=True, key="sgp_kind")
        new_leg = None
        if lk == "Game":
            gmk = st.selectbox("Bet type", ["Moneyline", "Spread", "Total points"], key="sgp_market")
            if gmk == "Total points":
                gp = st.radio("Pick", ["Over", "Under"], horizontal=True, key="sgp_pick_t")
                dl = float(mk["total"]) if mk and mk.get("total") is not None else float(np.round((HS + AS).mean() * 2) / 2)
                gl = st.number_input("Total", value=dl, step=0.5, key=f"sgp_line_t_{dl}")
                new_leg = {"type": "game", "market": "Total", "pick": gp, "line": float(gl)}
            else:
                gp = st.radio("Pick", [h, a], horizontal=True, key=f"sgp_pick_{gmk}")
                if gmk == "Spread":
                    base = (-float(mk["spread"]) if gp == h else float(mk["spread"])) if mk and mk.get("spread") is not None else 0.0
                    gl = st.number_input(f"{gp} spread (as the sportsbook shows it, e.g. -3.5 or +7)", value=base, step=0.5, key=f"sgp_line_{gp}_{base}")
                else:
                    gl = 0.0
                new_leg = {"type": "game", "market": gmk, "pick": gp, "line": float(gl)}
        elif draws:
            opts = sorted({(t, nme) for (t, nme, s_) in draws}, key=lambda z: (z[0], z[1]))
            who = st.selectbox("Player", [f"{nme} ({t})" for t, nme in opts], key="sgp_player")
            pn, pt = who.rsplit(" (", 1)[0], who.rsplit(" (", 1)[1][:-1]
            stats = [s_ for (t, nme, s_) in draws if t == pt and nme == pn]
            stat = st.selectbox("Stat", stats, key=f"sgp_stat_{who}")
            dd = draws[(pt, pn, stat)]
            side = st.radio("Pick", ["Over", "Under"], horizontal=True, key="sgp_side")
            pl_line = st.number_input("Line", value=0.5 if stat == "Anytime TD" else best_line(dd), step=0.5, key=f"sgp_pline_{who}_{stat}")
            new_leg = {"type": "prop", "player": pn, "team": pt, "stat": stat, "pick": side, "line": float(pl_line)}
        if new_leg is not None and st.button("Add this leg", key="sgp_add_leg"):
            new_leg["label"] = leg_label(new_leg)
            if new_leg["label"] not in [l["label"] for l in legs]:
                legs.append(new_leg)
            st.rerun()
        if not legs:
            st.info("Add two or more legs to price the parlay.")
        else:
            for i, lg in enumerate(list(legs)):
                c1, c2 = st.columns([5, 1])
                c1.write(f"{i + 1}. {lg['label']}")
                if c2.button("Remove", key=f"sgp_rm_{i}"):
                    legs.pop(i)
                    st.rerun()
            if st.button("Clear all legs", key="sgp_clear"):
                legs.clear()
                st.rerun()
        if len(legs) >= 1:
            sp = sgp_probs(legs, HS, AS, draws, h)
            tbl = pd.DataFrame({"Leg": [l["label"] for l in legs], "Win %": [s[0] * 100 for s in sp["singles"]]})
            st.dataframe(tbl, hide_index=True, column_config={"Win %": st.column_config.NumberColumn(format="%.1f")})
        if len(legs) >= 2:
            lift = sp["pw"] / sp["indep"] if sp["indep"] > 0 else float("nan")
            kc = st.container(key="kpis_sgp")
            c = kc.columns(4)
            c[0].metric("Parlay win chance", f"{sp['pw'] * 100:.2f}%", help=f"All legs hit in {sp['n_win']:,} of {sp['n']:,} simulated games")
            c[1].metric("If legs were independent", f"{sp['indep'] * 100:.2f}%", help="Each leg's win chance multiplied together, the way a naive parlay is priced")
            c[2].metric("Correlation lift", f"{lift:.2f}x" if lift == lift else "n/a", help="Above 1 means the legs tend to happen together; below 1 means they pull against each other")
            c[3].metric("Fair odds", f"{_am_from_dec(1.0 / sp['pw']):+,.0f}" if sp["pw"] > 0 else "n/a", help="The American price at which this parlay would be a break-even bet according to the model")
            if sp["n_win"] < 30:
                st.warning(f"Only {sp['n_win']} of {sp['n']:,} simulated games hit every leg, so this number is shaky. A rare combination needs more simulations than this tab has.")
            naive = _am_from_dec(1.909 ** len(legs))
            odds = st.number_input("Odds the book offers for this parlay (American)", value=float(round(naive / 5.0) * 5.0), step=5.0, key=f"sgp_odds_{len(legs)}_{'|'.join(l['label'] for l in legs)}",
                                   help="The default is what separate -110 legs would pay. Type the real price from your book.")
            stake = st.number_input("Stake ($)", min_value=1.0, value=10.0, step=5.0, key="sgp_stake")
            m = bet_math(sp["pw"], sp["pp"], sp["pl"], odds, stake, bankroll, frac)
            kc2 = st.container(key="kpis_sgp2")
            d2 = kc2.columns(4)
            d2[0].metric("Break-even chance", f"{m['be'] * 100:.2f}%")
            d2[1].metric("Profit per $100 (model)", f"{m['ev'] * 100:+.1f}")
            d2[2].metric("To win", f"${m['to_win']:,.2f}")
            d2[3].metric("Kelly stake", f"${m['stake_k']:,.0f}" if m["kelly"] > 0 else "$0")
            st.caption("Parlays carry a big built-in house edge, and this model trails the market (see the Backtest). Treat a positive number as a reason to look closer, not a signal to bet. A pushed leg here counts as a push for the whole parlay; a sportsbook would usually drop that leg and pay the rest.")
            if gm is None:
                st.warning(f"{a} @ {h} isn't on this season's schedule, so this parlay can't be graded automatically.")
            elif pd.notna(gm["home_score"]):
                st.warning(f"{gm['away_team']} @ {gm['home_team']} (week {int(gm['week'])}) has already been played, so a parlay added now will grade right away from the real result.")
            if st.button("Add parlay to my bets", type="primary", key="sgp_save"):
                row = {"kind": "sgp", "market": "SGP", "pick": f"{len(legs)} legs", "line": None, "player": None, "team": None, "stat": None, "desc": "SGP: " + " + ".join(l["label"] for l in legs),
                       "legs": json.dumps(legs), "season": int(latest), "week": int(gm["week"]) if gm is not None else None, "home": gm["home_team"] if gm is not None else h,
                       "away": gm["away_team"] if gm is not None else a, "gameday": str(gm["gameday"]) if gm is not None else None, "odds": float(odds), "stake": float(stake),
                       "model_p": float(sp["pw"]), "ev": float(m["ev"])}
                ok = add_bet(prof, row)
                st.success("Parlay saved to My bets." + ("" if ok else " (Kept in this session only; the file could not be written.)"))


with tab_mybets:
    mc1, mc2, mc3 = st.columns(3)
    prof_in = mc1.text_input("Profile name", value="me", key="bet_profile", help="Each name keeps its own list of bets. Friends can use their own names.")
    prof = safe_profile(prof_in)
    bank0 = mc2.number_input("Starting bankroll ($)", min_value=10.0, value=1000.0, step=100.0, key="bet_bank0")
    kfr = mc3.select_slider("Kelly fraction", [0.1, 0.25, 0.5, 1.0], value=0.25, key="bet_frac", help="Full Kelly is very aggressive. Most people use a quarter or less.")
    bets = load_bets(prof)
    _before = dict(zip(bets["id"], bets["status"]))
    bets, n_new = grade_bets(bets, sched, pl)
    if n_new:
        upsert_bets(bets[bets["id"].map(_before) != bets["status"]], prof)
        st.toast(f"Graded {n_new} bet(s) from final results.")
    storage_note("bets")
    _op = bets[bets["status"] == "open"]
    if len(_op):
        _rc = st.columns([1, 2])
        if _rc[0].button("Check results now", key="bets_check", help="Looks for new final scores and player stats right away."):
            try:
                nfl.clear_cache()
            except Exception:
                pass
            load_sched_fresh.clear()
            load_data.clear()
            st.rerun()
        _rc[1].caption(f"{len(_op)} open. Team bets settle when the score is final. Player props wait for the player stats, which usually post the next day.")
    if bets.empty:
        st.info("No bets yet. Simulate a game, then use Place a bet. Open bets grade themselves when the game is final.")
    else:
        sm = bet_summary(bets)
        kb = st.container(key="kpis_bets")
        k1, k2, k3, k4 = kb.columns(4)
        k1.metric("Settled bets", sm["n"], help=f"{sm['open']} still open")
        k2.metric("Record", f"{sm['won']}-{sm['lost']}" + (f"-{sm['push']}" if sm["push"] else ""))
        k3.metric("Profit", f"${sm['profit']:+,.2f}")
        k4.metric("ROI", f"{sm['roi']:+.1f}%", help="Profit divided by the total amount staked on settled bets")
        if sm["hit"] is not None and sm["avg_p"] is not None:
            st.caption(f"You won {sm['hit']:.0f}% of decided bets; the model's average win chance on them was {sm['avg_p']:.0f}%. Over a small sample those can differ a lot.")
        done = bets[bets["status"].isin(["won", "lost", "push", "void"])].copy()
        if len(done) >= 2:
            done["when"] = done["settled_at"].fillna(done["placed_at"])
            done = done.sort_values("when")
            curve = pd.DataFrame({"Bankroll ($)": bank0 + done["pnl"].fillna(0).cumsum().to_numpy()}, index=range(1, len(done) + 1))
            st.line_chart(curve)
        view = bets.copy()
        view["Status"] = view["status"].map({"open": "⏳ open", "won": "✅ won", "lost": "❌ lost", "push": "➖ push", "void": "➖ void"}).fillna(view["status"])
        view["Game"] = view["away"].astype(str) + " @ " + view["home"].astype(str) + view["week"].apply(lambda w: f" (wk {int(w)})" if pd.notna(w) else "")
        view["Edge"] = view["model_p"] * 100
        view = view.sort_values("placed_at", ascending=False)
        st.dataframe(view[["placed_at", "desc", "Game", "odds", "stake", "Edge", "Status", "pnl"]].rename(columns={"placed_at": "Placed (UTC)", "desc": "Bet", "odds": "Odds", "stake": "Stake", "Edge": "Model win %", "pnl": "Profit"}), hide_index=True,
                     column_config={"Model win %": st.column_config.NumberColumn(format="%.0f"), "Odds": st.column_config.NumberColumn(format="%+.0f"), "Stake": st.column_config.NumberColumn(format="$%.2f"), "Profit": st.column_config.NumberColumn(format="$%+.2f")}, height=min(36 * (len(view) + 1) + 3, 560))
        with st.expander("Manage bets"):
            opts = {f"{r['desc']}  |  {r['Game']}  |  {r['status']}": r["id"] for _, r in view.iterrows()}
            chosen = st.selectbox("Pick a bet", list(opts), key="mb_pick")
            cid = opts[chosen] if opts else None
            cc1, cc2, cc3, cc4 = st.columns(4)
            for col, lab, stt in ((cc1, "Mark won", "won"), (cc2, "Mark lost", "lost"), (cc3, "Mark push", "push")):
                if col.button(lab, key=f"mb_{stt}") and cid:
                    i = bets.index[bets["id"] == cid][0]
                    bets.at[i, "status"] = stt
                    bets.at[i, "pnl"] = _settle(stt, float(bets.at[i, "stake"]), float(bets.at[i, "odds"]))
                    bets.at[i, "settled_at"] = pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d %H:%M")
                    upsert_bets(bets.loc[[i]], prof)
                    st.rerun()
            if cc4.button("Delete", key="mb_del") and cid:
                delete_bet(cid, prof)
                st.rerun()
    bc1, bc2 = st.columns(2)
    bc1.download_button("Download my bets (backup)", bets.to_csv(index=False).encode("utf-8"), file_name=f"nfl_bets_{prof}.csv", mime="text/csv", disabled=bets.empty)
    upb = bc2.file_uploader("Restore from a backup file", type=["csv"], key="bet_up", label_visibility="collapsed")
    if upb is not None and st.session_state.get("bet_up_done") != getattr(upb, "file_id", upb.name):
        try:
            old = pd.read_csv(upb)
            upsert_bets(_clean_bets(old), prof)
            st.session_state["bet_up_done"] = getattr(upb, "file_id", upb.name)
            st.rerun()
        except Exception:
            st.error("That file didn't look like a bets backup.")
    st.caption("Bets are kept per profile name. Use the same profile name on your phone and your PC to see the same bets. Anyone who has your app link can open any profile name, so pick a name that is yours. Download a backup now and then.")
